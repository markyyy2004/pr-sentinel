"""GitHub webhook receiver: verified, idempotent, and asynchronous.

``POST /webhooks/github`` checks ``X-Hub-Signature-256``, records the
``X-GitHub-Delivery`` id (redeliveries are answered ``duplicate`` without re-running),
and for ``pull_request`` ``opened`` / ``synchronize`` schedules the review plus the
atomic inline GitHub review as a background task, answering ``202`` straight away.
"""

from __future__ import annotations

import json
import logging
from typing import Any

from fastapi import APIRouter, BackgroundTasks, Request, status
from fastapi.responses import JSONResponse
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.config import Settings
from app.models.db import WebhookDelivery
from app.services.github_client import (
    GitHubClient,
    format_review_payload,
    format_summary_markdown,
    verify_webhook_signature,
)
from app.services.review_pipeline import run_review_pipeline

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/webhooks", tags=["webhooks"])

REVIEWED_ACTIONS = frozenset({"opened", "synchronize"})
MAX_ERROR_CHARS = 2000


class DeliveryStatus:
    PING = "ping"
    IGNORED = "ignored"
    QUEUED = "queued"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


def _reply(code: int, status_: str, delivery_id: str | None, **extra: Any) -> JSONResponse:
    return JSONResponse(
        status_code=code, content={"status": status_, "delivery_id": delivery_id, **extra}
    )


async def _record(session: AsyncSession, delivery: WebhookDelivery) -> bool:
    """Insert ``delivery``; ``False`` if a concurrent request already recorded it."""
    session.add(delivery)
    try:
        await session.commit()
    except IntegrityError:
        await session.rollback()
        return False
    return True


async def _update_delivery(
    sessionmaker: async_sessionmaker[AsyncSession], delivery_id: str, **values: Any
) -> None:
    async with sessionmaker() as session:
        row = await session.scalar(
            select(WebhookDelivery).where(WebhookDelivery.delivery_id == delivery_id)
        )
        if row is None:
            return
        for key, value in values.items():
            setattr(row, key, value)
        await session.commit()


async def review_and_post(
    *,
    delivery_id: str,
    owner: str,
    repo: str,
    pr_number: int,
    sessionmaker: async_sessionmaker[AsyncSession],
    settings: Settings,
    github: GitHubClient,
    llm_client: Any | None,
) -> None:
    """Background job: fetch the PR, run the pipeline, post one atomic GitHub review.

    Never raises; the outcome is recorded on the ``WebhookDelivery`` row.
    """
    await _update_delivery(sessionmaker, delivery_id, status=DeliveryStatus.RUNNING)
    run_id: int | None = None
    try:
        bundle = await github.fetch_pr_bundle(owner, repo, pr_number)
        async with sessionmaker() as session:
            run, output = await run_review_pipeline(
                session,
                bundle.raw_diff,
                title=bundle.title or None,
                source_files=bundle.source_files,
                repo_name=bundle.repo_full_name,
                pr_number=bundle.pr_number,
                pr_url=bundle.html_url,
                head_sha=bundle.head_sha,
                settings=settings,
                llm_client=llm_client,
            )
            run_id = run.id
        summary = format_summary_markdown(output.verdict, output.findings)
        payload = format_review_payload(
            bundle.head_sha, output.verdict, output.findings, output.parsed_diff, summary
        )
        posted = await github.post_pr_review(owner, repo, pr_number, payload)
    except Exception as exc:  # background task: record the failure, never crash
        logger.exception("Webhook delivery %s failed", delivery_id)
        await _update_delivery(
            sessionmaker,
            delivery_id,
            status=DeliveryStatus.FAILED,
            review_run_id=run_id,
            error=f"{type(exc).__name__}: {exc}"[:MAX_ERROR_CHARS],
        )
        return
    await _update_delivery(
        sessionmaker,
        delivery_id,
        status=DeliveryStatus.COMPLETED,
        review_run_id=run_id,
        github_review_id=posted.review_id,
    )


def _pr_target(payload: dict[str, Any]) -> tuple[str, str, int] | None:
    try:
        repo = payload["repository"]
        owner = str(repo["owner"]["login"])
        name = str(repo["name"])
        number = int(payload["pull_request"]["number"])
    except (KeyError, TypeError, ValueError):
        return None
    return owner, name, number


@router.post("/github")
async def github_webhook(request: Request, background_tasks: BackgroundTasks) -> JSONResponse:
    settings: Settings = request.app.state.settings
    body = await request.body()

    if not verify_webhook_signature(
        body,
        request.headers.get("X-Hub-Signature-256"),
        settings.github_webhook_secret.get_secret_value(),
    ):
        return _reply(status.HTTP_401_UNAUTHORIZED, "invalid_signature", None)

    delivery_id = (request.headers.get("X-GitHub-Delivery") or "").strip()
    event = (request.headers.get("X-GitHub-Event") or "").strip()
    if not delivery_id or not event:
        return _reply(
            status.HTTP_400_BAD_REQUEST,
            "bad_request",
            delivery_id or None,
            detail="X-GitHub-Delivery and X-GitHub-Event headers are required",
        )

    sessionmaker: async_sessionmaker[AsyncSession] = request.app.state.sessionmaker
    async with sessionmaker() as session:
        if await session.scalar(
            select(WebhookDelivery.id).where(WebhookDelivery.delivery_id == delivery_id)
        ):
            return _reply(status.HTTP_200_OK, "duplicate", delivery_id)

        try:
            payload = json.loads(body)
        except (UnicodeDecodeError, json.JSONDecodeError):
            payload = None
        if not isinstance(payload, dict):
            return _reply(
                status.HTTP_400_BAD_REQUEST, "bad_request", delivery_id, detail="invalid JSON"
            )

        action = payload.get("action") if isinstance(payload.get("action"), str) else None
        target = _pr_target(payload) if event == "pull_request" else None
        repo_full_name = f"{target[0]}/{target[1]}" if target else None
        if event == "ping":
            outcome = DeliveryStatus.PING
        elif event == "pull_request" and action in REVIEWED_ACTIONS and target is not None:
            outcome = DeliveryStatus.QUEUED
        else:
            outcome = DeliveryStatus.IGNORED

        recorded = await _record(
            session,
            WebhookDelivery(
                delivery_id=delivery_id,
                event=event,
                action=action,
                repo_full_name=repo_full_name,
                pr_number=target[2] if target else None,
                status=outcome,
            ),
        )
    if not recorded:
        return _reply(status.HTTP_200_OK, "duplicate", delivery_id)

    if outcome == DeliveryStatus.PING:
        return _reply(status.HTTP_200_OK, "pong", delivery_id)
    if outcome == DeliveryStatus.IGNORED:
        return _reply(status.HTTP_200_OK, "ignored", delivery_id, event=event, action=action)

    assert target is not None
    owner, repo, number = target
    background_tasks.add_task(
        review_and_post,
        delivery_id=delivery_id,
        owner=owner,
        repo=repo,
        pr_number=number,
        sessionmaker=sessionmaker,
        settings=settings,
        github=request.app.state.github_client,
        llm_client=getattr(request.app.state, "llm_client", None),
    )
    return _reply(
        status.HTTP_202_ACCEPTED,
        "accepted",
        delivery_id,
        repo=repo_full_name,
        pr_number=number,
    )
