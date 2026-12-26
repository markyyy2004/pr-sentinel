from __future__ import annotations

import json
from typing import Any

import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy import select

from app.config import Settings
from app.main import create_app
from app.models.db import ReviewRun, WebhookDelivery
from app.services.github_client import compute_webhook_signature
from tests.fakes import PATH, FakeLLMClient, finding_json
from tests.github_fakes import HEAD_SHA, NUMBER, OWNER, PR_URL, REPO, FakeGitHubAPI

SECRET = "webhook-secret"  # noqa: S105 - test fixture
URL = "/webhooks/github"


def pr_event(action: str = "opened", number: int = NUMBER) -> dict[str, Any]:
    return {
        "action": action,
        "number": number,
        "pull_request": {"number": number, "head": {"sha": HEAD_SHA}},
        "repository": {
            "name": REPO,
            "full_name": f"{OWNER}/{REPO}",
            "owner": {"login": OWNER},
        },
    }


class Harness:
    def __init__(self, client: AsyncClient, app: Any, github: FakeGitHubAPI, llm: FakeLLMClient):
        self.client, self.app, self.github, self.llm = client, app, github, llm

    async def send(
        self,
        payload: dict[str, Any] | bytes,
        *,
        event: str = "pull_request",
        delivery: str | None = "d-1",
        secret: str | None = SECRET,
        signature: str | None = None,
    ):
        body = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
        headers = {"Content-Type": "application/json", "X-GitHub-Event": event}
        if delivery is not None:
            headers["X-GitHub-Delivery"] = delivery
        if signature is not None:
            headers["X-Hub-Signature-256"] = signature
        elif secret is not None:
            headers["X-Hub-Signature-256"] = compute_webhook_signature(body, secret)
        return await self.client.post(URL, content=body, headers=headers)

    async def deliveries(self) -> list[WebhookDelivery]:
        async with self.app.state.sessionmaker() as session:
            return list(await session.scalars(select(WebhookDelivery)))

    async def runs(self) -> list[ReviewRun]:
        async with self.app.state.sessionmaker() as session:
            return list(await session.scalars(select(ReviewRun)))


async def _harness(tmp_path, *, secret: str = SECRET, github: FakeGitHubAPI | None = None):
    github = github or FakeGitHubAPI()
    llm = FakeLLMClient(
        {
            "bug": [finding_json()],
            "security": [
                finding_json(
                    line_start=6,
                    line_end=6,
                    category="security",
                    severity="critical",
                    confidence=0.95,
                    title="Command injection via shell=True",
                    suggested_fix="subprocess.call(shlex.split(cmd))",
                )
            ],
        }
    )
    settings = Settings(
        _env_file=None,
        llm_model="test-model",
        llm_api_key="k",
        github_webhook_secret=secret,
        database_url=f"sqlite+aiosqlite:///{tmp_path / 'hooks.db'}",
    )
    app = create_app(settings, llm_client=llm, github_client=github.client())
    return app, github, llm


@pytest.fixture
async def hook(tmp_path):
    app, github, llm = await _harness(tmp_path)
    async with app.router.lifespan_context(app):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
            yield Harness(c, app, github, llm)


# ------------------------------------------------------------- happy path


@pytest.mark.parametrize("action", ["opened", "synchronize"])
async def test_pull_request_is_accepted_and_review_posted(hook, action):
    resp = await hook.send(pr_event(action))
    assert resp.status_code == 202
    assert resp.json() == {
        "status": "accepted",
        "delivery_id": "d-1",
        "repo": f"{OWNER}/{REPO}",
        "pr_number": NUMBER,
    }

    # ASGITransport returns after background tasks finish.
    (review,) = hook.github.posted_reviews
    assert review["commit_id"] == HEAD_SHA
    assert review["event"] == "REQUEST_CHANGES"
    assert "PR Sentinel review" in review["body"]
    comments = {c["line"]: c for c in review["comments"]}
    # 6/7 from the LLM (6 merged with bandit), 1 from bandit's B404 on the fetched source.
    assert set(comments) == {1, 6, 7}
    assert all(c["path"] == PATH and c["side"] == "RIGHT" for c in comments.values())
    assert "```suggestion\n    subprocess.call(shlex.split(cmd))\n```" in comments[6]["body"]
    assert "```suggestion" not in comments[7]["body"]  # prose fix
    assert len(hook.llm.calls) == 3

    (run,) = await hook.runs()
    assert run.repo_name == f"{OWNER}/{REPO}" and run.pr_number == NUMBER
    assert run.pr_url == PR_URL and run.head_sha == HEAD_SHA

    (delivery,) = await hook.deliveries()
    assert delivery.delivery_id == "d-1"
    assert delivery.event == "pull_request" and delivery.action == action
    assert delivery.repo_full_name == f"{OWNER}/{REPO}" and delivery.pr_number == NUMBER
    assert delivery.status == "completed"
    assert delivery.review_run_id == run.id
    assert delivery.github_review_id is not None and delivery.github_review_id > 2**31
    assert delivery.error is None
    assert delivery.created_at is not None


# -------------------------------------------------------------- signatures


@pytest.mark.parametrize(
    "kwargs",
    [
        {"secret": "wrong-secret"},
        {"secret": None},  # header missing
        {"signature": "sha1=" + "0" * 40},
        {"signature": "garbage"},
    ],
)
async def test_invalid_signature_is_401(hook, kwargs):
    resp = await hook.send(pr_event(), **kwargs)
    assert resp.status_code == 401
    assert resp.json()["status"] == "invalid_signature"
    assert hook.github.requests == []
    assert await hook.deliveries() == []


async def test_tampered_body_is_401(hook):
    body = json.dumps(pr_event()).encode()
    sig = compute_webhook_signature(body, SECRET)
    resp = await hook.send(body.replace(b"opened", b"closed"), signature=sig)
    assert resp.status_code == 401


async def test_unconfigured_secret_rejects_everything(tmp_path):
    app, github, _ = await _harness(tmp_path, secret="")
    async with app.router.lifespan_context(app):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
            h = Harness(c, app, github, FakeLLMClient())
            resp = await h.send(pr_event(), secret="")
    assert resp.status_code == 401
    assert github.requests == []


# ------------------------------------------------------------- idempotency


async def test_duplicate_delivery_is_not_rerun(hook):
    first = await hook.send(pr_event())
    assert first.status_code == 202
    calls_after_first = len(hook.llm.calls)

    second = await hook.send(pr_event())
    assert second.status_code == 200
    assert second.json() == {"status": "duplicate", "delivery_id": "d-1"}

    assert len(hook.github.posted_reviews) == 1
    assert len(hook.llm.calls) == calls_after_first
    assert len(await hook.runs()) == 1
    assert len(await hook.deliveries()) == 1


async def test_distinct_deliveries_each_run(hook):
    assert (await hook.send(pr_event(), delivery="d-1")).status_code == 202
    assert (await hook.send(pr_event("synchronize"), delivery="d-2")).status_code == 202
    assert len(hook.github.posted_reviews) == 2


# ------------------------------------------------------- ping / ignored


async def test_ping(hook):
    resp = await hook.send({"zen": "Keep it simple."}, event="ping", delivery="p-1")
    assert resp.status_code == 200
    assert resp.json()["status"] == "pong"
    (delivery,) = await hook.deliveries()
    assert delivery.status == "ping"
    assert hook.github.requests == []


@pytest.mark.parametrize("action", ["closed", "edited", "labeled", "reopened"])
async def test_ignored_pull_request_actions(hook, action):
    resp = await hook.send(pr_event(action))
    assert resp.status_code == 200
    assert resp.json()["status"] == "ignored"
    assert resp.json()["action"] == action
    assert hook.github.requests == []
    assert hook.llm.calls == []
    (delivery,) = await hook.deliveries()
    assert delivery.status == "ignored"


@pytest.mark.parametrize("event", ["issues", "push", "pull_request_review"])
async def test_ignored_events(hook, event):
    resp = await hook.send(pr_event(), event=event)
    assert resp.status_code == 200
    assert resp.json()["status"] == "ignored"
    assert hook.github.requests == []


async def test_pull_request_without_repo_info_is_ignored(hook):
    resp = await hook.send({"action": "opened", "pull_request": {}})
    assert resp.status_code == 200
    assert resp.json()["status"] == "ignored"


# --------------------------------------------------------------- bad input


async def test_missing_delivery_header_is_400(hook):
    resp = await hook.send(pr_event(), delivery=None)
    assert resp.status_code == 400
    assert await hook.deliveries() == []


async def test_invalid_json_is_400(hook):
    resp = await hook.send(b"{not json")
    assert resp.status_code == 400
    assert await hook.deliveries() == []


# --------------------------------------------------- background failures


async def test_background_fetch_failure_is_recorded(tmp_path):
    app, github, llm = await _harness(tmp_path, github=FakeGitHubAPI(pr_status=404))
    async with app.router.lifespan_context(app):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
            h = Harness(c, app, github, llm)
            resp = await h.send(pr_event())
            assert resp.status_code == 202
            (delivery,) = await h.deliveries()
            assert await h.runs() == []
    assert delivery.status == "failed"
    assert delivery.error and "GitHubNotFoundError" in delivery.error
    assert delivery.review_run_id is None
    assert github.posted_reviews == []
    assert llm.calls == []


async def test_background_post_failure_keeps_review_run(tmp_path):
    github = FakeGitHubAPI(review_statuses=[500])
    app, github, llm = await _harness(tmp_path, github=github)
    async with app.router.lifespan_context(app):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
            h = Harness(c, app, github, llm)
            assert (await h.send(pr_event())).status_code == 202
            (delivery,) = await h.deliveries()
            (run,) = await h.runs()
    assert delivery.status == "failed"
    assert delivery.review_run_id == run.id
    assert "500" in (delivery.error or "")
