"""Review, feedback and stats endpoints."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import AsyncIterator
from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import defer, raiseload

from app.api.schemas import (
    AnalyzeRequest,
    FeedbackRead,
    FeedbackRequest,
    FeedbackStats,
    FindingRead,
    ReviewDetail,
    ReviewList,
    ReviewSummary,
    RunMetadata,
    StatsResponse,
)
from app.config import Settings
from app.models.db import Feedback, FindingRecord, ReviewRun
from app.models.schemas import FeedbackVerdict
from app.services.diff_parser import DiffParseError, ParsedDiff, parse_diff
from app.services.github_client import (
    GitHubClient,
    GitHubError,
    GitHubNotFoundError,
    PRBundle,
    parse_pr_url,
)
from app.services.review_pipeline import PipelineTelemetry, run_review_pipeline

router = APIRouter(prefix="/api", tags=["reviews"])


async def get_session(request: Request) -> AsyncIterator[AsyncSession]:
    async with request.app.state.sessionmaker() as session:
        yield session


def get_settings_dep(request: Request) -> Settings:
    return request.app.state.settings


def get_llm_client(request: Request) -> Any | None:
    """``None`` lets the reviewer build its default OpenAI-compatible client."""
    return getattr(request.app.state, "llm_client", None)


def get_github_client(request: Request) -> GitHubClient:
    client = getattr(request.app.state, "github_client", None)
    if client is None:  # outside the lifespan (should not happen in practice)
        settings: Settings = request.app.state.settings
        client = GitHubClient(
            settings.github_token.get_secret_value() or None, base_url=settings.github_api_url
        )
        request.app.state.github_client = client
    return client


SessionDep = Annotated[AsyncSession, Depends(get_session)]
SettingsDep = Annotated[Settings, Depends(get_settings_dep)]
LLMClientDep = Annotated[Any | None, Depends(get_llm_client)]
GitHubClientDep = Annotated[GitHubClient, Depends(get_github_client)]


def _detail(run: ReviewRun, parsed: ParsedDiff | None = None) -> ReviewDetail:
    telemetry = PipelineTelemetry.model_validate(run.telemetry_json or {})
    if parsed is None:
        try:
            parsed = parse_diff(run.raw_diff)
        except DiffParseError:  # stored diffs were parsed once already; be defensive
            parsed = ParsedDiff()
    return ReviewDetail(
        run=RunMetadata.model_validate(run),
        verdict=run.verdict,
        findings=[FindingRead.model_validate(f) for f in run.findings],
        grounding_stats=telemetry.grounding,
        telemetry=telemetry,
        raw_diff=run.raw_diff,
        diff=parsed,
    )


async def _fetch_bundle(github: GitHubClient, pr_url: str) -> PRBundle:
    """Fetch a PR for ``pr_url``, mapping failures to 422 / 404 / 502."""
    try:
        owner, repo, number = parse_pr_url(pr_url)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    try:
        return await github.fetch_pr_bundle(owner, repo, number)
    except GitHubNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Pull request {owner}/{repo}#{number} was not found on GitHub "
            "(or GITHUB_TOKEN cannot access it).",
        ) from exc
    except GitHubError as exc:  # rate limit, auth, network, 5xx
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc)) from exc


@router.post("/reviews/analyze", response_model=ReviewDetail, status_code=status.HTTP_201_CREATED)
async def analyze(
    body: AnalyzeRequest,
    session: SessionDep,
    settings: SettingsDep,
    llm_client: LLMClientDep,
    github: GitHubClientDep,
) -> ReviewDetail:
    raw_diff = body.raw_diff
    title = body.title
    source_files = body.source_files
    repo_name: str | None = None
    pr_number: int | None = None
    pr_url: str | None = None
    head_sha: str | None = None

    if body.pr_url is not None:
        bundle = await _fetch_bundle(github, body.pr_url)
        raw_diff = bundle.raw_diff
        title = title or bundle.title or None
        # Explicitly supplied source files win over fetched ones.
        source_files = {**bundle.source_files, **(body.source_files or {})}
        repo_name = bundle.repo_full_name
        pr_number = bundle.pr_number
        pr_url = bundle.html_url
        head_sha = bundle.head_sha

    assert raw_diff is not None  # guaranteed by AnalyzeRequest's validator
    try:
        run, output = await run_review_pipeline(
            session,
            raw_diff,
            title=title,
            source_files=source_files,
            repo_name=repo_name,
            pr_number=pr_number,
            pr_url=pr_url,
            head_sha=head_sha,
            settings=settings,
            llm_client=llm_client,
            enable_static=body.enable_static,
            enable_grounding=body.enable_grounding,
        )
    except DiffParseError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return _detail(run, output.parsed_diff)


@router.get("/reviews", response_model=ReviewList)
async def list_reviews(
    session: SessionDep,
    page: Annotated[int, Query(ge=1)] = 1,
    page_size: Annotated[int, Query(ge=1, le=100)] = 20,
) -> ReviewList:
    total = await session.scalar(select(func.count()).select_from(ReviewRun)) or 0
    runs = (
        await session.scalars(
            select(ReviewRun)
            .options(raiseload(ReviewRun.findings), defer(ReviewRun.raw_diff))
            .order_by(ReviewRun.created_at.desc(), ReviewRun.id.desc())
            .offset((page - 1) * page_size)
            .limit(page_size)
        )
    ).all()

    severity: dict[int, dict[str, int]] = defaultdict(dict)
    category: dict[int, dict[str, int]] = defaultdict(dict)
    if ids := [r.id for r in runs]:
        for column, target in (
            (FindingRecord.severity, severity),
            (FindingRecord.category, category),
        ):
            rows = await session.execute(
                select(FindingRecord.review_id, column, func.count())
                .where(FindingRecord.review_id.in_(ids))
                .group_by(FindingRecord.review_id, column)
            )
            for review_id, key, count in rows:
                target[review_id][key] = count

    items = []
    for run in runs:
        tele = run.telemetry_json or {}
        items.append(
            ReviewSummary(
                **RunMetadata.model_validate(run).model_dump(),
                finding_count=sum(severity[run.id].values()),
                severity_counts=severity[run.id],
                category_counts=category[run.id],
                model=tele.get("model", ""),
                latency_ms=tele.get("latency_ms", 0.0),
            )
        )
    return ReviewList(items=items, total=total, page=page, page_size=page_size)


@router.get("/reviews/{run_id}", response_model=ReviewDetail)
async def get_review(run_id: int, session: SessionDep) -> ReviewDetail:
    run = await session.get(ReviewRun, run_id)
    if run is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Review not found")
    return _detail(run)


@router.post("/findings/{finding_id}/feedback", response_model=FeedbackRead)
async def submit_feedback(
    finding_id: int, body: FeedbackRequest, session: SessionDep
) -> FeedbackRead:
    finding = await session.get(FindingRecord, finding_id)
    if finding is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Finding not found")
    if finding.feedback is None:
        finding.feedback = Feedback(verdict=body.verdict.value, note=body.note)
    else:
        finding.feedback.verdict = body.verdict.value
        finding.feedback.note = body.note
    await session.commit()
    await session.refresh(finding.feedback)
    return FeedbackRead.model_validate(finding.feedback)


async def _counts(session: AsyncSession, column: Any) -> dict[str, int]:
    rows = await session.execute(select(column, func.count()).group_by(column))
    return {key: count for key, count in rows}


@router.get("/stats", response_model=StatsResponse)
async def stats(session: SessionDep) -> StatsResponse:
    total_reviews = await session.scalar(select(func.count()).select_from(ReviewRun)) or 0
    total_findings = await session.scalar(select(func.count()).select_from(FindingRecord)) or 0
    feedback = await _counts(session, Feedback.verdict)
    helpful = feedback.get(FeedbackVerdict.HELPFUL.value, 0)
    false_positive = feedback.get(FeedbackVerdict.FALSE_POSITIVE.value, 0)
    rated = helpful + false_positive
    return StatsResponse(
        total_reviews=total_reviews,
        total_findings=total_findings,
        verdicts=await _counts(session, ReviewRun.verdict),
        findings_by_category=await _counts(session, FindingRecord.category),
        findings_by_source=await _counts(session, FindingRecord.source),
        findings_by_severity=await _counts(session, FindingRecord.severity),
        feedback=FeedbackStats(
            total=rated,
            helpful=helpful,
            false_positive=false_positive,
            helpful_rate=round(helpful / rated, 4) if rated else None,
            false_positive_rate=round(false_positive / rated, 4) if rated else None,
        ),
    )
