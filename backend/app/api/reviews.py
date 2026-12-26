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


SessionDep = Annotated[AsyncSession, Depends(get_session)]
SettingsDep = Annotated[Settings, Depends(get_settings_dep)]
LLMClientDep = Annotated[Any | None, Depends(get_llm_client)]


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


@router.post("/reviews/analyze", response_model=ReviewDetail, status_code=status.HTTP_201_CREATED)
async def analyze(
    body: AnalyzeRequest,
    session: SessionDep,
    settings: SettingsDep,
    llm_client: LLMClientDep,
) -> ReviewDetail:
    if body.pr_url is not None:
        raise HTTPException(
            status_code=status.HTTP_501_NOT_IMPLEMENTED,
            detail="Fetching diffs from a pull request URL is not implemented yet; "
            "send raw_diff instead.",
        )
    assert body.raw_diff is not None  # guaranteed by AnalyzeRequest's validator
    try:
        run, output = await run_review_pipeline(
            session,
            body.raw_diff,
            title=body.title,
            source_files=body.source_files,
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
