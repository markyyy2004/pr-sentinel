"""End-to-end review pipeline.

::

    parse_diff → build_pr_context → ┬─ scan_static ──┬→ finalize_findings_with_stats
                                    └─ run_llm_review ┘        → compute_verdict → persist

Static analysis and the LLM passes run concurrently. ``analyze_diff`` is the pure
(DB-free) part, reused by the Phase 7 ablation benchmark through the
``enable_static`` / ``enable_grounding`` flags; ``run_review_pipeline`` adds
persistence of a ``ReviewRun`` with its ``FindingRecord`` rows.

The LLM prompts never see static findings, so the two stages are independent: the
ablation benchmark runs the LLM once per fixture (``run_llm_review``) and hands that
same ``ReviewResult`` to ``analyze_diff(llm_result=...)`` for every configuration.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable, Mapping
from typing import Any

from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import Settings, get_settings
from app.models.db import FindingRecord, ReviewRun
from app.models.schemas import Finding, ReviewStatus, Verdict
from app.services.context_builder import build_pr_context
from app.services.diff_parser import ParsedDiff, parse_diff
from app.services.grounding import GroundingStats, compute_verdict, finalize_findings_with_stats
from app.services.llm_reviewer import LLMReviewer, PassTelemetry, ReviewResult
from app.services.static_scanner import scan_static_async

StaticScanner = Callable[[ParsedDiff, Mapping[str, str] | None], Awaitable[list[Finding]]]


class PipelineTelemetry(BaseModel):
    """Stored verbatim in ``ReviewRun.telemetry_json``.

    Unknown keys are ignored on read so older rows stay loadable as fields evolve.
    """

    model_config = ConfigDict(extra="ignore")

    model: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: float = 0.0
    stage_latency_ms: dict[str, float] = Field(default_factory=dict)
    passes: list[PassTelemetry] = Field(default_factory=list)
    errors: dict[str, str] = Field(default_factory=dict)
    enable_static: bool = True
    enable_grounding: bool = True
    files_reviewed: int = 0
    files_skipped: int = 0
    grounding: GroundingStats = Field(default_factory=GroundingStats)


class PipelineOutput(BaseModel):
    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)

    parsed_diff: ParsedDiff
    static_findings: list[Finding]
    llm_findings: list[Finding]
    findings: list[Finding]
    verdict: Verdict
    telemetry: PipelineTelemetry


def _ms(start: float) -> float:
    return round((time.perf_counter() - start) * 1000, 3)


async def analyze_diff(
    raw_diff: str,
    *,
    source_files: Mapping[str, str] | None = None,
    settings: Settings | None = None,
    llm_client: Any | None = None,
    enable_static: bool = True,
    enable_grounding: bool = True,
    static_scanner: StaticScanner | None = None,
    llm_result: ReviewResult | None = None,
) -> PipelineOutput:
    """Run every review stage over ``raw_diff`` without touching the database.

    ``llm_result`` short-circuits the LLM stage with a precomputed review of the same
    diff (no LLM call is made; ``stage_latency_ms`` then has no ``llm`` entry).
    Raises ``DiffParseError`` for a malformed diff.
    """
    settings = settings or get_settings()
    scanner = static_scanner or scan_static_async
    stages: dict[str, float] = {}
    started = time.perf_counter()

    t = time.perf_counter()
    parsed = parse_diff(raw_diff)
    stages["parse"] = _ms(t)

    t = time.perf_counter()
    ctx = build_pr_context(parsed, source_files)
    stages["context"] = _ms(t)

    async def _static() -> list[Finding]:
        if not enable_static:
            return []
        t0 = time.perf_counter()
        try:
            return await scanner(parsed, source_files)
        finally:
            stages["static"] = _ms(t0)

    async def _llm() -> ReviewResult:
        if llm_result is not None:
            return llm_result
        t0 = time.perf_counter()
        try:
            return await LLMReviewer(client=llm_client, settings=settings).review(parsed, ctx)
        finally:
            stages["llm"] = _ms(t0)

    static_findings, llm_result = await asyncio.gather(_static(), _llm())
    # Use each pass's raw output; the pipeline applies grounding itself to get stats.
    llm_findings = [
        *llm_result.bug_findings,
        *llm_result.security_findings,
        *llm_result.test_findings,
    ]

    t = time.perf_counter()
    grounded = finalize_findings_with_stats(
        static_findings,
        llm_findings,
        parsed,
        min_confidence=settings.min_confidence,
        max_findings=settings.max_findings_per_pr,
        window=settings.dedup_line_window,
        enable_grounding=enable_grounding,
    )
    verdict = compute_verdict(grounded.findings)
    stages["grounding"] = _ms(t)

    llm_tele = llm_result.telemetry
    telemetry = PipelineTelemetry(
        model=llm_tele.model,
        input_tokens=llm_tele.input_tokens,
        output_tokens=llm_tele.output_tokens,
        latency_ms=_ms(started),
        stage_latency_ms=stages,
        passes=llm_tele.passes,
        errors=llm_tele.errors,
        enable_static=enable_static,
        enable_grounding=enable_grounding,
        files_reviewed=len(parsed.files),
        files_skipped=len(parsed.skipped),
        grounding=grounded.stats,
    )
    return PipelineOutput(
        parsed_diff=parsed,
        static_findings=static_findings,
        llm_findings=llm_findings,
        findings=grounded.findings,
        verdict=verdict,
        telemetry=telemetry,
    )


async def run_llm_review(
    raw_diff: str,
    *,
    source_files: Mapping[str, str] | None = None,
    settings: Settings | None = None,
    llm_client: Any | None = None,
    reviewer: LLMReviewer | None = None,
) -> ReviewResult:
    """Only the LLM stage of ``analyze_diff`` (no static scan, no grounding)."""
    parsed = parse_diff(raw_diff)
    ctx = build_pr_context(parsed, source_files)
    reviewer = reviewer or LLMReviewer(client=llm_client, settings=settings or get_settings())
    return await reviewer.review(parsed, ctx)


def _finding_record(f: Finding) -> FindingRecord:
    return FindingRecord(
        file_path=f.file_path,
        line_start=f.line_start,
        line_end=f.line_end,
        category=f.category.value,
        severity=f.severity.value,
        confidence=f.confidence,
        title=f.title,
        explanation=f.explanation,
        suggested_fix=f.suggested_fix,
        source=f.source.value,
    )


async def persist_review(
    session: AsyncSession,
    output: PipelineOutput,
    *,
    raw_diff: str,
    title: str | None = None,
    repo_name: str | None = None,
    pr_number: int | None = None,
    pr_url: str | None = None,
    head_sha: str | None = None,
) -> ReviewRun:
    """Save the run and its findings (in ranked order) and commit."""
    run = ReviewRun(
        title=title,
        repo_name=repo_name,
        pr_number=pr_number,
        pr_url=pr_url,
        head_sha=head_sha,
        status=ReviewStatus.COMPLETED.value,
        raw_diff=raw_diff,
        verdict=output.verdict.value,
        telemetry_json=output.telemetry.model_dump(mode="json"),
        findings=[_finding_record(f) for f in output.findings],
    )
    session.add(run)
    await session.commit()
    await session.refresh(run, ["findings"])
    return run


async def run_review_pipeline(
    session: AsyncSession,
    raw_diff: str,
    *,
    title: str | None = None,
    source_files: Mapping[str, str] | None = None,
    repo_name: str | None = None,
    pr_number: int | None = None,
    pr_url: str | None = None,
    head_sha: str | None = None,
    settings: Settings | None = None,
    llm_client: Any | None = None,
    enable_static: bool = True,
    enable_grounding: bool = True,
    static_scanner: StaticScanner | None = None,
) -> tuple[ReviewRun, PipelineOutput]:
    """Analyze ``raw_diff`` and persist the result. Returns the saved run and output."""
    output = await analyze_diff(
        raw_diff,
        source_files=source_files,
        settings=settings,
        llm_client=llm_client,
        enable_static=enable_static,
        enable_grounding=enable_grounding,
        static_scanner=static_scanner,
    )
    run = await persist_review(
        session,
        output,
        raw_diff=raw_diff,
        title=title,
        repo_name=repo_name,
        pr_number=pr_number,
        pr_url=pr_url,
        head_sha=head_sha,
    )
    return run, output
