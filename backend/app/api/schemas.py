"""Request / response models for the REST API (not LLM outputs)."""

from __future__ import annotations

from datetime import UTC, datetime

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.models.schemas import Category, FeedbackVerdict, Severity, Source, Verdict
from app.services.diff_parser import ParsedDiff
from app.services.grounding import GroundingStats
from app.services.review_pipeline import PipelineTelemetry

MAX_DIFF_CHARS = 2_000_000
MAX_NOTE_CHARS = 4_000


def _as_utc(value: datetime) -> datetime:
    # SQLite drops tzinfo on read; every timestamp we store is UTC.
    return value.replace(tzinfo=UTC) if value.tzinfo is None else value


class _ORMModel(BaseModel):
    model_config = ConfigDict(from_attributes=True)


# ------------------------------------------------------------------ requests


class AnalyzeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    raw_diff: str | None = Field(default=None, max_length=MAX_DIFF_CHARS)
    title: str | None = Field(default=None, max_length=500)
    source_files: dict[str, str] | None = None
    # Phase 5: fetch the diff from GitHub. Accepted but answered with 501 for now.
    pr_url: str | None = Field(default=None, max_length=2048)
    enable_static: bool = True
    enable_grounding: bool = True

    @model_validator(mode="after")
    def _need_a_diff(self) -> AnalyzeRequest:
        if self.pr_url is None and self.raw_diff is None:
            raise ValueError("raw_diff is required (pr_url fetching is not available yet)")
        return self


class FeedbackRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    verdict: FeedbackVerdict
    note: str | None = Field(default=None, max_length=MAX_NOTE_CHARS)


# ----------------------------------------------------------------- responses


class FeedbackRead(_ORMModel):
    id: int
    finding_id: int
    verdict: FeedbackVerdict
    note: str | None
    created_at: datetime
    updated_at: datetime

    _utc = field_validator("created_at", "updated_at")(_as_utc)


class FindingRead(_ORMModel):
    id: int
    file_path: str
    line_start: int
    line_end: int
    category: Category
    severity: Severity
    confidence: float
    title: str
    explanation: str
    suggested_fix: str
    source: Source
    feedback: FeedbackRead | None = None


class RunMetadata(_ORMModel):
    id: int
    title: str | None
    repo_name: str | None
    pr_number: int | None
    pr_url: str | None
    status: str
    verdict: Verdict
    created_at: datetime

    _utc = field_validator("created_at")(_as_utc)


class ReviewDetail(BaseModel):
    run: RunMetadata
    verdict: Verdict
    findings: list[FindingRead]
    grounding_stats: GroundingStats
    telemetry: PipelineTelemetry
    raw_diff: str
    diff: ParsedDiff


class ReviewSummary(RunMetadata):
    finding_count: int = 0
    severity_counts: dict[str, int] = Field(default_factory=dict)
    category_counts: dict[str, int] = Field(default_factory=dict)
    model: str = ""
    latency_ms: float = 0.0


class ReviewList(BaseModel):
    items: list[ReviewSummary]
    total: int
    page: int
    page_size: int


class FeedbackStats(BaseModel):
    total: int
    helpful: int
    false_positive: int
    helpful_rate: float | None
    false_positive_rate: float | None


class StatsResponse(BaseModel):
    total_reviews: int
    total_findings: int
    verdicts: dict[str, int]
    findings_by_category: dict[str, int]
    findings_by_source: dict[str, int]
    findings_by_severity: dict[str, int]
    feedback: FeedbackStats
