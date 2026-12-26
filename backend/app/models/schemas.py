"""Pydantic v2 schemas. All LLM structured outputs must use these strict models."""

from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, model_validator


class StrictModel(BaseModel):
    """Base for LLM structured outputs: no extra keys, no type coercion."""

    model_config = ConfigDict(extra="forbid", strict=True)


class Category(StrEnum):
    BUG = "bug"
    SECURITY = "security"
    MISSING_TEST = "missing_test"
    MAINTAINABILITY = "maintainability"


class Severity(StrEnum):
    CRITICAL = "critical"
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


class Source(StrEnum):
    STATIC = "static"
    LLM = "llm"
    HYBRID = "hybrid"


class Finding(StrictModel):
    file_path: str = Field(min_length=1)
    line_start: int = Field(ge=1)
    line_end: int = Field(ge=1)
    category: Category
    severity: Severity
    confidence: float = Field(ge=0.0, le=1.0)
    title: str = Field(min_length=1, max_length=200)
    explanation: str = Field(min_length=1)
    suggested_fix: str
    source: Source

    @model_validator(mode="after")
    def _check_line_range(self) -> "Finding":
        if self.line_end < self.line_start:
            raise ValueError("line_end must be >= line_start")
        return self


class LLMReviewOutput(StrictModel):
    """Structured output schema the LLM must return."""

    findings: list[Finding]


class ReviewStatus(StrEnum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


class Verdict(StrEnum):
    """Overall review outcome (mirrors GitHub's pull request review events)."""

    APPROVE = "APPROVE"
    COMMENT = "COMMENT"
    REQUEST_CHANGES = "REQUEST_CHANGES"


class FeedbackVerdict(StrEnum):
    HELPFUL = "helpful"
    FALSE_POSITIVE = "false_positive"


class HealthResponse(BaseModel):
    status: str
    app: str
    database: str
