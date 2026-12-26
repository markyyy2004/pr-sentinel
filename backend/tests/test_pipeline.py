import json
from typing import Any

import pytest
from sqlalchemy import func, select

from app.config import Settings
from app.models.db import FindingRecord, ReviewRun, init_db, make_engine, make_sessionmaker
from app.models.schemas import Category, Finding, Severity, Source, Verdict
from app.services.diff_parser import DiffParseError, ParsedDiff, parse_diff
from app.services.grounding import (
    compute_verdict,
    finalize_findings,
    finalize_findings_with_stats,
)
from app.services.review_pipeline import (
    PipelineTelemetry,
    analyze_diff,
    run_llm_review,
    run_review_pipeline,
)
from tests.fakes import DIFF, MALFORMED_DIFF, PATH, SOURCE, FakeLLMClient, finding_json

GROUNDING_DIFF = """\
diff --git a/a.py b/a.py
--- a/a.py
+++ b/a.py
@@ -10,3 +10,4 @@
 x = 1
-y = 2
+y = 3
+z = 4
 w = 5
@@ -30,1 +31,2 @@
 q = 1
+r = 2
"""
RULES: dict[str, Any] = {"min_confidence": 0.65, "max_findings": 8, "window": 2}


def f(line: int, **kw: Any) -> Finding:
    data: dict[str, Any] = {
        "file_path": "a.py",
        "line_start": line,
        "line_end": line,
        "category": Category.BUG,
        "severity": Severity.MEDIUM,
        "confidence": 0.8,
        "title": f"finding at {line}",
        "explanation": "e",
        "suggested_fix": "s",
        "source": Source.LLM,
    }
    return Finding(**(data | kw))


def static(line: int, **kw: Any) -> Finding:
    return f(
        line,
        **({"source": Source.STATIC, "category": Category.SECURITY, "confidence": 1.0} | kw),
    )


@pytest.fixture
def grounding_parsed() -> ParsedDiff:
    return parse_diff(GROUNDING_DIFF)


@pytest.fixture
def settings(tmp_path) -> Settings:
    return Settings(
        _env_file=None,
        llm_model="test-model",
        llm_api_key="k",
        database_url=f"sqlite+aiosqlite:///{tmp_path / 'pipeline.db'}",
    )


@pytest.fixture
async def session(settings):
    engine = make_engine(settings.database_url)
    await init_db(engine)
    async with make_sessionmaker(engine)() as s:
        yield s
    await engine.dispose()


async def no_static(parsed: ParsedDiff, sources: Any) -> list[Finding]:
    return []


# ------------------------------------------------------------ grounding stats


def _scenario() -> tuple[list[Finding], list[Finding]]:
    statics = [
        static(11, severity=Severity.HIGH),  # merged with the LLM finding on L12
        static(50),  # not a diff line
    ]
    llm = [
        f(12, category=Category.SECURITY, title="llm sec"),  # folded into hybrid
        f(31, confidence=0.9),
        f(32, confidence=0.7),  # same category within ±2 of L31 -> duplicate
        f(13, category=Category.MAINTAINABILITY, confidence=0.5),  # below the floor
        f(1, file_path="other.py"),  # file not in the diff
    ]
    return statics, llm


def test_stats_count_every_stage(grounding_parsed):
    statics, llm = _scenario()
    result = finalize_findings_with_stats(statics, llm, grounding_parsed, **RULES)
    s = result.stats
    assert (s.raw_static_count, s.raw_llm_count) == (2, 5)
    assert s.dropped_ungrounded_count == 2
    assert s.deduped_count == 2
    assert s.dropped_low_confidence_count == 1
    assert s.capped_count == 0
    assert s.final_count == len(result.findings) == 2
    hybrid, other = result.findings
    assert hybrid.source is Source.HYBRID and hybrid.line_start == 11
    assert other.line_start == 31 and other.confidence == 0.9


def test_stats_count_cap(grounding_parsed):
    statics, llm = _scenario()
    result = finalize_findings_with_stats(
        statics, llm, grounding_parsed, **(RULES | {"max_findings": 1})
    )
    assert result.stats.capped_count == 1
    assert result.stats.final_count == 1
    assert result.findings[0].source is Source.HYBRID  # highest severity survives


def test_stats_invariant_holds(grounding_parsed):
    statics, llm = _scenario()
    s = finalize_findings_with_stats(statics, llm, grounding_parsed, **RULES).stats
    removed = (
        s.dropped_ungrounded_count
        + s.deduped_count
        + s.dropped_low_confidence_count
        + s.capped_count
    )
    assert s.raw_static_count + s.raw_llm_count - removed == s.final_count


def test_finalize_findings_matches_with_stats(grounding_parsed):
    statics, llm = _scenario()
    assert finalize_findings(statics, llm, grounding_parsed, **RULES) == (
        finalize_findings_with_stats(statics, llm, grounding_parsed, **RULES).findings
    )


def test_grounding_disabled_keeps_everything(grounding_parsed):
    statics, llm = _scenario()
    result = finalize_findings_with_stats(
        statics, llm, grounding_parsed, **RULES, enable_grounding=False
    )
    s = result.stats
    assert not s.grounding_enabled
    assert len(result.findings) == s.final_count == 7
    assert s.dropped_ungrounded_count == s.deduped_count == 0
    assert s.dropped_low_confidence_count == s.capped_count == 0
    assert result.findings[0].severity is Severity.HIGH  # still ranked


def test_stats_empty(grounding_parsed):
    result = finalize_findings_with_stats([], [], grounding_parsed, **RULES)
    assert result.findings == []
    assert result.stats.final_count == 0


# -------------------------------------------------------------------- verdict


@pytest.mark.parametrize(
    ("findings", "expected"),
    [
        ([], Verdict.APPROVE),
        ([f(11, severity=Severity.CRITICAL, category=Category.BUG)], Verdict.REQUEST_CHANGES),
        ([f(11, severity=Severity.HIGH, category=Category.SECURITY)], Verdict.REQUEST_CHANGES),
        ([f(11, severity=Severity.MEDIUM, category=Category.SECURITY)], Verdict.COMMENT),
        ([f(11, severity=Severity.LOW, category=Category.BUG)], Verdict.COMMENT),
        # high severity, but not a bug/security finding
        ([f(11, severity=Severity.CRITICAL, category=Category.MISSING_TEST)], Verdict.COMMENT),
        ([f(11, severity=Severity.HIGH, category=Category.MAINTAINABILITY)], Verdict.COMMENT),
        (
            [
                f(11, severity=Severity.LOW),
                f(12, severity=Severity.HIGH, category=Category.BUG),
            ],
            Verdict.REQUEST_CHANGES,
        ),
    ],
)
def test_compute_verdict(findings, expected):
    assert compute_verdict(findings) is expected


def test_compute_verdict_accepts_iterators():
    assert compute_verdict(iter([f(11, severity=Severity.LOW)])) is Verdict.COMMENT


# ---------------------------------------------------------------- analyze_diff


async def test_analyze_diff_end_to_end_with_real_static_scanner(settings):
    client = FakeLLMClient(
        {
            "bug": [finding_json()],
            "security": [
                finding_json(
                    line_start=6,
                    line_end=6,
                    category="security",
                    severity="critical",
                    title="Command injection",
                    confidence=0.95,
                )
            ],
        }
    )
    out = await analyze_diff(
        DIFF, source_files={PATH: SOURCE}, settings=settings, llm_client=client
    )

    assert len(client.calls) == 3  # bug, security and test passes
    by_line = {x.line_start: x for x in out.findings}
    # bandit B602 (L6) + the LLM security finding on L6 -> one hybrid finding
    assert by_line[6].source is Source.HYBRID
    assert by_line[6].severity is Severity.CRITICAL
    assert by_line[7].source is Source.LLM
    assert out.verdict is Verdict.REQUEST_CHANGES

    tele = out.telemetry
    assert tele.model == "test-model"
    assert (tele.input_tokens, tele.output_tokens) == (300, 60)
    assert {p.name for p in tele.passes} == {"bug", "security", "test"}
    assert {"parse", "context", "static", "llm", "grounding"} <= set(tele.stage_latency_ms)
    assert tele.latency_ms >= 0
    assert tele.files_reviewed == 1
    g = tele.grounding
    assert g.raw_static_count == len(out.static_findings) >= 1
    assert g.raw_llm_count == len(out.llm_findings) == 2
    assert g.deduped_count >= 1
    assert g.final_count == len(out.findings)


async def test_analyze_diff_static_disabled_skips_scanner(settings):
    calls: list[ParsedDiff] = []

    async def scanner(parsed: ParsedDiff, sources: Any) -> list[Finding]:
        calls.append(parsed)
        return []

    out = await analyze_diff(
        DIFF,
        settings=settings,
        llm_client=FakeLLMClient(),
        enable_static=False,
        static_scanner=scanner,
    )
    assert calls == []
    assert out.static_findings == []
    assert out.telemetry.enable_static is False
    assert "static" not in out.telemetry.stage_latency_ms
    assert out.verdict is Verdict.APPROVE


async def test_analyze_diff_uses_injected_static_scanner(settings):
    async def scanner(parsed: ParsedDiff, sources: Any) -> list[Finding]:
        data = finding_json(line_start=6, line_end=6, severity="low", source="static")
        return [Finding.model_validate_json(json.dumps(data))]

    out = await analyze_diff(
        DIFF, settings=settings, llm_client=FakeLLMClient(), static_scanner=scanner
    )
    assert [x.source for x in out.findings] == [Source.STATIC]
    assert out.verdict is Verdict.COMMENT


async def test_analyze_diff_grounding_disabled_keeps_ungrounded(settings):
    client = FakeLLMClient(
        {"bug": [finding_json(line_start=99, line_end=99), finding_json(confidence=0.1)]}
    )
    grounded = await analyze_diff(
        DIFF, settings=settings, llm_client=client, static_scanner=no_static
    )
    raw = await analyze_diff(
        DIFF,
        settings=settings,
        llm_client=client,
        static_scanner=no_static,
        enable_grounding=False,
    )
    assert grounded.findings == []
    assert grounded.telemetry.grounding.dropped_ungrounded_count == 1
    assert grounded.telemetry.grounding.dropped_low_confidence_count == 1
    assert len(raw.findings) == 2
    assert raw.telemetry.enable_grounding is False


async def test_analyze_diff_reuses_precomputed_llm_result(settings):
    client = FakeLLMClient(
        {"bug": [finding_json()], "security": [finding_json(line_start=99, line_end=99)]}
    )
    llm = await run_llm_review(
        DIFF, source_files={PATH: SOURCE}, settings=settings, llm_client=client
    )
    assert len(client.calls) == 3

    full = await analyze_diff(DIFF, source_files={PATH: SOURCE}, settings=settings, llm_result=llm)
    raw = await analyze_diff(
        DIFF, settings=settings, llm_result=llm, enable_static=False, enable_grounding=False
    )
    assert len(client.calls) == 3  # neither configuration called the LLM again
    assert "llm" not in full.telemetry.stage_latency_ms
    assert full.llm_findings == raw.llm_findings and len(raw.llm_findings) == 2
    assert full.telemetry.input_tokens == raw.telemetry.input_tokens == 300
    assert full.static_findings and not raw.static_findings
    assert len(raw.findings) == 2  # ungrounded L99 kept without grounding
    assert all(f.line_start != 99 for f in full.findings)


async def test_analyze_diff_records_llm_errors(settings):
    client = FakeLLMClient({"bug": "this is not json"})
    out = await analyze_diff(DIFF, settings=settings, llm_client=client, static_scanner=no_static)
    assert "bug" in out.telemetry.errors
    assert out.findings == []
    assert out.verdict is Verdict.APPROVE


async def test_analyze_diff_empty_diff_skips_llm(settings):
    client = FakeLLMClient()
    out = await analyze_diff("", settings=settings, llm_client=client)
    assert client.calls == []
    assert out.findings == [] and out.verdict is Verdict.APPROVE


async def test_analyze_diff_malformed_raises(settings):
    with pytest.raises(DiffParseError):
        await analyze_diff(MALFORMED_DIFF, settings=settings, llm_client=FakeLLMClient())


# --------------------------------------------------------------- persistence


async def test_run_review_pipeline_persists(session, settings):
    client = FakeLLMClient(
        {
            "bug": [finding_json()],
            "test": [finding_json(category="missing_test", severity="low", line_start=4)],
        }
    )
    run, out = await run_review_pipeline(
        session,
        DIFF,
        title="Add login",
        repo_name="acme/app",
        pr_number=7,
        settings=settings,
        llm_client=client,
        static_scanner=no_static,
    )
    assert run.id is not None
    assert run.title == "Add login" and run.repo_name == "acme/app" and run.pr_number == 7
    assert run.raw_diff == DIFF
    assert run.verdict == Verdict.REQUEST_CHANGES.value
    assert [r.title for r in run.findings] == [x.title for x in out.findings]
    assert run.findings[0].severity == "high"  # ranked order preserved

    stored = PipelineTelemetry.model_validate(run.telemetry_json)
    assert stored == out.telemetry
    assert stored.grounding.final_count == 2

    count = await session.scalar(select(func.count()).select_from(FindingRecord))
    assert count == 2
    assert await session.scalar(select(func.count()).select_from(ReviewRun)) == 1


async def test_run_review_pipeline_persists_approve(session, settings):
    run, _ = await run_review_pipeline(
        session, DIFF, settings=settings, llm_client=FakeLLMClient(), static_scanner=no_static
    )
    assert run.verdict == Verdict.APPROVE.value
    assert run.findings == []
    assert run.created_at is not None
