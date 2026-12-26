"""Offline evaluation + ablation benchmark for the PR Sentinel review pipeline.

Runs ``analyze_diff`` over every fixture in ``evals/ground_truth.json`` and scores the
emitted findings against the expected ones::

    backend/.venv/Scripts/python evals/run_eval.py --mode full
    backend/.venv/Scripts/python evals/run_eval.py --mode compare            # ablation table
    backend/.venv/Scripts/python evals/run_eval.py --mode compare --dry-run  # no API calls

Modes
    full        static + LLM + grounding (production configuration)
    no-static   ``enable_static=False``
    raw-llm     ``enable_static=False, enable_grounding=False``
    compare     all three, side by side

``--dry-run`` swaps the LLM for deterministic canned replies from
``evals/mock_responses.json`` (static analysis still runs for real), so CI can verify the
harness and the grounding guarantees with zero API cost. Dry-run numbers measure the
pipeline's filtering, not model quality.

Matching: an emitted finding is a true positive when it has the same ``file_path`` and
``category`` as an expected finding and its line range overlaps the expected
``line_range`` widened by ``line_tolerance``. Matching is one-to-one, so a duplicate
report of an already-matched issue counts as a false positive.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import sys
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

EVALS_DIR = Path(__file__).resolve().parent
BACKEND_DIR = EVALS_DIR.parent / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.config import Settings, get_settings  # noqa: E402
from app.models.schemas import Category, Finding, Severity  # noqa: E402
from app.services.diff_parser import ParsedDiff  # noqa: E402
from app.services.llm_reviewer import PASSES  # noqa: E402
from app.services.review_pipeline import PipelineOutput, analyze_diff  # noqa: E402

GROUND_TRUTH_PATH = EVALS_DIR / "ground_truth.json"
MOCK_RESPONSES_PATH = EVALS_DIR / "mock_responses.json"
DEFAULT_REPORT_PATH = EVALS_DIR / "latest_report.json"
DRY_RUN_MODEL = "dry-run-mock"

ModeName = Literal["full", "no-static", "raw-llm"]
MODES: dict[ModeName, dict[str, bool]] = {
    "full": {"enable_static": True, "enable_grounding": True},
    "no-static": {"enable_static": False, "enable_grounding": True},
    "raw-llm": {"enable_static": False, "enable_grounding": False},
}
SCORED_CATEGORIES: tuple[Category, ...] = (Category.BUG, Category.SECURITY, Category.MISSING_TEST)
CATEGORY_LABELS = {
    Category.BUG: "Bug",
    Category.SECURITY: "Security",
    Category.MISSING_TEST: "Missing Test",
}
BLOCKING_SEVERITIES = frozenset({Severity.CRITICAL, Severity.HIGH})


# ------------------------------------------------------------- ground truth


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ExpectedFinding(_Strict):
    category: Category
    file_path: str
    line_range: tuple[int, int]
    note: str = ""

    @model_validator(mode="after")
    def _ordered(self) -> ExpectedFinding:
        start, end = self.line_range
        if start < 1 or end < start:
            raise ValueError(f"invalid line_range {self.line_range}")
        return self


class FixtureSpec(_Strict):
    id: str
    kind: Literal["bug", "security", "missing_test", "clean"]
    description: str
    diff: str
    source_files: dict[str, str] = Field(default_factory=dict)
    is_clean_control: bool
    expected_findings: list[ExpectedFinding]

    @model_validator(mode="after")
    def _consistent(self) -> FixtureSpec:
        if self.is_clean_control != (self.kind == "clean"):
            raise ValueError(f"{self.id}: is_clean_control must match kind == 'clean'")
        if self.is_clean_control and self.expected_findings:
            raise ValueError(f"{self.id}: clean controls must not expect findings")
        if not self.is_clean_control and not self.expected_findings:
            raise ValueError(f"{self.id}: non-control fixtures need expected findings")
        return self

    def load_diff(self, root: Path = EVALS_DIR) -> str:
        return (root / self.diff).read_text(encoding="utf-8")

    def load_sources(self, root: Path = EVALS_DIR) -> dict[str, str]:
        return {
            path: (root / rel).read_text(encoding="utf-8")
            for path, rel in self.source_files.items()
        }


class GroundTruth(_Strict):
    version: int
    line_tolerance: int = Field(ge=0)
    description: str = ""
    fixtures: list[FixtureSpec]

    @model_validator(mode="after")
    def _unique(self) -> GroundTruth:
        ids = [f.id for f in self.fixtures]
        if len(ids) != len(set(ids)):
            raise ValueError("fixture ids must be unique")
        return self


def load_ground_truth(path: Path = GROUND_TRUTH_PATH) -> GroundTruth:
    return GroundTruth.model_validate_json(path.read_text(encoding="utf-8"))


# --------------------------------------------------------------- mock LLM


def load_mock_responses(path: Path = MOCK_RESPONSES_PATH) -> dict[str, dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return data["fixtures"]


class MockLLMClient:
    """Deterministic OpenAI-compatible client: answers each review pass from a script.

    ``replies`` maps pass name (``bug`` / ``security`` / ``test``) to a list of finding
    dicts; missing passes answer ``{"findings": []}``. Token usage is a stable
    characters/4 estimate so token totals are reproducible.
    """

    def __init__(self, replies: Mapping[str, list[dict[str, Any]]]) -> None:
        self.replies = dict(replies)
        self.calls: list[dict[str, Any]] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    @staticmethod
    def _pass_name(messages: Sequence[Mapping[str, str]]) -> str:
        system = messages[0]["content"]
        for spec in PASSES:
            if f"This is the {spec.name} review pass" in system:
                return spec.name
        raise ValueError("MockLLMClient: unrecognised review pass")

    async def _create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        messages = kwargs["messages"]
        content = json.dumps({"findings": self.replies.get(self._pass_name(messages), [])})
        prompt_chars = sum(len(m["content"]) for m in messages)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
            usage=SimpleNamespace(
                prompt_tokens=prompt_chars // 4, completion_tokens=len(content) // 4
            ),
        )


# ------------------------------------------------------------------ scoring


def _overlaps(f: Finding, exp: ExpectedFinding, tolerance: int) -> bool:
    lo, hi = exp.line_range
    return f.line_start <= hi + tolerance and lo - tolerance <= f.line_end


def match_findings(
    findings: Sequence[Finding], expected: Sequence[ExpectedFinding], tolerance: int
) -> list[int | None]:
    """One-to-one match, emitted index -> expected index (or ``None``).

    Exact overlaps are claimed first, then ``tolerance``-widened ones, each pass in
    ranked order, so a nearby duplicate can't steal the expectation that another
    finding hits exactly.
    """
    claimed: set[int] = set()
    out: list[int | None] = [None] * len(findings)
    for tol in dict.fromkeys((0, tolerance)):
        for n, f in enumerate(findings):
            if out[n] is not None:
                continue
            hit = next(
                (
                    i
                    for i, exp in enumerate(expected)
                    if i not in claimed
                    and exp.file_path == f.file_path
                    and exp.category == f.category
                    and _overlaps(f, exp, tol)
                ),
                None,
            )
            if hit is not None:
                claimed.add(hit)
                out[n] = hit
    return out


def is_grounded(f: Finding, parsed: ParsedDiff) -> bool:
    """Every line of the finding is a valid new-side line of a file in the diff."""
    pf = parsed.get_file(f.file_path)
    return pf is not None and all(
        n in pf.valid_new_lines for n in range(f.line_start, f.line_end + 1)
    )


class EmittedFinding(_Strict):
    file_path: str
    line_start: int
    line_end: int
    category: str
    severity: str
    confidence: float
    source: str
    title: str
    grounded: bool
    matched_expected: int | None


class FixtureScore(_Strict):
    id: str
    kind: str
    is_clean_control: bool
    verdict: str
    expected: int
    matched: int
    emitted: int
    true_positives: int
    false_positives: int
    ungrounded: int
    blocking_findings: int
    expected_by_category: dict[str, int]
    matched_by_category: dict[str, int]
    latency_s: float
    input_tokens: int
    output_tokens: int
    raw_findings: int
    dropped_ungrounded_count: int
    deduped_count: int
    dropped_low_confidence_count: int
    capped_count: int
    llm_errors: dict[str, str]
    findings: list[EmittedFinding]


def score_fixture(spec: FixtureSpec, output: PipelineOutput, tolerance: int) -> FixtureScore:
    matches = match_findings(output.findings, spec.expected_findings, tolerance)
    emitted = [
        EmittedFinding(
            file_path=f.file_path,
            line_start=f.line_start,
            line_end=f.line_end,
            category=f.category.value,
            severity=f.severity.value,
            confidence=f.confidence,
            source=f.source.value,
            title=f.title,
            grounded=is_grounded(f, output.parsed_diff),
            matched_expected=m,
        )
        for f, m in zip(output.findings, matches, strict=True)
    ]
    matched_ids = {m for m in matches if m is not None}
    exp_by_cat: dict[str, int] = {}
    hit_by_cat: dict[str, int] = {}
    for i, exp in enumerate(spec.expected_findings):
        exp_by_cat[exp.category.value] = exp_by_cat.get(exp.category.value, 0) + 1
        if i in matched_ids:
            hit_by_cat[exp.category.value] = hit_by_cat.get(exp.category.value, 0) + 1
    tele = output.telemetry
    stats = tele.grounding
    tp = sum(m is not None for m in matches)
    return FixtureScore(
        id=spec.id,
        kind=spec.kind,
        is_clean_control=spec.is_clean_control,
        verdict=output.verdict.value,
        expected=len(spec.expected_findings),
        matched=len(matched_ids),
        emitted=len(emitted),
        true_positives=tp,
        false_positives=len(emitted) - tp,
        ungrounded=sum(not e.grounded for e in emitted),
        blocking_findings=sum(f.severity in BLOCKING_SEVERITIES for f in output.findings),
        expected_by_category=exp_by_cat,
        matched_by_category=hit_by_cat,
        latency_s=round(tele.latency_ms / 1000, 4),
        input_tokens=tele.input_tokens,
        output_tokens=tele.output_tokens,
        raw_findings=stats.raw_static_count + stats.raw_llm_count,
        dropped_ungrounded_count=stats.dropped_ungrounded_count,
        deduped_count=stats.deduped_count,
        dropped_low_confidence_count=stats.dropped_low_confidence_count,
        capped_count=stats.capped_count,
        llm_errors=dict(tele.errors),
        findings=emitted,
    )


class CategoryRecall(_Strict):
    expected: int
    found: int
    recall: float | None


class ModeReport(_Strict):
    mode: str
    enable_static: bool
    enable_grounding: bool
    fixtures_evaluated: int
    recall_by_category: dict[str, CategoryRecall]
    overall_recall: float | None
    precision: float | None
    true_positives: int
    emitted_findings: int
    clean_controls: int
    clean_controls_flagged: int
    clean_pr_false_positive_rate: float | None
    clean_pr_findings: int
    valid_line_grounding_rate: float | None
    mean_latency_s: float
    input_tokens: int
    output_tokens: int
    total_tokens: int
    dropped_ungrounded_count: int
    deduped_count: int
    dropped_low_confidence_count: int
    capped_count: int
    llm_error_count: int
    fixtures: list[FixtureScore]


def _ratio(num: int, den: int) -> float | None:
    return round(num / den, 4) if den else None


def aggregate(mode: ModeName, scores: Sequence[FixtureScore]) -> ModeReport:
    recall: dict[str, CategoryRecall] = {}
    for cat in SCORED_CATEGORIES:
        exp = sum(s.expected_by_category.get(cat.value, 0) for s in scores)
        hit = sum(s.matched_by_category.get(cat.value, 0) for s in scores)
        recall[cat.value] = CategoryRecall(expected=exp, found=hit, recall=_ratio(hit, exp))
    controls = [s for s in scores if s.is_clean_control]
    flagged = sum(s.blocking_findings > 0 for s in controls)
    emitted = sum(s.emitted for s in scores)
    tp = sum(s.true_positives for s in scores)
    in_tok = sum(s.input_tokens for s in scores)
    out_tok = sum(s.output_tokens for s in scores)
    return ModeReport(
        mode=mode,
        **MODES[mode],
        fixtures_evaluated=len(scores),
        recall_by_category=recall,
        overall_recall=_ratio(sum(s.matched for s in scores), sum(s.expected for s in scores)),
        precision=_ratio(tp, emitted),
        true_positives=tp,
        emitted_findings=emitted,
        clean_controls=len(controls),
        clean_controls_flagged=flagged,
        clean_pr_false_positive_rate=_ratio(flagged, len(controls)),
        clean_pr_findings=sum(s.emitted for s in controls),
        valid_line_grounding_rate=_ratio(emitted - sum(s.ungrounded for s in scores), emitted),
        mean_latency_s=round(statistics.fmean(s.latency_s for s in scores), 4) if scores else 0.0,
        input_tokens=in_tok,
        output_tokens=out_tok,
        total_tokens=in_tok + out_tok,
        dropped_ungrounded_count=sum(s.dropped_ungrounded_count for s in scores),
        deduped_count=sum(s.deduped_count for s in scores),
        dropped_low_confidence_count=sum(s.dropped_low_confidence_count for s in scores),
        capped_count=sum(s.capped_count for s in scores),
        llm_error_count=sum(len(s.llm_errors) for s in scores),
        fixtures=list(scores),
    )


class EvalReport(_Strict):
    generated_at: str
    dry_run: bool
    model: str
    line_tolerance: int
    min_confidence: float
    max_findings_per_pr: int
    modes: dict[str, ModeReport]


# ------------------------------------------------------------------- runner


def dry_run_settings() -> Settings:
    """Repo defaults only (no .env), so dry-run scores never depend on the machine."""
    return Settings(_env_file=None, llm_model=DRY_RUN_MODEL)  # type: ignore[call-arg]


async def evaluate_mode(
    mode: ModeName,
    truth: GroundTruth,
    *,
    settings: Settings,
    dry_run: bool,
    mocks: Mapping[str, Mapping[str, list[dict[str, Any]]]] | None = None,
    root: Path = EVALS_DIR,
) -> ModeReport:
    scores: list[FixtureScore] = []
    for spec in truth.fixtures:
        client = MockLLMClient((mocks or {}).get(spec.id, {})) if dry_run else None
        output = await analyze_diff(
            spec.load_diff(root),
            source_files=spec.load_sources(root),
            settings=settings,
            llm_client=client,
            **MODES[mode],
        )
        scores.append(score_fixture(spec, output, truth.line_tolerance))
    return aggregate(mode, scores)


async def run_eval(
    modes: Sequence[ModeName],
    *,
    dry_run: bool,
    truth: GroundTruth | None = None,
    settings: Settings | None = None,
    only: Sequence[str] | None = None,
) -> EvalReport:
    truth = truth or load_ground_truth()
    if only:
        unknown = set(only) - {f.id for f in truth.fixtures}
        if unknown:
            raise ValueError(f"unknown fixture id(s): {', '.join(sorted(unknown))}")
        truth = truth.model_copy(update={"fixtures": [f for f in truth.fixtures if f.id in only]})
    settings = settings or (dry_run_settings() if dry_run else get_settings())
    mocks = load_mock_responses() if dry_run else None
    reports = {
        mode: await evaluate_mode(mode, truth, settings=settings, dry_run=dry_run, mocks=mocks)
        for mode in modes
    }
    return EvalReport(
        generated_at=datetime.now(UTC).isoformat(timespec="seconds"),
        dry_run=dry_run,
        model=settings.llm_model,
        line_tolerance=truth.line_tolerance,
        min_confidence=settings.min_confidence,
        max_findings_per_pr=settings.max_findings_per_pr,
        modes=reports,
    )


# ----------------------------------------------------------------- markdown


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value * 100:.1f}%"


def _recall_cell(r: CategoryRecall) -> str:
    return f"{_pct(r.recall)} ({r.found}/{r.expected})"


def _metric_rows(m: ModeReport) -> list[tuple[str, str]]:
    rows = [
        (f"Recall: {CATEGORY_LABELS[c]}", _recall_cell(m.recall_by_category[c.value]))
        for c in SCORED_CATEGORIES
    ]
    rows += [
        ("Overall recall", _pct(m.overall_recall)),
        ("Precision", f"{_pct(m.precision)} ({m.true_positives}/{m.emitted_findings})"),
        (
            "Clean-PR false-positive rate",
            f"{_pct(m.clean_pr_false_positive_rate)} "
            f"({m.clean_controls_flagged}/{m.clean_controls})",
        ),
        ("Findings on clean PRs", str(m.clean_pr_findings)),
        ("Valid-line grounding rate", _pct(m.valid_line_grounding_rate)),
        ("Mean latency (s)", f"{m.mean_latency_s:.2f}"),
        ("Total tokens", f"{m.total_tokens:,}"),
        ("dropped_ungrounded_count", str(m.dropped_ungrounded_count)),
        ("deduped_count", str(m.deduped_count)),
        ("dropped_low_confidence_count", str(m.dropped_low_confidence_count)),
    ]
    if m.llm_error_count:
        rows.append(("LLM pass errors", str(m.llm_error_count)))
    return rows


def _table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


def _title(report: EvalReport) -> str:
    kind = "dry run, mock LLM" if report.dry_run else f"model `{report.model}`"
    return f"{len(next(iter(report.modes.values())).fixtures)} fixtures, {kind}"


def render_scorecard(report: EvalReport, mode: str) -> str:
    m = report.modes[mode]
    flags = f"static={'on' if m.enable_static else 'off'}, "
    flags += f"grounding={'on' if m.enable_grounding else 'off'}"
    parts = [
        f"## PR Sentinel eval: `{mode}` ({flags}; {_title(report)})",
        "",
        _table(["Metric", "Value"], _metric_rows(m)),
        "",
        "### Per fixture",
        "",
        _table(
            ["Fixture", "Kind", "Matched", "TP / Emitted", "Ungrounded", "Verdict", "Latency"],
            [
                [
                    s.id,
                    s.kind,
                    f"{s.matched}/{s.expected}",
                    f"{s.true_positives}/{s.emitted}",
                    str(s.ungrounded),
                    s.verdict,
                    f"{s.latency_s:.2f}s",
                ]
                for s in m.fixtures
            ],
        ),
    ]
    return "\n".join(parts)


def render_comparison(report: EvalReport) -> str:
    modes = list(report.modes)
    columns = [_metric_rows(report.modes[m]) for m in modes]
    labels = [label for label, _ in columns[0]]
    rows = [[label, *(dict(col).get(label, "") for col in columns)] for label in labels]
    header = ["Metric", *(f"`{m}`" for m in modes)]
    return "\n".join([f"## PR Sentinel ablation ({_title(report)})", "", _table(header, rows)])


# ---------------------------------------------------------------------- CLI


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--mode",
        choices=[*MODES, "compare"],
        default="full",
        help="pipeline configuration to evaluate (compare = all three side by side)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="use deterministic mock LLM replies (no API calls, no cost)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_REPORT_PATH,
        help=f"JSON report path (default: {DEFAULT_REPORT_PATH.relative_to(EVALS_DIR.parent)})",
    )
    parser.add_argument(
        "--only", nargs="+", metavar="FIXTURE_ID", help="evaluate only these fixture ids"
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    modes: list[ModeName] = list(MODES) if args.mode == "compare" else [args.mode]
    if not args.dry_run and not get_settings().llm_model:
        print("LLM_MODEL is not configured: set it in .env or pass --dry-run.", file=sys.stderr)
        return 2
    try:
        report = asyncio.run(run_eval(modes, dry_run=args.dry_run, only=args.only))
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.mode == "compare":
        print(render_comparison(report))
        print()
    for mode in modes:
        print(render_scorecard(report, mode))
        print()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")
    print(f"Report written to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
