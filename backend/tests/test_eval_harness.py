"""Integrity + scoring tests for the offline eval suite in ``evals/``.

Every fixture must parse cleanly, every ground-truth range must sit on valid new-side
diff lines, and the ``--dry-run`` harness must score deterministically with zero API
calls (the mock LLM is in-process; static analysis runs for real).
"""

from __future__ import annotations

import importlib.util
import json
import re
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from app.models.schemas import Category, Finding, Severity, Source
from app.services.context_builder import build_pr_context, is_test_file
from app.services.diff_parser import parse_diff
from app.services.llm_reviewer import PASSES

EVALS_DIR = Path(__file__).resolve().parents[2] / "evals"


def _load_run_eval() -> ModuleType:
    spec = importlib.util.spec_from_file_location("run_eval", EVALS_DIR / "run_eval.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["run_eval"] = module  # pydantic resolves annotations via sys.modules
    spec.loader.exec_module(module)
    return module


run_eval = _load_run_eval()
TRUTH = run_eval.load_ground_truth()
FIXTURES = TRUTH.fixtures
FIXTURE_IDS = [f.id for f in FIXTURES]


# ------------------------------------------------------------- dataset shape


def test_dataset_has_twelve_fixtures_three_per_kind() -> None:
    assert len(FIXTURES) == 12
    kinds = [f.kind for f in FIXTURES]
    assert {k: kinds.count(k) for k in set(kinds)} == {
        "bug": 3,
        "security": 3,
        "missing_test": 3,
        "clean": 3,
    }
    assert sum(f.is_clean_control for f in FIXTURES) == 3


def test_every_dataset_file_is_referenced() -> None:
    referenced = {f.diff for f in FIXTURES} | {
        rel for f in FIXTURES for rel in f.source_files.values()
    }
    on_disk = {f"dataset/{p.name}" for p in (EVALS_DIR / "dataset").iterdir()}
    assert on_disk == referenced


@pytest.mark.parametrize("fixture", FIXTURES, ids=FIXTURE_IDS)
def test_fixture_parses_cleanly(fixture: Any) -> None:
    parsed = parse_diff(fixture.load_diff())
    assert parsed.files, "diff produced no files"
    assert not parsed.skipped
    for pf in parsed.files:
        assert pf.valid_new_lines and pf.added_lines


@pytest.mark.parametrize("fixture", FIXTURES, ids=FIXTURE_IDS)
def test_ground_truth_ranges_are_on_valid_added_lines(fixture: Any) -> None:
    parsed = parse_diff(fixture.load_diff())
    for exp in fixture.expected_findings:
        pf = parsed.get_file(exp.file_path)
        assert pf is not None, f"{exp.file_path} is not in the diff"
        start, end = exp.line_range
        missing = [n for n in range(start, end + 1) if n not in pf.valid_new_lines]
        assert not missing, f"lines {missing} are not valid new-side lines"
        assert start in pf.added_lines, f"L{start} must be an added line"


@pytest.mark.parametrize("fixture", FIXTURES, ids=FIXTURE_IDS)
def test_source_files_match_diff_new_side(fixture: Any) -> None:
    parsed = parse_diff(fixture.load_diff())
    sources = fixture.load_sources()
    assert sources, "every fixture ships its primary source file"
    for path, text in sources.items():
        pf = parsed.get_file(path)
        assert pf is not None
        lines = text.splitlines()
        for hunk in pf.hunks:
            for n, content in hunk.target_lines.items():
                assert lines[n - 1] == content, f"{path}:L{n} differs from the diff"


@pytest.mark.parametrize("fixture", FIXTURES, ids=FIXTURE_IDS)
def test_test_coverage_matches_fixture_kind(fixture: Any) -> None:
    parsed = parse_diff(fixture.load_diff())
    ctx = build_pr_context(parsed, fixture.load_sources())
    changed_tests = [p for p in parsed.file_paths if is_test_file(p)]
    if fixture.kind == "missing_test":
        assert not changed_tests
        assert set(fixture.source_files) <= set(ctx.untested_source_files)
    else:
        assert changed_tests, "bug/security/clean fixtures change a test file"
        assert not ctx.untested_source_files


def test_mock_responses_are_valid_findings() -> None:
    mocks = run_eval.load_mock_responses()
    assert set(mocks) == set(FIXTURE_IDS)
    pass_names = {p.name for p in PASSES}
    for replies in mocks.values():
        assert set(replies) <= pass_names
        for findings in replies.values():
            for f in findings:
                Finding.model_validate_json(json.dumps(f))


# ------------------------------------------------------------------ matching


def _finding(line: int, end: int | None = None, **kw: Any) -> Finding:
    data: dict[str, Any] = {
        "file_path": "a.py",
        "line_start": line,
        "line_end": end or line,
        "category": Category.BUG,
        "severity": Severity.HIGH,
        "confidence": 0.9,
        "title": "t",
        "explanation": "e",
        "suggested_fix": "s",
        "source": Source.LLM,
    }
    return Finding(**(data | kw))


def _expected(lo: int, hi: int, category: str = "bug") -> Any:
    return run_eval.ExpectedFinding(category=category, file_path="a.py", line_range=(lo, hi))


def test_match_respects_tolerance_category_and_file() -> None:
    exp = [_expected(10, 12)]
    assert run_eval.match_findings([_finding(14)], exp, 2) == [0]
    assert run_eval.match_findings([_finding(15)], exp, 2) == [None]
    assert run_eval.match_findings([_finding(7, 8)], exp, 2) == [0]
    assert run_eval.match_findings([_finding(11, category=Category.SECURITY)], exp, 2) == [None]
    assert run_eval.match_findings([_finding(11, file_path="b.py")], exp, 2) == [None]


def test_match_is_one_to_one() -> None:
    exp = [_expected(10, 10), _expected(20, 20)]
    got = run_eval.match_findings([_finding(10), _finding(11), _finding(20)], exp, 2)
    assert got == [0, None, 1]


def test_match_prefers_exact_overlap_over_tolerance() -> None:
    exp = [_expected(34, 35), _expected(36, 36)]
    # Ranked order: a duplicate on L35 comes before the real L36 finding.
    got = run_eval.match_findings([_finding(34), _finding(35), _finding(36)], exp, 2)
    assert got == [0, None, 1]


def test_expected_finding_rejects_inverted_range() -> None:
    with pytest.raises(ValueError):
        _expected(5, 4)


# ------------------------------------------------------------------ dry run


@pytest.fixture(scope="module")
def dry_report() -> Any:
    import asyncio

    return asyncio.run(run_eval.run_eval(list(run_eval.MODES), dry_run=True))


def test_dry_run_makes_no_real_llm_calls(dry_report: Any) -> None:
    assert dry_report.dry_run
    assert dry_report.model == run_eval.DRY_RUN_MODEL
    for mode in dry_report.modes.values():
        assert mode.llm_error_count == 0
        assert mode.total_tokens > 0  # mock usage is reported, deterministically


def test_full_mode_is_fully_grounded_with_no_clean_pr_false_positives(dry_report: Any) -> None:
    full = dry_report.modes["full"]
    assert full.fixtures_evaluated == 12
    assert full.valid_line_grounding_rate == 1.0
    assert all(f.grounded for s in full.fixtures for f in s.findings)
    assert full.clean_pr_false_positive_rate == 0.0
    assert full.recall_by_category["security"].recall == 1.0
    assert full.recall_by_category["missing_test"].recall == 1.0
    assert full.dropped_ungrounded_count > 0  # the mock hallucinations were caught


def test_grounding_stage_counters_are_consistent(dry_report: Any) -> None:
    for mode in dry_report.modes.values():
        for s in mode.fixtures:
            dropped = (
                s.dropped_ungrounded_count
                + s.deduped_count
                + s.dropped_low_confidence_count
                + s.capped_count
            )
            assert s.raw_findings - dropped == s.emitted
            assert s.true_positives + s.false_positives == s.emitted


def test_ablation_shows_each_stage_pulling_its_weight(dry_report: Any) -> None:
    full, no_static, raw = (dry_report.modes[m] for m in ("full", "no-static", "raw-llm"))
    # Static analysis adds recall (mutable default, corroborated SQL injection).
    assert full.overall_recall > no_static.overall_recall
    # Without grounding, hallucinated lines and noise reach the user.
    assert raw.valid_line_grounding_rate < 1.0
    assert raw.precision < no_static.precision
    assert raw.clean_pr_false_positive_rate > 0.0
    assert raw.dropped_ungrounded_count == raw.deduped_count == 0


def test_dry_run_is_deterministic(dry_report: Any) -> None:
    import asyncio

    again = asyncio.run(run_eval.run_eval(["raw-llm"], dry_run=True))
    a, b = dry_report.modes["raw-llm"], again.modes["raw-llm"]
    strip = {"fixtures": {"__all__": {"latency_s"}}, "mean_latency_s": True}
    assert a.model_dump(exclude=strip) == b.model_dump(exclude=strip)


def test_cli_dry_run_writes_report_and_scorecard(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "report.json"
    code = run_eval.main(
        ["--mode", "compare", "--dry-run", "--only", "clean_slugify", "--output", str(out)]
    )
    assert code == 0
    stdout = capsys.readouterr().out
    assert "| Metric | `full` | `no-static` | `raw-llm` |" in stdout
    assert "Valid-line grounding rate" in stdout
    report = json.loads(out.read_text(encoding="utf-8"))
    assert set(report["modes"]) == {"full", "no-static", "raw-llm"}
    assert report["modes"]["full"]["fixtures_evaluated"] == 1


def test_cli_rejects_unknown_fixture(tmp_path: Path) -> None:
    code = run_eval.main(["--dry-run", "--only", "nope", "--output", str(tmp_path / "r.json")])
    assert code == 2


def test_cli_prints_per_fixture_progress_to_stderr(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "report.json"
    ids = ["bug_none_deref", "clean_slugify"]
    assert run_eval.main(["--mode", "full", "--dry-run", "--only", *ids, "--output", str(out)]) == 0
    captured = capsys.readouterr()
    lines = captured.err.strip().splitlines()
    assert len(lines) == 2
    assert re.fullmatch(r"\[1/2\] bug_none_deref \(\d+\.\ds, [\d,]+ tok\)", lines[0])
    assert lines[1].startswith("[2/2] clean_slugify (")
    assert "[1/2]" not in captured.out  # stdout stays a clean Markdown report


# ---------------------------------------------------- paired ablation + cache


class CountingFactory:
    """Per-fixture mock clients that record how often each fixture hits the LLM."""

    def __init__(self, fail_on: str | None = None) -> None:
        self.mocks = run_eval.load_mock_responses()
        self.fail_on = fail_on
        self.clients: dict[str, list[Any]] = {}

    def __call__(self, spec: Any) -> Any:
        if spec.id == self.fail_on:
            raise KeyboardInterrupt  # simulate Ctrl-C mid-run
        client = run_eval.MockLLMClient(self.mocks.get(spec.id, {}))
        self.clients.setdefault(spec.id, []).append(client)
        return client

    def calls(self, fixture_id: str) -> int:
        return sum(len(c.calls) for c in self.clients.get(fixture_id, []))


def _live_eval(factory: Any, cache: Path | None, **kw: Any) -> Any:
    """A "live" (non-dry-run) eval whose client is the mock, so the cache is exercised."""
    import asyncio

    kw.setdefault("settings", run_eval.dry_run_settings())
    return asyncio.run(
        run_eval.run_eval(
            list(run_eval.MODES), dry_run=False, cache_path=cache, llm_client_factory=factory, **kw
        )
    )


def _without_latency(report: Any) -> dict[str, Any]:
    strip = {"fixtures": {"__all__": {"latency_s"}}, "mean_latency_s": True}
    return {name: m.model_dump(exclude=strip) for name, m in report.modes.items()}


def test_compare_runs_llm_once_per_fixture_and_pairs_modes() -> None:
    import asyncio

    factory = CountingFactory()
    report = asyncio.run(
        run_eval.run_eval(list(run_eval.MODES), dry_run=True, llm_client_factory=factory)
    )
    assert report.llm_runs == len(FIXTURES) and report.llm_cache_hits == 0
    for fid in FIXTURE_IDS:
        assert len(factory.clients[fid]) == 1
        assert factory.calls(fid) == len(PASSES)  # 3 calls per fixture, not 9
    # Every mode saw the exact same raw LLM output (and so the same token cost).
    modes = list(report.modes.values())
    for i in range(len(FIXTURES)):
        per_mode = [m.fixtures[i] for m in modes]
        assert len({(s.input_tokens, s.output_tokens) for s in per_mode}) == 1
    assert len({m.total_tokens for m in modes}) == 1


def test_paired_run_matches_unpaired_scores(dry_report: Any) -> None:
    """Reusing one LLM run must not change any mode's scores vs. separate runs."""
    import asyncio

    for mode in run_eval.MODES:
        alone = asyncio.run(run_eval.run_eval([mode], dry_run=True))
        assert _without_latency(alone)[mode] == _without_latency(dry_report)[mode]


def test_cache_resumes_without_calling_llm(tmp_path: Path) -> None:
    cache = tmp_path / "cache.json"
    ids = ["bug_none_deref", "sec_shell_injection", "clean_slugify"]
    first_factory = CountingFactory()
    first = _live_eval(first_factory, cache, only=ids)
    assert first.llm_runs == 3 and first.llm_cache_hits == 0
    assert set(json.loads(cache.read_text(encoding="utf-8"))["entries"]) == set(ids)

    second_factory = CountingFactory()
    second = _live_eval(second_factory, cache, only=ids)
    assert second.llm_runs == 0 and second.llm_cache_hits == 3
    assert second_factory.clients == {}
    assert _without_latency(second) == _without_latency(first)


def test_interrupted_run_keeps_finished_fixtures(tmp_path: Path) -> None:
    cache = tmp_path / "cache.json"
    ids = ["bug_none_deref", "sec_shell_injection", "clean_slugify"]
    with pytest.raises(KeyboardInterrupt):
        _live_eval(CountingFactory(fail_on="sec_shell_injection"), cache, only=ids)
    saved = json.loads(cache.read_text(encoding="utf-8"))["entries"]
    assert set(saved) == {"bug_none_deref"}  # written as soon as it finished

    factory = CountingFactory()
    resumed = _live_eval(factory, cache, only=ids)
    assert resumed.llm_runs == 2 and resumed.llm_cache_hits == 1
    assert "bug_none_deref" not in factory.clients


def test_cache_is_invalidated_by_model_change(tmp_path: Path) -> None:
    cache = tmp_path / "cache.json"
    _live_eval(CountingFactory(), cache, only=["clean_slugify"])
    other = run_eval.Settings(_env_file=None, llm_model="another-model")
    factory = CountingFactory()
    report = _live_eval(factory, cache, only=["clean_slugify"], settings=other)
    assert report.llm_runs == 1 and factory.calls("clean_slugify") == len(PASSES)


def test_failed_passes_are_not_cached(tmp_path: Path) -> None:
    from types import SimpleNamespace

    async def boom(**kwargs: Any) -> Any:
        raise RuntimeError("provider down")

    def broken(spec: Any) -> Any:
        return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=boom)))

    cache = tmp_path / "cache.json"
    report = _live_eval(broken, cache, only=["clean_slugify"])
    assert report.modes["full"].llm_error_count == len(PASSES)
    assert not cache.exists()


def test_unreadable_cache_is_ignored(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    cache = tmp_path / "cache.json"
    cache.write_text("{not json", encoding="utf-8")
    report = _live_eval(CountingFactory(), cache, only=["clean_slugify"])
    assert report.llm_runs == 1
    assert "ignoring unreadable LLM cache" in capsys.readouterr().err
    assert "clean_slugify" in json.loads(cache.read_text(encoding="utf-8"))["entries"]


def test_dry_run_ignores_cache(tmp_path: Path) -> None:
    import asyncio

    cache = tmp_path / "cache.json"
    asyncio.run(run_eval.run_eval(["full"], dry_run=True, only=["clean_slugify"], cache_path=cache))
    assert not cache.exists()


def test_cli_cache_flags() -> None:
    parser = run_eval.build_parser()
    assert parser.parse_args([]).cache == run_eval.DEFAULT_CACHE_PATH
    assert parser.parse_args(["--no-cache"]).no_cache is True
    assert parser.parse_args(["--cache", "x.json"]).cache == Path("x.json")
    with pytest.raises(SystemExit):
        parser.parse_args(["--cache", "x.json", "--no-cache"])
