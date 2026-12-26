from typing import Any

from app.models.schemas import Category, Finding, Severity, Source
from app.services.diff_parser import parse_diff
from app.services.grounding import (
    dedupe_llm_findings,
    finalize_findings,
    ground_findings,
    merge_static_and_llm,
    rank_and_cap,
    title_similarity,
)

DIFF = """\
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


def f(line: int, end: int | None = None, **kw: Any) -> Finding:
    data: dict[str, Any] = {
        "file_path": "a.py",
        "line_start": line,
        "line_end": end or line,
        "category": Category.BUG,
        "severity": Severity.MEDIUM,
        "confidence": 0.8,
        "title": f"finding at {line}",
        "explanation": "e",
        "suggested_fix": "s",
        "source": Source.LLM,
    }
    return Finding(**(data | kw))


def test_ground_drops_out_of_diff_and_clamps_ranges() -> None:
    parsed = parse_diff(DIFF)
    assert parsed.files[0].valid_new_lines == {10, 11, 12, 13, 31, 32}
    out = ground_findings([f(11, 40), f(20), f(31, 32), f(5), f(11, file_path="other.py")], parsed)
    assert [(x.line_start, x.line_end) for x in out] == [(11, 13), (31, 32)]


def test_llm_dedupe_same_category_within_window() -> None:
    out = dedupe_llm_findings(
        [
            f(10, confidence=0.7),
            f(12, confidence=0.9),
            f(12, category=Category.SECURITY),
            f(20),
        ],
        window=2,
    )
    assert sorted((x.line_start, x.category.value) for x in out) == [
        (12, "bug"),
        (12, "security"),
        (20, "bug"),
    ]


def test_low_confidence_duplicate_does_not_shadow_confident_one() -> None:
    out = dedupe_llm_findings(
        [f(10, severity=Severity.HIGH, confidence=0.3), f(11, confidence=0.9)], window=2
    )
    assert [x.line_start for x in out] == [11]


def test_distinct_adjacent_bugs_are_both_kept() -> None:
    off_by_one = f(34, title="Off-by-one: page=1 skips the first page", confidence=0.93)
    floor_div = f(36, title="total_pages drops the last partial page", confidence=0.85)
    out = dedupe_llm_findings([off_by_one, floor_div], window=2)
    assert sorted(x.line_start for x in out) == [34, 36]


def test_similarly_worded_nearby_duplicate_is_merged() -> None:
    sure = f(10, title="Possible None dereference of user", confidence=0.9)
    echo = f(12, title="None dereference: user may be missing", confidence=0.7)
    assert title_similarity(sure.title, echo.title) >= 0.35
    assert dedupe_llm_findings([echo, sure], window=2) == [sure]


def test_overlapping_ranges_merge_even_with_different_wording() -> None:
    a = f(10, 12, title="SQL built with an f-string", confidence=0.9)
    b = f(12, title="Untrusted email reaches the query", confidence=0.8)
    assert title_similarity(a.title, b.title) < 0.35
    assert dedupe_llm_findings([a, b], window=2) == [a]


def test_title_similarity_ignores_case_stopwords_and_numbers() -> None:
    assert title_similarity("Finding at 10", "finding AT 12") == 1.0
    assert title_similarity("Off-by-one in paginate", "Missing auth check") == 0.0
    assert title_similarity("", "anything") == 0.0


def test_static_and_llm_merge_into_hybrid() -> None:
    static = f(
        12,
        source=Source.STATIC,
        category=Category.SECURITY,
        confidence=0.95,
        title="[bandit B602] shell",
        suggested_fix="static fix",
    )
    llm_same = f(13, category=Category.SECURITY, severity=Severity.CRITICAL, title="Injection")
    llm_other_category = f(11, severity=Severity.CRITICAL)
    far = f(30)
    out = merge_static_and_llm([static], [llm_other_category, llm_same, far], window=2)

    hybrid = out[0]
    assert hybrid.source is Source.HYBRID
    assert (hybrid.line_start, hybrid.line_end) == (12, 12)  # static location kept
    assert hybrid.title == "Injection"  # same category preferred over higher severity
    assert hybrid.severity is Severity.CRITICAL
    assert hybrid.confidence == 0.95
    assert "[bandit B602] shell" in hybrid.explanation
    assert {x.line_start for x in out[1:]} == {11, 30}


def test_static_without_match_stays_static() -> None:
    static = f(12, source=Source.STATIC)
    assert merge_static_and_llm([static], [f(20)], window=2)[0] == static


def test_rank_filters_confidence_then_caps_by_severity_then_confidence() -> None:
    items = [
        f(1, severity=Severity.LOW, confidence=0.99),
        f(2, severity=Severity.CRITICAL, confidence=0.7),
        f(3, severity=Severity.HIGH, confidence=0.9),
        f(4, severity=Severity.HIGH, confidence=0.95),
        f(5, severity=Severity.CRITICAL, confidence=0.6),  # below floor
        f(6, severity=Severity.MEDIUM, confidence=0.65),  # exactly the floor: kept
    ]
    out = rank_and_cap(items, min_confidence=0.65, max_findings=4)
    assert [x.line_start for x in out] == [2, 4, 3, 6]


def test_finalize_end_to_end() -> None:
    parsed = parse_diff(DIFF)
    static = [f(12, source=Source.STATIC, confidence=1.0)]
    llm = [f(11, confidence=0.9), f(99), f(31, confidence=0.5)]
    out = finalize_findings(static, llm, parsed, min_confidence=0.65, max_findings=8, window=2)
    assert [(x.line_start, x.source) for x in out] == [(12, Source.HYBRID)]
