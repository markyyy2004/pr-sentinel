"""Grounding + ranking rules shared by every review path (see CLAUDE.md).

1. Drop findings that point outside the PR diff's valid new-file lines.
2. Deduplicate LLM findings against static findings on the same file within
   ``±window`` lines, merging them into ``source=hybrid``. LLM-vs-LLM duplicates must
   also overlap or have similar titles, so distinct adjacent bugs are both kept.
3. Drop findings below ``min_confidence``, then keep the top ``max_findings``
   ordered by severity, then confidence.

``finalize_findings_with_stats`` applies the same rules and also reports exactly
how many findings each stage removed; ``compute_verdict`` turns the final list
into a review verdict.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

from pydantic import BaseModel, ConfigDict

from app.models.schemas import Category, Finding, Severity, Source, Verdict
from app.services.diff_parser import ParsedDiff

SEVERITY_RANK: dict[Severity, int] = {
    Severity.CRITICAL: 0,
    Severity.HIGH: 1,
    Severity.MEDIUM: 2,
    Severity.LOW: 3,
}


def _sort_key(f: Finding) -> tuple[int, float, str, int]:
    return (SEVERITY_RANK[f.severity], -f.confidence, f.file_path, f.line_start)


def ground_findings(findings: Iterable[Finding], parsed: ParsedDiff) -> list[Finding]:
    """Keep findings whose start line is a valid new-side line of a file in the diff.

    ``line_end`` is shrunk to the contiguous run of valid lines starting at
    ``line_start`` so a range never spans lines that aren't in the diff.
    """
    grounded: list[Finding] = []
    for f in findings:
        pf = parsed.get_file(f.file_path)
        if pf is None or f.line_start not in pf.valid_new_lines:
            continue
        end = f.line_start
        while end < f.line_end and (end + 1) in pf.valid_new_lines:
            end += 1
        grounded.append(f if end == f.line_end else f.model_copy(update={"line_end": end}))
    return grounded


def _near(a: Finding, b: Finding, window: int) -> bool:
    return (
        a.file_path == b.file_path
        and a.line_start <= b.line_end + window
        and b.line_start <= a.line_end + window
    )


TITLE_SIMILARITY_THRESHOLD = 0.35
_TITLE_STOPWORDS = frozenset(
    "a an and are as at be by can could for from has in is it its may might of on or "
    "should the this to when where which while will with".split()
)
_WORD = re.compile(r"[a-z0-9]+")


def _title_tokens(title: str) -> frozenset[str]:
    """Normalised content words of a title (lower-case, no stopwords or bare numbers)."""
    return frozenset(
        t for t in _WORD.findall(title.lower()) if t not in _TITLE_STOPWORDS and not t.isdigit()
    )


def title_similarity(a: str, b: str) -> float:
    """Token Jaccard similarity of two finding titles (0.0 when either has no words)."""
    ta, tb = _title_tokens(a), _title_tokens(b)
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def _overlapping(a: Finding, b: Finding) -> bool:
    return a.file_path == b.file_path and a.line_start <= b.line_end and b.line_start <= a.line_end


def _is_llm_duplicate(a: Finding, b: Finding, window: int) -> bool:
    """Same category, within ``window`` lines, and either overlapping or similarly titled.

    Proximity alone is not enough: two distinct bugs on adjacent lines must both survive.
    """
    return (
        a.category == b.category
        and _near(a, b, window)
        and (_overlapping(a, b) or title_similarity(a.title, b.title) >= TITLE_SIMILARITY_THRESHOLD)
    )


def dedupe_llm_findings(findings: Iterable[Finding], window: int) -> list[Finding]:
    """Collapse duplicate LLM findings (see ``_is_llm_duplicate``).

    The most *confident* one wins, so an unsure duplicate can't shadow a sure one
    and then be discarded by the confidence floor.
    """
    kept: list[Finding] = []
    for f in sorted(findings, key=lambda f: (-f.confidence, SEVERITY_RANK[f.severity])):
        if any(_is_llm_duplicate(k, f, window) for k in kept):
            continue
        kept.append(f)
    return kept


def _merge_pair(static: Finding, llm: Finding) -> Finding:
    """Static keeps its (deterministic) location; the LLM contributes the prose."""
    severity = min(static.severity, llm.severity, key=SEVERITY_RANK.__getitem__)
    return static.model_copy(
        update={
            "severity": severity,
            "confidence": max(static.confidence, llm.confidence),
            "title": llm.title,
            "explanation": f"{llm.explanation}\n\nCorroborated by static analysis: {static.title}",
            "suggested_fix": llm.suggested_fix or static.suggested_fix,
            "source": Source.HYBRID,
        }
    )


def merge_static_and_llm(
    static: Iterable[Finding], llm: Iterable[Finding], window: int
) -> list[Finding]:
    """Merge each static finding with its best nearby LLM finding into ``hybrid``."""
    remaining = sorted(llm, key=_sort_key)
    merged: list[Finding] = []
    for s in static:
        nearby = [f for f in remaining if _near(s, f, window)]
        match = next((f for f in nearby if f.category == s.category), None) or next(
            iter(nearby), None
        )
        if match is None:
            merged.append(s)
            continue
        remaining.remove(match)
        merged.append(_merge_pair(s, match))
    return merged + remaining


def rank_and_cap(
    findings: Iterable[Finding], min_confidence: float, max_findings: int
) -> list[Finding]:
    confident = [f for f in findings if f.confidence >= min_confidence]
    return sorted(confident, key=_sort_key)[:max_findings]


def finalize_findings(
    static: Iterable[Finding],
    llm: Iterable[Finding],
    parsed: ParsedDiff,
    *,
    min_confidence: float,
    max_findings: int,
    window: int,
) -> list[Finding]:
    return finalize_findings_with_stats(
        static,
        llm,
        parsed,
        min_confidence=min_confidence,
        max_findings=max_findings,
        window=window,
    ).findings


# ------------------------------------------------------------ stats + verdict


class GroundingStats(BaseModel):
    """Per-stage drop counters. Invariant::

    raw_static + raw_llm - ungrounded - deduped - low_confidence - capped == final
    """

    model_config = ConfigDict(extra="forbid")

    raw_static_count: int = 0
    raw_llm_count: int = 0
    dropped_ungrounded_count: int = 0
    deduped_count: int = 0
    dropped_low_confidence_count: int = 0
    capped_count: int = 0
    final_count: int = 0
    grounding_enabled: bool = True


class GroundingResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    findings: list[Finding]
    stats: GroundingStats


def finalize_findings_with_stats(
    static: Iterable[Finding],
    llm: Iterable[Finding],
    parsed: ParsedDiff,
    *,
    min_confidence: float,
    max_findings: int,
    window: int,
    enable_grounding: bool = True,
) -> GroundingResult:
    """``finalize_findings`` plus exact per-stage drop counters.

    ``deduped_count`` covers both LLM-vs-LLM duplicates and LLM findings folded
    into a static finding as ``hybrid``. With ``enable_grounding=False`` (ablation
    baseline) every rule is skipped and all raw findings are returned, ranked.
    """
    static, llm = list(static), list(llm)
    stats = GroundingStats(
        raw_static_count=len(static),
        raw_llm_count=len(llm),
        grounding_enabled=enable_grounding,
    )
    if not enable_grounding:
        everything = sorted([*static, *llm], key=_sort_key)
        stats.final_count = len(everything)
        return GroundingResult(findings=everything, stats=stats)

    grounded_static = ground_findings(static, parsed)
    grounded_llm_raw = ground_findings(llm, parsed)
    stats.dropped_ungrounded_count = (
        len(static) - len(grounded_static) + len(llm) - len(grounded_llm_raw)
    )

    grounded_llm = dedupe_llm_findings(grounded_llm_raw, window)
    merged = merge_static_and_llm(grounded_static, grounded_llm, window)
    stats.deduped_count = len(grounded_static) + len(grounded_llm_raw) - len(merged)

    confident = [f for f in merged if f.confidence >= min_confidence]
    stats.dropped_low_confidence_count = len(merged) - len(confident)

    final = sorted(confident, key=_sort_key)[:max_findings]
    stats.capped_count = len(confident) - len(final)
    stats.final_count = len(final)
    return GroundingResult(findings=final, stats=stats)


_BLOCKING_SEVERITIES = frozenset({Severity.CRITICAL, Severity.HIGH})
_BLOCKING_CATEGORIES = frozenset({Category.BUG, Category.SECURITY})


def compute_verdict(findings: Iterable[Finding]) -> Verdict:
    """REQUEST_CHANGES on any critical/high bug or security finding, APPROVE when
    there are no findings, otherwise COMMENT."""
    findings = list(findings)
    if not findings:
        return Verdict.APPROVE
    if any(
        f.severity in _BLOCKING_SEVERITIES and f.category in _BLOCKING_CATEGORIES for f in findings
    ):
        return Verdict.REQUEST_CHANGES
    return Verdict.COMMENT
