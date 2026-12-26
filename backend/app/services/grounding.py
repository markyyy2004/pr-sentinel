"""Grounding + ranking rules shared by every review path (see CLAUDE.md).

1. Drop findings that point outside the PR diff's valid new-file lines.
2. Deduplicate LLM findings against static findings on the same file within
   ``±window`` lines, merging them into ``source=hybrid``.
3. Drop findings below ``min_confidence``, then keep the top ``max_findings``
   ordered by severity, then confidence.
"""

from __future__ import annotations

from collections.abc import Iterable

from app.models.schemas import Finding, Severity, Source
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


def dedupe_llm_findings(findings: Iterable[Finding], window: int) -> list[Finding]:
    """Collapse LLM findings of the same category on nearby lines.

    The most *confident* one wins, so an unsure duplicate can't shadow a sure one
    and then be discarded by the confidence floor.
    """
    kept: list[Finding] = []
    for f in sorted(findings, key=lambda f: (-f.confidence, SEVERITY_RANK[f.severity])):
        if any(k.category == f.category and _near(k, f, window) for k in kept):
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
    grounded_static = ground_findings(static, parsed)
    grounded_llm = dedupe_llm_findings(ground_findings(llm, parsed), window)
    merged = merge_static_and_llm(grounded_static, grounded_llm, window)
    return rank_and_cap(merged, min_confidence, max_findings)
