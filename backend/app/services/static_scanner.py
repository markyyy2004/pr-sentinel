"""Deterministic static checks over a parsed PR diff.

Two scanners, both grounded to the diff:

* A regex secret scanner over **added** lines of every parsed file.
* ``ruff`` (pyflakes / bugbear / bandit-port rules) and ``bandit`` run on the changed
  Python files, materialised in a temporary directory. Only issues that land on a
  ``ParsedFile.valid_new_lines`` line are kept. Test files keep ruff ``F``/``B`` but
  skip bandit and ruff ``S`` (``assert``, ``random`` and fixtures are normal there);
  the secret scanner still covers them.

When the full post-change file is not available, the file is reconstructed from the
diff's new-side lines (gaps become blank lines) so reported line numbers still match.
Every failure mode (missing tool, timeout, bad output, unparsable code) degrades to
"no findings from that tool" instead of raising.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import subprocess
import sys
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from app.models.schemas import Category, Finding, Severity, Source
from app.services.context_builder import is_test_file
from app.services.diff_parser import FileStatus, ParsedDiff, ParsedFile

logger = logging.getLogger(__name__)

TOOL_TIMEOUT_SECONDS = 60
RUFF_RULES: tuple[str, ...] = ("F", "B", "S")
RUFF_IGNORE: tuple[str, ...] = ("S101",)  # assert usage: noise, mostly in tests
BANDIT_SKIP: tuple[str, ...] = ("B101",)

# Pyflakes rules that misfire when only fragments of a file are visible: the
# definition, import or usage may live in the part of the file the diff doesn't show.
PARTIAL_UNSAFE_RUFF_CODES: frozenset[str] = frozenset(
    {"F401", "F403", "F405", "F811", "F821", "F822", "F823", "F841"}
)

_RUFF_MAINTAINABILITY = frozenset({"F401", "F403", "F405", "F811", "F841"})
_RUFF_HIGH = frozenset(
    {
        "F821",  # undefined name -> NameError at runtime
        "S102",  # exec
        "S105",
        "S106",
        "S107",  # hardcoded passwords
        "S301",  # pickle
        "S307",  # eval
        "S501",  # TLS verify disabled
        "S506",  # unsafe yaml.load
        "S602",
        "S604",
        "S605",  # shell injection
        "S608",  # SQL string building
    }
)
_BANDIT_SEVERITY = {"HIGH": Severity.HIGH, "MEDIUM": Severity.MEDIUM, "LOW": Severity.LOW}


# ------------------------------------------------------------------ secrets


@dataclass(frozen=True)
class SecretPattern:
    name: str
    title: str
    regex: re.Pattern[str]
    severity: Severity
    confidence: float
    group: int = 0  # regex group holding the secret value itself


SECRET_PATTERNS: tuple[SecretPattern, ...] = (
    SecretPattern(
        "aws_access_key_id",
        "Hardcoded AWS access key ID",
        re.compile(r"\b((?:AKIA|ASIA)[0-9A-Z]{16})\b"),
        Severity.CRITICAL,
        1.0,
        1,
    ),
    SecretPattern(
        "github_token",
        "Hardcoded GitHub token",
        re.compile(r"\b(gh[pousr]_[A-Za-z0-9]{36,255})\b"),
        Severity.CRITICAL,
        1.0,
        1,
    ),
    SecretPattern(
        "github_pat",
        "Hardcoded GitHub fine-grained personal access token",
        re.compile(r"\b(github_pat_[A-Za-z0-9_]{22,255})\b"),
        Severity.CRITICAL,
        1.0,
        1,
    ),
    SecretPattern(
        "private_key",
        "Private key committed to the repository",
        re.compile(r"(-----BEGIN (?:[A-Z0-9]+ )*PRIVATE KEY(?: BLOCK)?-----)"),
        Severity.CRITICAL,
        1.0,
        1,
    ),
    SecretPattern(
        "aws_secret_access_key",
        "Hardcoded AWS secret access key",
        re.compile(r"(?i)aws.{0,20}?(?:secret|private).{0,20}?[\"']([A-Za-z0-9/+]{40})[\"']"),
        Severity.CRITICAL,
        0.95,
        1,
    ),
    SecretPattern(
        "generic_secret",
        "Hardcoded API key or secret",
        re.compile(
            r"""(?ix)
            \b[\w.-]*
            (?:api[_-]?key|apikey|secret[_-]?key|client[_-]?secret|secret|
               access[_-]?token|auth[_-]?token|private[_-]?token|password|passwd|pwd)
            \b["']?\s*(?::|=|:=|=>)\s*
            ["']([^"'\s]{8,})["']
            """
        ),
        Severity.HIGH,
        0.95,
        1,
    ),
)

_PLACEHOLDER_MARKERS: tuple[str, ...] = (
    "${",
    "{{",
    "<",
    "xxxx",
    "****",
    "example",
    "placeholder",
    "changeme",
    "change_me",
    "your_",
    "your-",
    "dummy",
    "redacted",
)


def _is_placeholder(value: str) -> bool:
    lowered = value.lower()
    if len(set(lowered)) <= 2:  # "xxxxxxxx", "00000000"
        return True
    return any(marker in lowered for marker in _PLACEHOLDER_MARKERS)


def _redact(secret: str) -> str:
    return f"{secret[:4]}…" if len(secret) > 8 else "…"


def scan_secrets(parsed: ParsedDiff) -> list[Finding]:
    """Flag hardcoded credentials on added lines only. One finding per line (first match)."""
    findings: list[Finding] = []
    for pf in parsed.files:
        if pf.status is FileStatus.DELETED:
            continue
        for hunk in pf.hunks:
            for line_no in hunk.added_lines:
                content = hunk.target_lines.get(line_no, "")
                finding = _match_secret(pf.file_path, line_no, content)
                if finding is not None:
                    findings.append(finding)
    return findings


def _match_secret(path: str, line_no: int, content: str) -> Finding | None:
    for pattern in SECRET_PATTERNS:
        match = pattern.regex.search(content)
        if match is None:
            continue
        value = match.group(pattern.group)
        if pattern.name == "generic_secret" and _is_placeholder(value):
            continue
        return Finding(
            file_path=path,
            line_start=line_no,
            line_end=line_no,
            category=Category.SECURITY,
            severity=pattern.severity,
            confidence=pattern.confidence,
            title=pattern.title,
            explanation=(
                f"Line {line_no} appears to contain a {pattern.name.replace('_', ' ')} "
                f"(`{_redact(value)}`). Secrets committed to source control are exposed to "
                "everyone with repository access and persist in git history."
            ),
            suggested_fix=(
                "Remove the value from the code, rotate/revoke the credential immediately, "
                "and load it at runtime from an environment variable or secret manager "
                "(e.g. `os.environ['API_KEY']`)."
            ),
            source=Source.STATIC,
        )
    return None


# ------------------------------------------------------------ materialisation


@dataclass(frozen=True)
class _Materialized:
    parsed_file: ParsedFile
    reconstructed: bool


def _safe_relpath(path: str) -> PurePosixPath | None:
    """Reject paths that could escape the scan directory or are invalid on disk."""
    p = PurePosixPath(path.replace("\\", "/"))
    if p.is_absolute() or not p.parts:
        return None
    if any(part in ("", ".", "..") or ":" in part for part in p.parts):
        return None
    return p


def reconstruct_source(parsed_file: ParsedFile) -> str:
    """Rebuild a new-side file from diff lines, blank-filling gaps to keep numbering."""
    lines: dict[int, str] = {}
    for hunk in parsed_file.hunks:
        lines.update(hunk.target_lines)
    if not lines:
        return ""
    return "\n".join(lines.get(n, "") for n in range(1, max(lines) + 1)) + "\n"


def _materialize(
    parsed: ParsedDiff, source_files: Mapping[str, str], root: Path
) -> dict[str, _Materialized]:
    """Write changed Python files under ``root``; return posix relpath -> metadata."""
    written: dict[str, _Materialized] = {}
    for pf in parsed.files:
        if pf.status is FileStatus.DELETED or not pf.valid_new_lines:
            continue
        if not pf.file_path.endswith(".py"):
            continue
        rel = _safe_relpath(pf.file_path)
        if rel is None:
            logger.warning("static_scanner: skipping unsafe path %r", pf.file_path)
            continue
        source = source_files.get(pf.file_path)
        reconstructed = source is None
        text = reconstruct_source(pf) if source is None else source
        target = root.joinpath(*rel.parts)
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(text, encoding="utf-8")
        except (OSError, ValueError) as exc:
            logger.warning("static_scanner: cannot write %r: %s", pf.file_path, exc)
            continue
        written[rel.as_posix()] = _Materialized(pf, reconstructed)
    return written


# ------------------------------------------------------------------ tooling


def _run_tool(cmd: list[str], cwd: Path) -> str | None:
    try:
        proc = subprocess.run(  # noqa: S603 - fixed argv, no shell
            cmd,
            cwd=cwd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=TOOL_TIMEOUT_SECONDS,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        logger.warning("static_scanner: %s failed to run: %s", cmd[2:3], exc)
        return None
    return proc.stdout


def _load_json(raw: str | None) -> Any:
    if not raw:
        return None
    start = min((i for i in (raw.find("["), raw.find("{")) if i >= 0), default=-1)
    if start < 0:
        return None
    try:
        return json.loads(raw[start:])
    except json.JSONDecodeError:
        logger.warning("static_scanner: tool emitted invalid JSON")
        return None


def _relative(filename: str, root: Path) -> str | None:
    path = Path(filename)
    if not path.is_absolute():
        path = root / path
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except (OSError, ValueError):
        return None


def _clamp_range(start: int, end: int, valid: set[int]) -> tuple[int, int] | None:
    """Keep ``start`` only if valid; shrink ``end`` to the contiguous valid run."""
    if start not in valid:
        return None
    stop = start
    while stop < end and (stop + 1) in valid:
        stop += 1
    return start, stop


def run_ruff(root: Path) -> list[dict[str, Any]]:
    cmd = [
        sys.executable,
        "-m",
        "ruff",
        "check",
        "--isolated",
        "--no-cache",
        "--exit-zero",
        "--output-format",
        "json",
        "--select",
        ",".join(RUFF_RULES),
        "--ignore",
        ",".join(RUFF_IGNORE),
        ".",
    ]
    data = _load_json(_run_tool(cmd, root))
    return [d for d in data if isinstance(d, dict)] if isinstance(data, list) else []


def run_bandit(root: Path) -> list[dict[str, Any]]:
    cmd = [sys.executable, "-m", "bandit", "-r", ".", "-f", "json", "-q"]
    if BANDIT_SKIP:
        cmd += ["--skip", ",".join(BANDIT_SKIP)]
    data = _load_json(_run_tool(cmd, root))
    if not isinstance(data, dict) or not isinstance(data.get("results"), list):
        return []
    return [r for r in data["results"] if isinstance(r, dict)]


def _is_test(meta: _Materialized) -> bool:
    """Test files skip bandit and ruff ``S`` rules; secrets and ``F``/``B`` still apply."""
    return is_test_file(meta.parsed_file.file_path)


def _ruff_classify(code: str) -> tuple[Category, Severity, float]:
    if code.startswith("S"):
        return Category.SECURITY, Severity.HIGH if code in _RUFF_HIGH else Severity.MEDIUM, 0.95
    if code in _RUFF_MAINTAINABILITY:
        return Category.MAINTAINABILITY, Severity.LOW, 1.0
    if code.startswith("F"):
        return Category.BUG, Severity.HIGH if code in _RUFF_HIGH else Severity.MEDIUM, 1.0
    return Category.BUG, Severity.MEDIUM, 0.95


def ruff_findings(
    diagnostics: list[dict[str, Any]], root: Path, files: Mapping[str, _Materialized]
) -> list[Finding]:
    findings: list[Finding] = []
    for diag in diagnostics:
        code = diag.get("code")
        if not isinstance(code, str) or not code.startswith(RUFF_RULES):
            continue  # syntax errors (code=None) and anything we didn't select
        rel = _relative(str(diag.get("filename", "")), root)
        meta = files.get(rel) if rel else None
        if meta is None:
            continue
        if meta.reconstructed and code in PARTIAL_UNSAFE_RUFF_CODES:
            continue
        if code.startswith("S") and _is_test(meta):
            continue  # security lint is noise in tests (assert, random, fixtures)
        try:
            start = int(diag["location"]["row"])
            end = int((diag.get("end_location") or {}).get("row", start))
        except (KeyError, TypeError, ValueError):
            continue
        span = _clamp_range(start, max(start, end), meta.parsed_file.valid_new_lines)
        if span is None:
            continue
        category, severity, confidence = _ruff_classify(code)
        message = str(diag.get("message") or diag.get("name") or code)
        fix = diag.get("fix") or {}
        fix_msg = fix.get("message") if isinstance(fix, dict) else None
        url = diag.get("url")
        findings.append(
            Finding(
                file_path=meta.parsed_file.file_path,
                line_start=span[0],
                line_end=span[1],
                category=category,
                severity=severity,
                confidence=confidence,
                title=f"[ruff {code}] {message}"[:200],
                explanation=f"ruff rule {code} ({diag.get('name', 'unknown')}): {message}",
                suggested_fix=fix_msg or (f"See {url}" if url else f"Address ruff {code}."),
                source=Source.STATIC,
            )
        )
    return findings


def bandit_findings(
    results: list[dict[str, Any]], root: Path, files: Mapping[str, _Materialized]
) -> list[Finding]:
    findings: list[Finding] = []
    for res in results:
        rel = _relative(str(res.get("filename", "")), root)
        meta = files.get(rel) if rel else None
        if meta is None or _is_test(meta):
            continue
        try:
            start = int(res["line_number"])
            line_range = [int(n) for n in res.get("line_range") or [start]]
        except (KeyError, TypeError, ValueError):
            continue
        span = _clamp_range(start, max([start, *line_range]), meta.parsed_file.valid_new_lines)
        if span is None:
            continue
        test_id = str(res.get("test_id", "B???"))
        text = str(res.get("issue_text") or "Potential security issue")
        severity = _BANDIT_SEVERITY.get(str(res.get("issue_severity", "")).upper(), Severity.LOW)
        confidence = 1.0 if str(res.get("issue_confidence", "")).upper() == "HIGH" else 0.95
        more_info = res.get("more_info")
        findings.append(
            Finding(
                file_path=meta.parsed_file.file_path,
                line_start=span[0],
                line_end=span[1],
                category=Category.SECURITY,
                severity=severity,
                confidence=confidence,
                title=f"[bandit {test_id}] {text}"[:200],
                explanation=f"bandit {test_id} ({res.get('test_name', 'unknown')}): {text}",
                suggested_fix=f"See {more_info}" if more_info else f"Address bandit {test_id}.",
                source=Source.STATIC,
            )
        )
    return findings


def scan_python_tools(
    parsed: ParsedDiff, source_files: Mapping[str, str] | None = None
) -> list[Finding]:
    """Run ruff + bandit on changed Python files; keep only diff-grounded issues."""
    with tempfile.TemporaryDirectory(prefix="pr-sentinel-scan-") as tmp:
        root = Path(tmp)
        files = _materialize(parsed, source_files or {}, root)
        if not files:
            return []
        bandit = bandit_findings(run_bandit(root), root, files)
        ruff = ruff_findings(run_ruff(root), root, files)
    return bandit + ruff


# --------------------------------------------------------------- entry point


def _dedupe(findings: list[Finding]) -> list[Finding]:
    """Collapse overlapping tools (ruff S* vs bandit vs secret regex): first one wins."""
    seen: set[tuple[str, int, Category]] = set()
    out: list[Finding] = []
    for f in findings:
        key = (f.file_path, f.line_start, f.category)
        if key in seen:
            continue
        seen.add(key)
        out.append(f)
    return out


def scan_static(parsed: ParsedDiff, source_files: Mapping[str, str] | None = None) -> list[Finding]:
    """Run every deterministic check. Order of precedence: secrets, bandit, ruff."""
    findings = scan_secrets(parsed)
    try:
        findings += scan_python_tools(parsed, source_files)
    except Exception:  # never let a tooling problem fail the review
        logger.exception("static_scanner: python tooling failed")
    return _dedupe(findings)


async def scan_static_async(
    parsed: ParsedDiff, source_files: Mapping[str, str] | None = None
) -> list[Finding]:
    """Non-blocking wrapper for use inside the async review pipeline."""
    return await asyncio.to_thread(scan_static, parsed, source_files)
