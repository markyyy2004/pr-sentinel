"""Build review context for each changed hunk, plus a PR-level test coverage map.

* Python files with source available: tree-sitter extracts the enclosing
  function/class signatures and docstrings of every changed line.
* Anything else (non-Python, missing source, or module-level changes): a clean
  ``L{n}: code`` line window around the changed lines.
"""

from __future__ import annotations

import ast
import inspect
from collections.abc import Iterable, Mapping
from enum import StrEnum
from pathlib import PurePosixPath

import tree_sitter_python
from pydantic import BaseModel, ConfigDict, Field
from tree_sitter import Language, Node, Parser

from app.services.diff_parser import FileStatus, ParsedDiff, ParsedFile, ParsedHunk

PY_LANGUAGE = Language(tree_sitter_python.language())

DEFAULT_WINDOW_RADIUS = 5
MAX_WINDOW_LINES = 80

SOURCE_EXTENSIONS: frozenset[str] = frozenset(
    {".py", ".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs", ".go", ".rb", ".java", ".kt", ".rs"}
)
_JS_LIKE_TEST_MARKERS: tuple[str, ...] = (".test", ".spec")
_TEST_DIRS: frozenset[str] = frozenset({"tests", "test", "__tests__", "spec", "specs"})
_NON_TESTABLE_NAMES: frozenset[str] = frozenset({"__init__.py", "conftest.py", "setup.py"})


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ScopeKind(StrEnum):
    CLASS = "class"
    FUNCTION = "function"
    METHOD = "method"


class ContextStrategy(StrEnum):
    AST = "ast"
    LINE_WINDOW = "line_window"


class EnclosingScope(_Model):
    kind: ScopeKind
    name: str
    signature: str
    docstring: str | None = None
    decorators: list[str] = Field(default_factory=list)
    start_line: int
    end_line: int


class HunkContext(_Model):
    hunk_index: int
    changed_lines: list[int]
    strategy: ContextStrategy
    enclosing_scopes: list[EnclosingScope] = Field(default_factory=list)
    line_window: str | None = None


class FileContext(_Model):
    file_path: str
    language: str | None
    hunks: list[HunkContext] = Field(default_factory=list)


class CoverageReport(_Model):
    test_coverage_map: dict[str, list[str]] = Field(
        default_factory=dict, description="Source file -> test files touched in the same PR."
    )
    untested_source_files: list[str] = Field(default_factory=list)
    test_files: list[str] = Field(default_factory=list)


class PRContext(_Model):
    files: list[FileContext] = Field(default_factory=list)
    test_coverage_map: dict[str, list[str]] = Field(default_factory=dict)
    untested_source_files: list[str] = Field(default_factory=list)


# --------------------------------------------------------------------------- AST


def _node_text(source: bytes, node: Node) -> str:
    return source[node.start_byte : node.end_byte].decode("utf-8", errors="replace")


def _signature(source: bytes, node: Node) -> str:
    body = node.child_by_field_name("body")
    end = body.start_byte if body is not None else node.end_byte
    header = source[node.start_byte : end].decode("utf-8", errors="replace").rstrip()
    return " ".join(header.split())  # collapse multi-line signatures to one line


def _docstring(source: bytes, node: Node) -> str | None:
    body = node.child_by_field_name("body")
    if body is None or body.named_child_count == 0:
        return None
    first = body.named_children[0]
    if first.type != "expression_statement" or first.named_child_count != 1:
        return None
    string = first.named_children[0]
    if string.type != "string":
        return None
    raw = _node_text(source, string)
    try:
        value = ast.literal_eval(raw)
    except (ValueError, SyntaxError):
        return None
    return inspect.cleandoc(value) if isinstance(value, str) else None


def _decorators(source: bytes, node: Node) -> list[str]:
    parent = node.parent
    if parent is None or parent.type != "decorated_definition":
        return []
    return [_node_text(source, c).strip() for c in parent.named_children if c.type == "decorator"]


def _scope_chain(source: bytes, node: Node) -> list[EnclosingScope]:
    """Every function/class containing ``node``, outermost first."""
    defs: list[Node] = []
    current: Node | None = node
    while current is not None:
        if current.type in ("function_definition", "class_definition"):
            defs.append(current)
        current = current.parent
    defs.reverse()

    chain: list[EnclosingScope] = []
    parent_kind: ScopeKind | None = None
    for d in defs:
        if d.type == "class_definition":
            kind = ScopeKind.CLASS
        else:
            kind = ScopeKind.METHOD if parent_kind is ScopeKind.CLASS else ScopeKind.FUNCTION
        name_node = d.child_by_field_name("name")
        outer = d.parent if d.parent is not None and d.parent.type == "decorated_definition" else d
        chain.append(
            EnclosingScope(
                kind=kind,
                name=_node_text(source, name_node) if name_node is not None else "<anonymous>",
                signature=_signature(source, d),
                docstring=_docstring(source, d),
                decorators=_decorators(source, d),
                start_line=outer.start_point[0] + 1,
                end_line=d.end_point[0] + 1,
            )
        )
        parent_kind = kind
    return chain


def _node_at_line(root: Node, line: int, source_lines: list[bytes]) -> Node | None:
    row = line - 1
    if row < 0 or row >= len(source_lines):
        return None
    text = source_lines[row]
    stripped = text.lstrip()
    if not stripped.strip():
        return None  # blank lines: indentation alone is ambiguous
    col = len(text) - len(stripped)
    return root.named_descendant_for_point_range((row, col), (row, max(col, len(text) - 1)))


def extract_enclosing_scopes(source: str, lines: Iterable[int]) -> list[EnclosingScope]:
    """Return the unique enclosing function/class scopes of ``lines`` in Python ``source``.

    Scopes are ordered by start line (outer scopes before the inner ones they contain).
    """
    data = source.encode("utf-8")
    tree = Parser(PY_LANGUAGE).parse(data)
    source_lines = data.split(b"\n")
    seen: dict[tuple[int, int, str], EnclosingScope] = {}
    for line in sorted(set(lines)):
        node = _node_at_line(tree.root_node, line, source_lines)
        if node is None:
            continue
        for scope in _scope_chain(data, node):
            seen.setdefault((scope.start_line, scope.end_line, scope.name), scope)
    return sorted(seen.values(), key=lambda s: (s.start_line, -s.end_line))


# ------------------------------------------------------------------ line window


def build_line_window(
    lines_by_number: Mapping[int, str],
    changed_lines: Iterable[int],
    radius: int = DEFAULT_WINDOW_RADIUS,
    max_lines: int = MAX_WINDOW_LINES,
) -> str:
    """Render ``L{n}: code`` for lines within ``radius`` of any changed line."""
    changed = sorted(set(changed_lines))
    if not changed or not lines_by_number:
        return ""
    wanted: set[int] = set()
    for n in changed:
        wanted.update(range(n - radius, n + radius + 1))
    selected = sorted(n for n in wanted if n in lines_by_number)[:max_lines]
    width = len(str(selected[-1])) if selected else 1
    out: list[str] = []
    prev: int | None = None
    for n in selected:
        if prev is not None and n != prev + 1:
            out.append("...")
        out.append(f"L{n:<{width}}: {lines_by_number[n]}")
        prev = n
    return "\n".join(out)


def _source_lines(source: str) -> dict[int, str]:
    return {i: line.rstrip("\r") for i, line in enumerate(source.split("\n"), start=1)}


# ------------------------------------------------------------------ per hunk


def _language_for(path: str) -> str | None:
    suffix = PurePosixPath(path).suffix.lower()
    return {
        ".py": "python",
        ".ts": "typescript",
        ".tsx": "typescript",
        ".js": "javascript",
        ".jsx": "javascript",
        ".mjs": "javascript",
        ".cjs": "javascript",
        ".go": "go",
        ".rb": "ruby",
        ".java": "java",
        ".kt": "kotlin",
        ".rs": "rust",
    }.get(suffix)


def _changed_lines(hunk: ParsedHunk) -> list[int]:
    """Added lines; for pure-deletion hunks, the surviving context lines around the cut."""
    return list(hunk.added_lines) if hunk.added_lines else sorted(hunk.target_lines)


def build_hunk_context(
    hunk_index: int,
    hunk: ParsedHunk,
    language: str | None,
    source: str | None,
    radius: int = DEFAULT_WINDOW_RADIUS,
) -> HunkContext:
    changed = _changed_lines(hunk)
    if language == "python" and source is not None:
        scopes = extract_enclosing_scopes(source, changed)
        if scopes:
            return HunkContext(
                hunk_index=hunk_index,
                changed_lines=changed,
                strategy=ContextStrategy.AST,
                enclosing_scopes=scopes,
            )
    lines = _source_lines(source) if source is not None else dict(hunk.target_lines)
    return HunkContext(
        hunk_index=hunk_index,
        changed_lines=changed,
        strategy=ContextStrategy.LINE_WINDOW,
        line_window=build_line_window(lines, changed, radius=radius),
    )


def build_file_context(
    parsed_file: ParsedFile, source: str | None = None, radius: int = DEFAULT_WINDOW_RADIUS
) -> FileContext:
    language = _language_for(parsed_file.file_path)
    hunks = [
        build_hunk_context(i, h, language, source, radius=radius)
        for i, h in enumerate(parsed_file.hunks)
        if h.target_lines  # deleted files have nothing on the new side
    ]
    return FileContext(file_path=parsed_file.file_path, language=language, hunks=hunks)


# ------------------------------------------------------------- test coverage


def is_test_file(path: str) -> bool:
    p = PurePosixPath(path)
    name = p.name.lower()
    stem = name.split(".", 1)[0]
    if name.endswith(".py"):
        return name.startswith("test_") or stem.endswith("_test") or name == "conftest.py"
    if name.endswith("_test.go"):
        return True
    if any(marker in name for marker in (".test.", ".spec.")):
        return True
    if p.suffix in (".java", ".kt") and (p.stem.endswith("Test") or p.stem.endswith("Tests")):
        return True
    return p.suffix.lower() in SOURCE_EXTENSIONS and any(
        part.lower() in _TEST_DIRS for part in p.parts[:-1]
    )


def _is_source_file(path: str) -> bool:
    p = PurePosixPath(path)
    if p.suffix.lower() not in SOURCE_EXTENSIONS or is_test_file(path):
        return False
    name = p.name.lower()
    return name not in _NON_TESTABLE_NAMES and not name.endswith(".d.ts")


def _test_subject(path: str) -> str:
    """Normalised name a test file is about: ``tests/test_auth.py`` -> ``auth``."""
    p = PurePosixPath(path)
    stem = p.name.split(".", 1)[0] if p.suffix.lower() != ".py" else p.stem
    for marker in _JS_LIKE_TEST_MARKERS:  # utils.test.ts -> utils
        if marker in p.name:
            stem = p.name.split(marker, 1)[0]
            break
    lowered = stem.lower()
    if lowered.startswith("test_"):
        stem = stem[5:]
    elif lowered.endswith("_test"):
        stem = stem[:-5]
    elif stem.endswith("Tests"):
        stem = stem[:-5]
    elif stem.endswith("Test"):
        stem = stem[:-4]
    return stem.lower()


def _source_subject(path: str) -> str:
    p = PurePosixPath(path)
    return p.name.split(".", 1)[0].lower()


def _test_matches(source_subject: str, test_subject: str) -> bool:
    return test_subject == source_subject or test_subject.startswith(source_subject + "_")


def build_test_coverage_map(parsed: ParsedDiff) -> CoverageReport:
    """Map each changed source file to the test files touched in the same PR."""
    live = [f for f in parsed.files if f.status is not FileStatus.DELETED]
    tests = [f.file_path for f in live if is_test_file(f.file_path)]
    sources = [f.file_path for f in live if _is_source_file(f.file_path)]
    test_subjects = {t: _test_subject(t) for t in tests}

    coverage: dict[str, list[str]] = {}
    for src in sources:
        subject = _source_subject(src)
        coverage[src] = sorted(t for t, ts in test_subjects.items() if _test_matches(subject, ts))
    untested = [src for src, matched in coverage.items() if not matched]
    return CoverageReport(
        test_coverage_map=coverage, untested_source_files=untested, test_files=tests
    )


# ---------------------------------------------------------------- entry point


def build_pr_context(
    parsed: ParsedDiff,
    source_files: Mapping[str, str] | None = None,
    radius: int = DEFAULT_WINDOW_RADIUS,
) -> PRContext:
    """Build per-hunk context for every live file and the PR test coverage map.

    ``source_files`` maps new-side file paths to their full post-change contents.
    """
    sources = source_files or {}
    files = [
        build_file_context(f, sources.get(f.file_path), radius=radius)
        for f in parsed.files
        if f.status is not FileStatus.DELETED
    ]
    coverage = build_test_coverage_map(parsed)
    return PRContext(
        files=files,
        test_coverage_map=coverage.test_coverage_map,
        untested_source_files=coverage.untested_source_files,
    )
