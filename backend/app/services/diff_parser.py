"""Parse raw unified git diffs into grounded, line-numbered structures.

The output of this module is the single source of truth for which new-file lines a
finding may legally point at (``ParsedFile.valid_new_lines``) and how those lines map
onto GitHub's legacy diff ``position`` (``ParsedFile.line_to_position``).
"""

from __future__ import annotations

import re
from enum import StrEnum
from pathlib import PurePosixPath

from pydantic import BaseModel, ConfigDict, Field
from unidiff import PatchedFile, PatchSet
from unidiff.errors import UnidiffParseError

LOCKFILE_NAMES: frozenset[str] = frozenset(
    {"package-lock.json", "yarn.lock", "pnpm-lock.yaml", "poetry.lock", "uv.lock"}
)
GENERATED_SUFFIXES: tuple[str, ...] = (".min.js", ".min.css")

_RENAME_FROM = re.compile(r"^rename from (.+)$")
_RENAME_TO = re.compile(r"^rename to (.+)$")
_GIT_HEADER = re.compile(r"^diff --git a/(.+) b/(.+)$")


class DiffParseError(ValueError):
    """Raised when the raw diff text is not a parseable unified diff."""


class FileStatus(StrEnum):
    ADDED = "added"
    MODIFIED = "modified"
    DELETED = "deleted"
    RENAMED = "renamed"


class SkipReason(StrEnum):
    BINARY = "binary"
    LOCKFILE = "lockfile"
    GENERATED = "generated"


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ParsedHunk(_Model):
    source_start: int
    source_length: int
    target_start: int
    target_length: int
    section_header: str = ""
    text: str = Field(description="Line-numbered hunk body, e.g. 'L42: + code'.")
    added_lines: list[int] = Field(default_factory=list)
    removed_lines: list[int] = Field(
        default_factory=list, description="Old-file line numbers removed by this hunk."
    )
    target_lines: dict[int, str] = Field(
        default_factory=dict,
        description="New-file line number -> content for every added/context line.",
    )


class ParsedFile(_Model):
    file_path: str
    old_path: str | None = None
    status: FileStatus
    hunks: list[ParsedHunk] = Field(default_factory=list)
    valid_new_lines: set[int] = Field(default_factory=set)
    line_to_position: dict[int, int] = Field(default_factory=dict)

    @property
    def added_lines(self) -> list[int]:
        return [n for h in self.hunks for n in h.added_lines]

    def is_valid_line(self, line: int) -> bool:
        return line in self.valid_new_lines


class SkippedFile(_Model):
    file_path: str
    reason: SkipReason


class ParsedDiff(_Model):
    files: list[ParsedFile] = Field(default_factory=list)
    skipped: list[SkippedFile] = Field(default_factory=list)

    def get_file(self, path: str) -> ParsedFile | None:
        return next((f for f in self.files if f.file_path == path), None)

    @property
    def file_paths(self) -> list[str]:
        return [f.file_path for f in self.files]


def _strip_prefix(path: str | None) -> str | None:
    if path is None or path == "/dev/null":
        return None
    if path.startswith(("a/", "b/")):
        return path[2:]
    return path


def _header_info(patched: PatchedFile) -> dict[str, str | bool]:
    """Read git extended headers that unidiff does not always surface reliably."""
    info: dict[str, str | bool] = {}
    for raw in patched.patch_info or []:
        line = raw.rstrip("\r\n")
        if m := _GIT_HEADER.match(line):
            info["git_a"], info["git_b"] = m.group(1), m.group(2)
        elif m := _RENAME_FROM.match(line):
            info["rename_from"] = m.group(1)
        elif m := _RENAME_TO.match(line):
            info["rename_to"] = m.group(1)
        elif line.startswith("new file mode"):
            info["added"] = True
        elif line.startswith("deleted file mode"):
            info["deleted"] = True
        elif line.startswith("Binary files ") or line.startswith("GIT binary patch"):
            info["binary"] = True
    return info


def _skip_reason(path: str, is_binary: bool) -> SkipReason | None:
    if is_binary:
        return SkipReason.BINARY
    name = PurePosixPath(path).name.lower()
    if name in LOCKFILE_NAMES:
        return SkipReason.LOCKFILE
    if name.endswith(GENERATED_SUFFIXES):
        return SkipReason.GENERATED
    return None


def _resolve_paths(
    patched: PatchedFile, info: dict[str, str | bool]
) -> tuple[FileStatus, str, str | None]:
    source = _strip_prefix(patched.source_file)
    target = _strip_prefix(patched.target_file)
    git_a = info.get("git_a") if isinstance(info.get("git_a"), str) else None
    git_b = info.get("git_b") if isinstance(info.get("git_b"), str) else None

    if info.get("added") or patched.is_added_file:
        return FileStatus.ADDED, str(target or git_b or patched.path), None
    if info.get("deleted") or patched.is_removed_file:
        return FileStatus.DELETED, str(source or git_a or patched.path), None

    rename_from = info.get("rename_from")
    rename_to = info.get("rename_to")
    if isinstance(rename_from, str) and isinstance(rename_to, str):
        return FileStatus.RENAMED, rename_to, rename_from
    if source and target and source != target:
        return FileStatus.RENAMED, target, source
    return FileStatus.MODIFIED, str(target or source or git_b or patched.path), None


def _parse_file(patched: PatchedFile, status: FileStatus, path: str, old: str | None) -> ParsedFile:
    hunks: list[ParsedHunk] = []
    valid: set[int] = set()
    positions: dict[int, int] = {}
    position = 0  # GitHub: position 1 is the first line after the first @@ header.

    for index, hunk in enumerate(patched):
        if index > 0:
            position += 1  # every subsequent @@ header occupies a position
        rendered: list[str] = []
        added: list[int] = []
        removed: list[int] = []
        target_lines: dict[int, str] = {}
        width = len(str(max(hunk.target_start + hunk.target_length, 1)))

        for line in hunk:
            position += 1
            content = line.value.rstrip("\r\n")
            if line.line_type == "\\":
                rendered.append(f"{'':>{width + 1}}  \\{content}")
                continue
            if line.is_added or line.is_context:
                n = line.target_line_no
                assert n is not None
                valid.add(n)
                positions[n] = position
                target_lines[n] = content
                marker = "+" if line.is_added else " "
                if line.is_added:
                    added.append(n)
                rendered.append(f"L{n:<{width}}: {marker} {content}")
            elif line.is_removed:
                assert line.source_line_no is not None
                removed.append(line.source_line_no)
                rendered.append(f"{'':>{width + 1}}: - {content}")

        hunks.append(
            ParsedHunk(
                source_start=hunk.source_start,
                source_length=hunk.source_length,
                target_start=hunk.target_start,
                target_length=hunk.target_length,
                section_header=(hunk.section_header or "").strip(),
                text="\n".join(rendered),
                added_lines=added,
                removed_lines=removed,
                target_lines=target_lines,
            )
        )

    return ParsedFile(
        file_path=path,
        old_path=old,
        status=status,
        hunks=hunks,
        valid_new_lines=valid,
        line_to_position=positions,
    )


def parse_diff(raw_diff: str) -> ParsedDiff:
    """Parse a raw unified (git) diff, skipping binary, lock and minified files."""
    if not raw_diff.strip():
        return ParsedDiff()
    try:
        patch = PatchSet(raw_diff.replace("\r\n", "\n"))
    except UnidiffParseError as exc:
        raise DiffParseError(f"Invalid unified diff: {exc}") from exc

    files: list[ParsedFile] = []
    skipped: list[SkippedFile] = []
    for patched in patch:
        info = _header_info(patched)
        status, path, old = _resolve_paths(patched, info)
        is_binary = bool(info.get("binary")) or bool(getattr(patched, "is_binary_file", False))
        if reason := _skip_reason(path, is_binary):
            skipped.append(SkippedFile(file_path=path, reason=reason))
            continue
        files.append(_parse_file(patched, status, path, old))
    return ParsedDiff(files=files, skipped=skipped)
