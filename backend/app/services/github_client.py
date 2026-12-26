"""GitHub integration: PR URL parsing, webhook signatures, PR fetching and review posting.

Reads (PR metadata, diff, file contents) work anonymously for public repositories;
a ``GITHUB_TOKEN`` raises the rate limit and unlocks private repositories. Posting a
review always requires a token.

Inline comments are anchored with ``line`` / ``start_line`` + ``side="RIGHT"`` and are
only emitted for lines in the parsed diff's ``valid_new_lines`` (see CLAUDE.md).
"""

from __future__ import annotations

import ast
import asyncio
import hashlib
import hmac
import logging
import re
import textwrap
from collections.abc import Iterable
from typing import Any, Self
from urllib.parse import quote

import httpx
from pydantic import BaseModel, ConfigDict, Field

from app.models.schemas import Finding, Severity, Source, Verdict
from app.services.diff_parser import (
    DiffParseError,
    FileStatus,
    ParsedDiff,
    ParsedFile,
    ParsedHunk,
    parse_diff,
)

logger = logging.getLogger(__name__)

GITHUB_API_URL = "https://api.github.com"
API_VERSION = "2022-11-28"
USER_AGENT = "pr-sentinel"
DIFF_MEDIA_TYPE = "application/vnd.github.v3.diff"
RAW_MEDIA_TYPE = "application/vnd.github.raw+json"
JSON_MEDIA_TYPE = "application/vnd.github+json"

MAX_SOURCE_FILE_BYTES = 100 * 1024
MAX_SOURCE_FILES = 50
SOURCE_FETCH_CONCURRENCY = 8

# ------------------------------------------------------------------- errors


class GitHubError(Exception):
    """A GitHub API call failed (network error or unexpected status)."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class GitHubNotFoundError(GitHubError):
    """404: the repository / PR does not exist or the token cannot see it."""


class GitHubRateLimitError(GitHubError):
    """403/429 with the rate limit exhausted."""


class GitHubAuthError(GitHubError):
    """Missing or rejected credentials."""


# ---------------------------------------------------------------- PR URLs

_PR_URL_RE = re.compile(
    r"^https?://(?:www\.)?github\.com/"
    r"(?P<owner>[A-Za-z0-9](?:[A-Za-z0-9-]{0,38}))/"
    r"(?P<repo>[A-Za-z0-9._-]{1,100})/"
    r"pull/(?P<number>[0-9]{1,10})"
    r"(?:/(?:files|commits|checks|changes)?)?/?"
    r"(?:[?#].*)?$"
)


def parse_pr_url(url: str) -> tuple[str, str, int]:
    """Parse ``https://github.com/{owner}/{repo}/pull/{number}`` into its parts.

    Trailing ``/files`` / ``/commits`` tabs, a trailing slash, a query string or a
    fragment are tolerated. Raises ``ValueError`` for anything else.
    """
    if not isinstance(url, str) or not url.strip():
        raise ValueError("PR URL must be a non-empty string")
    match = _PR_URL_RE.match(url.strip())
    if match is None:
        raise ValueError(
            f"Invalid GitHub pull request URL {url!r}: "
            "expected https://github.com/{owner}/{repo}/pull/{number}"
        )
    repo = match["repo"]
    if repo in {".", ".."} or repo.endswith(".git"):
        raise ValueError(f"Invalid repository name in PR URL {url!r}")
    number = int(match["number"])
    if number < 1:
        raise ValueError(f"Invalid pull request number in PR URL {url!r}")
    return match["owner"], repo, number


# --------------------------------------------------------------- webhooks

_SIGNATURE_RE = re.compile(r"^sha256=([0-9a-fA-F]{64})$")


def compute_webhook_signature(payload: bytes, secret: str) -> str:
    digest = hmac.new(secret.encode("utf-8"), payload, hashlib.sha256).hexdigest()
    return f"sha256={digest}"


def verify_webhook_signature(payload: bytes, signature_header: str | None, secret: str) -> bool:
    """Check GitHub's ``X-Hub-Signature-256`` header (``sha256=<hex>``) in constant time.

    Fails closed: an empty secret, a missing header or a malformed header is rejected.
    """
    if not secret or not signature_header:
        return False
    match = _SIGNATURE_RE.match(signature_header.strip())
    if match is None:
        return False
    expected = compute_webhook_signature(payload, secret)
    return hmac.compare_digest(f"sha256={match[1].lower()}", expected)


# ----------------------------------------------------------------- models


class PRBundle(BaseModel):
    """Everything the review pipeline needs about one pull request."""

    model_config = ConfigDict(extra="forbid")

    owner: str
    repo: str
    pr_number: int
    title: str
    head_sha: str
    base_sha: str
    html_url: str
    raw_diff: str
    source_files: dict[str, str] = Field(default_factory=dict)
    skipped_source_files: dict[str, str] = Field(
        default_factory=dict, description="path -> reason the full content was not fetched"
    )

    @property
    def repo_full_name(self) -> str:
        return f"{self.owner}/{self.repo}"


class PostedReview(BaseModel):
    model_config = ConfigDict(extra="forbid")

    review_id: int
    html_url: str | None = None
    event: str
    comment_count: int


# --------------------------------------------------------- review payload

_SEVERITY_BADGE = {
    Severity.CRITICAL: "🔴 Critical",
    Severity.HIGH: "🟠 High",
    Severity.MEDIUM: "🟡 Medium",
    Severity.LOW: "🔵 Low",
}
_SOURCE_LABEL = {
    Source.STATIC: "static analysis",
    Source.LLM: "LLM",
    Source.HYBRID: "static + LLM",
}
_VERDICT_LABEL = {
    Verdict.APPROVE: "✅ Approve",
    Verdict.COMMENT: "💬 Comment",
    Verdict.REQUEST_CHANGES: "⛔ Request changes",
}
_FENCED_ONLY_RE = re.compile(r"^```[ \t]*[\w+.-]*[ \t]*\n(?P<code>.*?)\n?```$", re.DOTALL)


def _hunk_containing(file: ParsedFile, start: int, end: int) -> ParsedHunk | None:
    """The hunk whose new-side lines cover every line in ``start..end``."""
    for hunk in file.hunks:
        if all(n in hunk.target_lines for n in range(start, end + 1)):
            return hunk
    return None


def _looks_like_python(code: str) -> bool:
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError):
        return False
    if not tree.body:
        return False
    # Prose like "Remove" or "TODO" parses as a bare name/constant expression.
    return not all(
        isinstance(node, ast.Expr) and isinstance(node.value, ast.Name | ast.Constant)
        for node in tree.body
    )


def extract_suggestion_code(suggested_fix: str, file_path: str) -> str | None:
    """Return replacement code if ``suggested_fix`` is *only* code, else ``None``.

    Accepted forms: a single fenced code block with nothing around it (any language),
    or, for ``.py`` files, unfenced text that parses as Python. Prose with embedded
    code is not a clean replacement and is rendered as plain text instead.
    """
    text = suggested_fix.strip("\n")
    if not text.strip():
        return None
    fenced = _FENCED_ONLY_RE.match(text.strip())
    if fenced is not None:
        code = fenced["code"]
        if "```" in code or not code.strip():
            return None
        if file_path.endswith(".py") and not _looks_like_python(textwrap.dedent(code)):
            return None
        return code
    if "```" in text or not file_path.endswith(".py"):
        return None
    return text if _looks_like_python(textwrap.dedent(text)) else None


def _reindent(code: str, original_first_line: str) -> str:
    """Give ``code`` the indentation of the first line it replaces."""
    indent = original_first_line[: len(original_first_line) - len(original_first_line.lstrip())]
    lines = textwrap.dedent(code).splitlines()
    return "\n".join(f"{indent}{line}" if line.strip() else "" for line in lines)


def format_comment_body(finding: Finding, suggestion: str | None = None) -> str:
    badge = (
        f"**{_SEVERITY_BADGE[finding.severity]}** · `{finding.category.value}` · "
        f"{_SOURCE_LABEL[finding.source]} · confidence {finding.confidence:.2f}"
    )
    parts = [badge, f"**{finding.title}**", finding.explanation.strip()]
    if suggestion is not None:
        parts.append(f"```suggestion\n{suggestion}\n```")
    elif finding.suggested_fix.strip():
        parts.append(f"**Suggested fix:** {finding.suggested_fix.strip()}")
    return "\n\n".join(parts)


def build_inline_comment(finding: Finding, parsed_diff: ParsedDiff) -> dict[str, Any] | None:
    """One GitHub review comment for ``finding``, or ``None`` if it cannot be anchored.

    Multi-line comments (and suggestions) need the whole range inside one hunk; when a
    range is only partially in the diff the comment falls back to a single valid line
    without a suggestion. Findings with no valid line are dropped.
    """
    file = parsed_diff.get_file(finding.file_path)
    if file is None or file.status == FileStatus.DELETED:
        return None
    start, end = finding.line_start, finding.line_end
    hunk = _hunk_containing(file, start, end)

    if hunk is None:
        anchor = next((n for n in (start, end) if file.is_valid_line(n)), None)
        if anchor is None:
            return None
        body = format_comment_body(finding)
        return {"path": file.file_path, "line": anchor, "side": "RIGHT", "body": body}

    suggestion: str | None = None
    code = extract_suggestion_code(finding.suggested_fix, file.file_path)
    if code is not None:
        candidate = _reindent(code, hunk.target_lines[start])
        original = "\n".join(hunk.target_lines[n] for n in range(start, end + 1))
        if candidate.rstrip() != original.rstrip():
            suggestion = candidate

    comment: dict[str, Any] = {
        "path": file.file_path,
        "line": end,
        "side": "RIGHT",
        "body": format_comment_body(finding, suggestion),
    }
    if end > start:
        comment["start_line"] = start
        comment["start_side"] = "RIGHT"
    return comment


def format_summary_markdown(
    verdict: Verdict, findings: Iterable[Finding], *, review_url: str | None = None
) -> str:
    """Top-level review body: verdict and a per-severity tally."""
    findings = list(findings)
    lines = ["## 🛡️ PR Sentinel review", "", f"**Verdict:** {_VERDICT_LABEL[verdict]}", ""]
    if not findings:
        lines.append("No issues found in the changed lines.")
    else:
        counts = {s: sum(f.severity == s for f in findings) for s in Severity}
        tally = ", ".join(f"{n} {s.value}" for s, n in counts.items() if n)
        noun = "finding" if len(findings) == 1 else "findings"
        lines.append(f"{len(findings)} {noun} ({tally}). See the inline comments for details.")
    if review_url:
        lines += ["", f"[Full report]({review_url})"]
    return "\n".join(lines)


def format_review_payload(
    commit_id: str,
    verdict: Verdict,
    findings: Iterable[Finding],
    parsed_diff: ParsedDiff,
    summary_md: str,
) -> dict[str, Any]:
    """Body for ``POST /repos/{owner}/{repo}/pulls/{pr_number}/reviews``."""
    comments = [c for f in findings if (c := build_inline_comment(f, parsed_diff)) is not None]
    return {
        "commit_id": commit_id,
        "event": Verdict(verdict).value,
        "body": summary_md,
        "comments": comments,
    }


# ----------------------------------------------------------------- client


def _raise_for_status(resp: httpx.Response, what: str) -> None:
    if resp.is_success:
        return
    code = resp.status_code
    try:
        message = str(resp.json().get("message", "")) or resp.reason_phrase
    except ValueError:
        message = resp.reason_phrase
    detail = f"GitHub {what} failed ({code}): {message}"
    if code == 404:
        raise GitHubNotFoundError(detail, status_code=code)
    if code == 429 or (
        code == 403
        and (resp.headers.get("x-ratelimit-remaining") == "0" or "rate limit" in message.lower())
    ):
        reset = resp.headers.get("x-ratelimit-reset")
        suffix = f" (resets at epoch {reset})" if reset else ""
        raise GitHubRateLimitError(f"GitHub API rate limit exceeded{suffix}", status_code=code)
    if code in (401, 403):
        raise GitHubAuthError(detail, status_code=code)
    raise GitHubError(detail, status_code=code)


class GitHubClient:
    """Async GitHub REST client. Pass ``http`` to inject a client (e.g. a MockTransport)."""

    def __init__(
        self,
        token: str | None = None,
        *,
        http: httpx.AsyncClient | None = None,
        base_url: str = GITHUB_API_URL,
        timeout: float = 30.0,
    ) -> None:
        self._token = token or None
        self._base_url = base_url.rstrip("/")
        self._owns_http = http is None
        self._http = http or httpx.AsyncClient(timeout=timeout, follow_redirects=True)

    @property
    def has_token(self) -> bool:
        return self._token is not None

    async def aclose(self) -> None:
        if self._owns_http:
            await self._http.aclose()

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *_exc: object) -> None:
        await self.aclose()

    def _headers(self, accept: str = JSON_MEDIA_TYPE) -> dict[str, str]:
        headers = {
            "Accept": accept,
            "X-GitHub-Api-Version": API_VERSION,
            "User-Agent": USER_AGENT,
        }
        if self._token:
            headers["Authorization"] = f"Bearer {self._token}"
        return headers

    async def _request(
        self,
        method: str,
        path: str,
        *,
        what: str,
        accept: str = JSON_MEDIA_TYPE,
        params: dict[str, str] | None = None,
        json: Any | None = None,
    ) -> httpx.Response:
        try:
            resp = await self._http.request(
                method,
                f"{self._base_url}{path}",
                headers=self._headers(accept),
                params=params,
                json=json,
            )
        except httpx.HTTPError as exc:
            raise GitHubError(f"GitHub {what} request failed: {exc}") from exc
        _raise_for_status(resp, what)
        return resp

    @staticmethod
    def _pr_path(owner: str, repo: str, pr_number: int) -> str:
        return f"/repos/{quote(owner, safe='')}/{quote(repo, safe='')}/pulls/{int(pr_number)}"

    async def fetch_pr_bundle(
        self,
        owner: str,
        repo: str,
        pr_number: int,
        *,
        include_source: bool = True,
    ) -> PRBundle:
        """Fetch metadata, the unified diff and (optionally) full ``.py`` file contents."""
        pr_path = self._pr_path(owner, repo, pr_number)
        meta_resp, diff_resp = await asyncio.gather(
            self._request("GET", pr_path, what="pull request fetch"),
            self._request("GET", pr_path, what="diff fetch", accept=DIFF_MEDIA_TYPE),
        )
        try:
            meta = meta_resp.json()
            head_sha = str(meta["head"]["sha"])
            base_sha = str(meta["base"]["sha"])
        except (ValueError, KeyError, TypeError) as exc:
            raise GitHubError(f"Unexpected pull request payload from GitHub: {exc}") from exc
        raw_diff = diff_resp.text

        sources: dict[str, str] = {}
        skipped: dict[str, str] = {}
        if include_source:
            sources, skipped = await self._fetch_sources(owner, repo, head_sha, raw_diff)

        return PRBundle(
            owner=owner,
            repo=repo,
            pr_number=pr_number,
            title=str(meta.get("title") or ""),
            head_sha=head_sha,
            base_sha=base_sha,
            html_url=str(
                meta.get("html_url") or f"https://github.com/{owner}/{repo}/pull/{pr_number}"
            ),
            raw_diff=raw_diff,
            source_files=sources,
            skipped_source_files=skipped,
        )

    async def _fetch_sources(
        self, owner: str, repo: str, ref: str, raw_diff: str
    ) -> tuple[dict[str, str], dict[str, str]]:
        try:
            parsed = parse_diff(raw_diff)
        except DiffParseError:
            return {}, {}  # the pipeline reports the malformed diff itself
        paths = [
            f.file_path
            for f in parsed.files
            if f.file_path.endswith(".py") and f.status != FileStatus.DELETED
        ]
        skipped = {p: "too_many_files" for p in paths[MAX_SOURCE_FILES:]}
        paths = paths[:MAX_SOURCE_FILES]
        semaphore = asyncio.Semaphore(SOURCE_FETCH_CONCURRENCY)

        async def one(path: str) -> tuple[str, str | None, str | None]:
            async with semaphore:
                try:
                    return path, await self.fetch_file_content(owner, repo, path, ref), None
                except _FileTooLargeError:
                    return path, None, "too_large"
                except GitHubError as exc:
                    logger.info("Skipping source for %s: %s", path, exc)
                    return path, None, "fetch_error"

        sources: dict[str, str] = {}
        for path, content, reason in await asyncio.gather(*(one(p) for p in paths)):
            if content is not None:
                sources[path] = content
            else:
                skipped[path] = reason or "fetch_error"
        return sources, skipped

    async def fetch_file_content(self, owner: str, repo: str, path: str, ref: str) -> str:
        """Raw file content at ``ref``; raises ``_FileTooLargeError`` past 100 KB."""
        resp = await self._request(
            "GET",
            f"/repos/{quote(owner, safe='')}/{quote(repo, safe='')}/contents/{quote(path)}",
            what=f"content fetch for {path}",
            accept=RAW_MEDIA_TYPE,
            params={"ref": ref},
        )
        declared = resp.headers.get("content-length")
        if (declared and declared.isdigit() and int(declared) > MAX_SOURCE_FILE_BYTES) or len(
            resp.content
        ) > MAX_SOURCE_FILE_BYTES:
            raise _FileTooLargeError(path)
        try:
            return resp.content.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise GitHubError(f"{path} is not valid UTF-8") from exc

    async def post_pr_review(
        self, owner: str, repo: str, pr_number: int, payload: dict[str, Any]
    ) -> PostedReview:
        """Create the review (summary + all inline comments) in a single API call.

        GitHub refuses APPROVE / REQUEST_CHANGES on a PR opened by the token's own
        account (422); in that case the review is re-sent once as a COMMENT.
        """
        if not self._token:
            raise GitHubAuthError("Posting a review requires GITHUB_TOKEN to be configured")
        path = f"{self._pr_path(owner, repo, pr_number)}/reviews"
        body = dict(payload)
        try:
            resp = await self._request("POST", path, what="review post", json=body)
        except GitHubError as exc:
            if exc.status_code != 422 or body.get("event") == Verdict.COMMENT.value:
                raise
            logger.warning("Review event %s rejected (%s); retrying as COMMENT", body["event"], exc)
            body["event"] = Verdict.COMMENT.value
            resp = await self._request("POST", path, what="review post", json=body)
        try:
            data = resp.json()
            review_id = int(data["id"])
        except (ValueError, KeyError, TypeError) as exc:
            raise GitHubError(f"Unexpected review payload from GitHub: {exc}") from exc
        return PostedReview(
            review_id=review_id,
            html_url=data.get("html_url"),
            event=body["event"],
            comment_count=len(body.get("comments", [])),
        )


class _FileTooLargeError(GitHubError):
    pass
