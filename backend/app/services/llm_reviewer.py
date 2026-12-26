"""LangGraph multi-pass LLM reviewer.

Graph shape (fan-out / fan-in)::

            ┌──► bug_reviewer ──────┐
    START ──┼──► security_reviewer ─┼──► merge ──► END
            └──► test_reviewer ─────┘

Each reviewer node sends the line-numbered hunks (``L42: + code``) plus enclosing
AST scopes / line windows to an OpenAI-compatible chat endpoint and validates the
reply with ``LLMReviewOutput.model_validate_json``. Invalid JSON gets one corrective
retry; after that the pass yields no findings and records the error in telemetry.
If the provider itself rejects the request because it could not produce JSON in
``json_object`` mode (e.g. Groq's 400 ``json_validate_failed``), the pass retries once
without ``response_format``; the single JSON object is then extracted from the reply
and still validated strictly.
A provider rate limit (HTTP 429, ``openai.RateLimitError``) is retried up to
``rate_limit_retries`` times on its own budget, waiting for the ``Retry-After`` header,
else the "try again in X.Xs" hint in Groq's message, else ``2**attempt`` seconds (plus a
0.5s buffer, capped at 60s).
``merge`` applies the grounding rules (diff lines only, static/LLM dedup into
``hybrid``, confidence floor, per-PR cap).

The client is injectable, so any object exposing
``await client.chat.completions.create(...)`` works (tests use a fake).
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import Annotated, Any, TypedDict

from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, ConfigDict, Field, ValidationError, computed_field

from app.config import Settings, get_settings
from app.models.schemas import Category, Finding, LLMReviewOutput, Source
from app.services.context_builder import ContextStrategy, FileContext, HunkContext, PRContext
from app.services.diff_parser import FileStatus, ParsedDiff, ParsedFile
from app.services.grounding import finalize_findings

logger = logging.getLogger(__name__)

DEFAULT_MAX_RETRIES = 1
DEFAULT_PROMPT_CHAR_BUDGET = 60_000
MIN_MAX_TOKENS = 2048
DEFAULT_RATE_LIMIT_RETRIES = 4
RATE_LIMIT_BUFFER_S = 0.5
RATE_LIMIT_MAX_WAIT_S = 60.0
_ERROR_MAX_CHARS = 500


# ----------------------------------------------------------------- telemetry


class PassTelemetry(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: float = 0.0
    attempts: int = 0
    rate_limit_retries: int = 0
    findings: int = 0
    error: str | None = None


class ReviewTelemetry(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model: str = ""
    passes: list[PassTelemetry] = Field(default_factory=list)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def input_tokens(self) -> int:
        return sum(p.input_tokens for p in self.passes)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def output_tokens(self) -> int:
        return sum(p.output_tokens for p in self.passes)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def errors(self) -> dict[str, str]:
        return {p.name: p.error for p in self.passes if p.error}

    def get_pass(self, name: str) -> PassTelemetry | None:
        return next((p for p in self.passes if p.name == name), None)


def merge_telemetry(left: ReviewTelemetry | None, right: ReviewTelemetry | None) -> ReviewTelemetry:
    """LangGraph reducer: concurrent passes each contribute their own PassTelemetry."""
    if left is None:
        return right or ReviewTelemetry()
    if right is None:
        return left
    return ReviewTelemetry(model=left.model or right.model, passes=[*left.passes, *right.passes])


# --------------------------------------------------------------------- state


class ReviewState(TypedDict, total=False):
    parsed_diff: ParsedDiff
    pr_context: PRContext
    static_findings: list[Finding]
    bug_findings: list[Finding]
    security_findings: list[Finding]
    test_findings: list[Finding]
    all_findings: list[Finding]
    telemetry: Annotated[ReviewTelemetry, merge_telemetry]


class ReviewResult(BaseModel):
    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)

    all_findings: list[Finding]
    bug_findings: list[Finding]
    security_findings: list[Finding]
    test_findings: list[Finding]
    telemetry: ReviewTelemetry


# ------------------------------------------------------------------- prompts


@dataclass(frozen=True)
class PassSpec:
    name: str
    node: str
    state_key: str
    focus: str
    default_category: Category


BUG_PASS = PassSpec(
    name="bug",
    node="bug_reviewer",
    state_key="bug_findings",
    default_category=Category.BUG,
    focus=(
        "correctness bugs only: logic errors, None/null dereferences, off-by-one errors, "
        "wrong conditions or operators, unhandled exceptions and error paths, resource leaks, "
        "race conditions and unsafe shared state in concurrent/async code. "
        'Use category "bug" (or "maintainability" only for code that is clearly fragile). '
        "Do NOT report security vulnerabilities (SQL/command injection, hardcoded secrets or "
        "credentials, SSRF, path traversal, authentication/authorization bypass, unsafe "
        "deserialization): a dedicated security reviewer handles them, and duplicates are noise."
    ),
)
SECURITY_PASS = PassSpec(
    name="security",
    node="security_reviewer",
    state_key="security_findings",
    default_category=Category.SECURITY,
    focus=(
        "security vulnerabilities only: SQL/NoSQL/command injection, SSRF, missing or broken "
        "authentication/authorization and permission checks, unsafe deserialization "
        "(pickle, yaml.load, eval), path traversal, hardcoded secrets/credentials, weak "
        'crypto, and sensitive data exposure. Use category "security".'
    ),
)
TEST_PASS = PassSpec(
    name="test",
    node="test_reviewer",
    state_key="test_findings",
    default_category=Category.MISSING_TEST,
    focus=(
        "missing tests only. Use the COVERAGE section: source files listed as untested had "
        "no test file changed in this PR. Flag new or changed functions, branches and edge "
        "cases (error paths, empty/None inputs, boundaries) that lack tests. Use category "
        '"missing_test", anchor each finding on the added line that introduces the untested '
        "behaviour, and put a concrete, runnable pytest (or the project's unit test framework) "
        "test in suggested_fix. Keep suggested_fix to ONE concise test of 5-12 lines (no "
        "imports or fixtures beyond what that test needs), and escape it as a valid JSON "
        'string: newlines as \\n, double quotes as \\", backslashes as \\\\.'
    ),
)
PASSES: tuple[PassSpec, ...] = (BUG_PASS, SECURITY_PASS, TEST_PASS)

_SYSTEM_TEMPLATE = """\
You are PR Sentinel, a meticulous senior code reviewer. This is the {name} review pass.
Report {focus}

GROUNDING RULES (mandatory):
- Only comment on lines shown as `L<num>` in the DIFF of a file, and only numbers listed in
  that file's "Valid lines". Never invent or estimate line numbers. Prefer added (`+`) lines.
- `file_path` must be copied exactly from a `### File:` header.
- line_start/line_end are integers with line_end >= line_start, both valid lines.
- Report only concrete, high-confidence problems introduced or exposed by this diff. No style
  nits. If there is nothing worth reporting, return {{"findings": []}}.
- confidence is your probability (0.0-1.0) that the finding is real.
- severity: critical | high | medium | low. category: bug | security | missing_test |
  maintainability. source must always be "llm".

OUTPUT: reply with ONE JSON object and nothing else (no prose, no markdown fences), matching
this JSON Schema exactly (no extra keys):
{schema}

Example:
{{"findings": [{{"file_path": "app/db.py", "line_start": 42, "line_end": 42,
"category": "{example_category}", "severity": "high", "confidence": 0.9,
"title": "Short summary", "explanation": "Why this is a problem.",
"suggested_fix": "Concrete code change.", "source": "llm"}}]}}"""


def _compress_ranges(lines: set[int]) -> str:
    if not lines:
        return "(none)"
    ordered = sorted(lines)
    out: list[str] = []
    start = prev = ordered[0]
    for n in [*ordered[1:], None]:
        if n is not None and n == prev + 1:
            prev = n
            continue
        out.append(f"L{start}" if start == prev else f"L{start}-L{prev}")
        if n is not None:
            start = prev = n
    return ", ".join(out)


def _render_hunk_context(ctx: HunkContext) -> str:
    if ctx.strategy is ContextStrategy.AST and ctx.enclosing_scopes:
        parts = []
        for s in ctx.enclosing_scopes:
            line = f"- {s.kind.value} `{s.name}` (L{s.start_line}-L{s.end_line}): {s.signature}"
            if s.decorators:
                line += f"  decorators: {' '.join(s.decorators)}"
            if s.docstring:
                doc = s.docstring.strip().splitlines()[0]
                line += f'\n  docstring: "{doc}"'
            parts.append(line)
        return "Enclosing scopes:\n" + "\n".join(parts)
    if ctx.line_window:
        return "Surrounding lines (new file):\n" + ctx.line_window
    return ""


def _render_file(pf: ParsedFile, fctx: FileContext | None, coverage_note: str | None) -> str:
    header = f"### File: {pf.file_path} ({pf.status.value}"
    if fctx is not None and fctx.language:
        header += f", {fctx.language}"
    header += ")"
    parts = [header, f"Valid lines: {_compress_ranges(pf.valid_new_lines)}"]
    if coverage_note:
        parts.append(f"Coverage: {coverage_note}")
    ctx_by_hunk = {h.hunk_index: h for h in fctx.hunks} if fctx else {}
    for i, hunk in enumerate(pf.hunks):
        if not hunk.target_lines:
            continue
        title = f"#### Hunk {i + 1} @@ -{hunk.source_start} +{hunk.target_start} @@"
        if hunk.section_header:
            title += f" {hunk.section_header}"
        parts += [title, "DIFF:", hunk.text]
        if (hctx := ctx_by_hunk.get(i)) and (rendered := _render_hunk_context(hctx)):
            parts += ["CONTEXT:", rendered]
    return "\n".join(parts)


def _coverage_note(path: str, ctx: PRContext) -> str | None:
    if path in ctx.untested_source_files:
        return "UNTESTED - no test file for this source file was changed in this PR."
    if tests := ctx.test_coverage_map.get(path):
        return "tests changed in this PR: " + ", ".join(tests)
    return None


def build_user_prompt(
    spec: PassSpec,
    parsed: ParsedDiff,
    ctx: PRContext,
    char_budget: int = DEFAULT_PROMPT_CHAR_BUDGET,
) -> str:
    contexts = {f.file_path: f for f in ctx.files}
    sections: list[str] = []
    if spec is TEST_PASS:
        untested = ", ".join(ctx.untested_source_files) or "(none)"
        mapping = json.dumps(ctx.test_coverage_map, sort_keys=True)
        sections.append(f"COVERAGE\nUntested source files: {untested}\nTest map: {mapping}")

    used = sum(len(s) for s in sections)
    omitted = 0
    for pf in parsed.files:
        if pf.status is FileStatus.DELETED or not pf.valid_new_lines:
            continue
        note = _coverage_note(pf.file_path, ctx) if spec is TEST_PASS else None
        block = _render_file(pf, contexts.get(pf.file_path), note)
        if used + len(block) > char_budget and sections:
            omitted += 1
            continue
        sections.append(block)
        used += len(block)
    if omitted:
        sections.append(f"({omitted} more file(s) omitted for length; do not comment on them.)")
    return "Review this pull request diff.\n\n" + "\n\n".join(sections)


def build_system_prompt(spec: PassSpec) -> str:
    return _SYSTEM_TEMPLATE.format(
        name=spec.name,
        focus=spec.focus,
        schema=json.dumps(LLMReviewOutput.model_json_schema(), separators=(",", ":")),
        example_category=spec.default_category.value,
    )


# ----------------------------------------------------------- response parse

_FENCE = re.compile(r"^\s*```(?:json)?\s*\n?(.*?)\n?\s*```\s*$", re.DOTALL)


def parse_llm_output(content: str | None) -> LLMReviewOutput:
    """Strictly validate the model's JSON. Only a surrounding markdown fence is tolerated."""
    if content is None or not content.strip():
        raise ValueError("empty response from model")
    text = content.strip()
    if m := _FENCE.match(text):
        text = m.group(1)
    return LLMReviewOutput.model_validate_json(text)


def extract_llm_output(content: str | None) -> LLMReviewOutput:
    """Parse a reply produced without ``json_object`` mode.

    Such replies may wrap the object in prose or fences, so the outermost ``{...}`` is
    cut out first; the object itself is still validated strictly.
    """
    if content is None or not content.strip():
        raise ValueError("empty response from model")
    text = content.strip()
    if m := _FENCE.match(text):
        text = m.group(1)
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end < start:
        raise ValueError("no JSON object found in model response")
    return LLMReviewOutput.model_validate_json(text[start : end + 1])


_JSON_FAILURE_MARKERS = ("json_validate_failed", "failed to generate json", "json")


def _is_json_mode_rejection(exc: Exception) -> bool:
    """True for a provider 400 caused by ``json_object`` generation failing (e.g. Groq)."""
    if type(exc).__name__ != "BadRequestError" and getattr(exc, "status_code", None) != 400:
        return False
    body = getattr(exc, "body", None)
    text = f"{exc} {json.dumps(body, default=str) if body is not None else ''}".lower()
    return any(marker in text for marker in _JSON_FAILURE_MARKERS)


def _is_rate_limit(exc: Exception) -> bool:
    """True for a provider 429 (``openai.RateLimitError`` or any error with that status)."""
    return type(exc).__name__ == "RateLimitError" or getattr(exc, "status_code", None) == 429


_TRY_AGAIN = re.compile(r"try again in\s+([0-9.hms]+)", re.IGNORECASE)
_DURATION_PART = re.compile(r"(\d+(?:\.\d+)?)(ms|h|m|s)")
_UNIT_SECONDS = {"h": 3600.0, "m": 60.0, "s": 1.0, "ms": 0.001}


def _parse_retry_after(value: str) -> float | None:
    """``Retry-After`` is either delay-seconds or an HTTP date."""
    value = value.strip()
    try:
        return max(0.0, float(value))
    except ValueError:
        pass
    try:
        when = parsedate_to_datetime(value)
    except (TypeError, ValueError):
        return None
    if when.tzinfo is None:
        when = when.replace(tzinfo=UTC)
    return max(0.0, (when - datetime.now(UTC)).total_seconds())


def _parse_try_again(text: str) -> float | None:
    """Groq: "Please try again in 7.66s" / "in 1m2.5s" / "in 450ms"."""
    if not (m := _TRY_AGAIN.search(text)):
        return None
    parts = _DURATION_PART.findall(m.group(1))
    if not parts:
        return None
    return sum(float(n) * _UNIT_SECONDS[unit] for n, unit in parts)


def rate_limit_delay(exc: Exception, attempt: int) -> float:
    """Seconds to wait before retry number ``attempt`` (0-based) after a 429."""
    base: float | None = None
    response = getattr(exc, "response", None)
    headers: Mapping[str, str] | None = getattr(response, "headers", None)
    if headers is not None and (raw := headers.get("retry-after")):
        base = _parse_retry_after(raw)
    if base is None:
        body = getattr(exc, "body", None)
        text = f"{exc} {json.dumps(body, default=str) if body is not None else ''}"
        base = _parse_try_again(text)
    if base is None:
        base = float(2**attempt)
    return min(base + RATE_LIMIT_BUFFER_S, RATE_LIMIT_MAX_WAIT_S)


def _describe_error(exc: Exception) -> str:
    if isinstance(exc, ValidationError):
        errs = exc.errors(include_url=False)[:5]
        detail = "; ".join(f"{'.'.join(map(str, e['loc'])) or '<root>'}: {e['msg']}" for e in errs)
        return f"ValidationError: {detail}"[:_ERROR_MAX_CHARS]
    return f"{type(exc).__name__}: {exc}"[:_ERROR_MAX_CHARS]


def _usage(response: Any) -> tuple[int, int]:
    usage = getattr(response, "usage", None)
    if usage is None:
        return 0, 0
    return int(getattr(usage, "prompt_tokens", 0) or 0), int(
        getattr(usage, "completion_tokens", 0) or 0
    )


def _content(response: Any) -> str | None:
    choices = getattr(response, "choices", None) or []
    if not choices:
        return None
    return getattr(choices[0].message, "content", None)


# ------------------------------------------------------------------ reviewer


class LLMReviewer:
    """Runs the three review passes in parallel through a compiled LangGraph."""

    def __init__(
        self,
        client: Any | None = None,
        settings: Settings | None = None,
        *,
        model: str | None = None,
        max_retries: int = DEFAULT_MAX_RETRIES,
        temperature: float = 0.0,
        prompt_char_budget: int = DEFAULT_PROMPT_CHAR_BUDGET,
        max_tokens: int | None = None,
        rate_limit_retries: int = DEFAULT_RATE_LIMIT_RETRIES,
        sleep_fn: Callable[[float], Awaitable[Any]] = asyncio.sleep,
    ) -> None:
        self.settings = settings or get_settings()
        self.model = model if model is not None else self.settings.llm_model
        self.max_retries = max(0, max_retries)
        self.temperature = temperature
        self.prompt_char_budget = prompt_char_budget
        # Tight output caps truncate the JSON mid-string, which providers report as a JSON
        # generation failure; never go below a generous floor.
        self.max_tokens = None if max_tokens is None else max(MIN_MAX_TOKENS, max_tokens)
        self.rate_limit_retries = max(0, rate_limit_retries)
        self.sleep_fn = sleep_fn
        self._client = client
        self.graph = self._build_graph()

    @property
    def client(self) -> Any:
        if self._client is None:
            from openai import AsyncOpenAI

            self._client = AsyncOpenAI(
                base_url=self.settings.llm_base_url,
                # Local servers (e.g. Ollama) ignore the key but the SDK requires one.
                api_key=self.settings.llm_api_key.get_secret_value() or "not-needed",
            )
        return self._client

    # -- graph -------------------------------------------------------------

    def _build_graph(self) -> Any:
        graph = StateGraph(ReviewState)
        for spec in PASSES:
            graph.add_node(spec.node, self._make_node(spec))
            graph.add_edge(START, spec.node)
        graph.add_node("merge", self._merge_node)
        graph.add_edge([spec.node for spec in PASSES], "merge")
        graph.add_edge("merge", END)
        return graph.compile()

    def _make_node(self, spec: PassSpec) -> Any:
        async def node(state: ReviewState) -> dict[str, Any]:
            findings, telemetry = await self.run_pass(
                spec, state["parsed_diff"], state["pr_context"]
            )
            return {
                spec.state_key: findings,
                "telemetry": ReviewTelemetry(model=self.model, passes=[telemetry]),
            }

        node.__name__ = spec.node
        return node

    async def _merge_node(self, state: ReviewState) -> dict[str, Any]:
        llm = [
            *state.get("bug_findings", []),
            *state.get("security_findings", []),
            *state.get("test_findings", []),
        ]
        final = finalize_findings(
            state.get("static_findings", []),
            llm,
            state["parsed_diff"],
            min_confidence=self.settings.min_confidence,
            max_findings=self.settings.max_findings_per_pr,
            window=self.settings.dedup_line_window,
        )
        return {"all_findings": final}

    # -- a single pass -----------------------------------------------------

    async def run_pass(
        self, spec: PassSpec, parsed: ParsedDiff, ctx: PRContext
    ) -> tuple[list[Finding], PassTelemetry]:
        tele = PassTelemetry(name=spec.name)
        started = time.perf_counter()
        try:
            if not any(
                f.status is not FileStatus.DELETED and f.valid_new_lines for f in parsed.files
            ):
                return [], tele
            if not self.model:
                tele.error = "LLM_MODEL is not configured"
                return [], tele
            output = await self._complete(spec, parsed, ctx, tele)
            findings = [] if output is None else self._normalise(output.findings)
            tele.findings = len(findings)
            return findings, tele
        except Exception as exc:  # one failing pass must not sink the others
            logger.warning("llm_reviewer: %s pass failed: %s", spec.name, exc)
            tele.error = _describe_error(exc)
            return [], tele
        finally:
            tele.latency_ms = round((time.perf_counter() - started) * 1000, 3)

    async def _create(self, spec: PassSpec, kwargs: dict[str, Any], tele: PassTelemetry) -> Any:
        """One chat completion, retrying provider rate limits (independent of other budgets)."""
        attempt = 0
        while True:
            try:
                return await self.client.chat.completions.create(**kwargs)
            except Exception as exc:
                if not _is_rate_limit(exc) or attempt >= self.rate_limit_retries:
                    raise
                delay = rate_limit_delay(exc, attempt)
                attempt += 1
                tele.rate_limit_retries += 1
                logger.warning(
                    "llm_reviewer: %s pass rate limited; retry %d/%d in %.1fs",
                    spec.name,
                    attempt,
                    self.rate_limit_retries,
                    delay,
                )
                await self.sleep_fn(delay)

    async def _complete(
        self, spec: PassSpec, parsed: ParsedDiff, ctx: PRContext, tele: PassTelemetry
    ) -> LLMReviewOutput | None:
        messages: list[dict[str, str]] = [
            {"role": "system", "content": build_system_prompt(spec)},
            {
                "role": "user",
                "content": build_user_prompt(spec, parsed, ctx, self.prompt_char_budget),
            },
        ]
        last_error: Exception | None = None
        json_mode = True
        validation_attempts = 0
        while validation_attempts <= self.max_retries:
            tele.attempts += 1
            kwargs: dict[str, Any] = {
                "model": self.model,
                "messages": messages,
                "temperature": self.temperature,
            }
            if json_mode:
                kwargs["response_format"] = {"type": "json_object"}
            if self.max_tokens is not None:
                kwargs["max_tokens"] = self.max_tokens
            try:
                response = await self._create(spec, kwargs, tele)
            except Exception as exc:
                if json_mode and _is_json_mode_rejection(exc):
                    # One extra attempt without json_object mode; it does not consume the
                    # schema-correction budget. A second failure propagates to run_pass.
                    logger.info("llm_reviewer: %s pass retrying without json mode", spec.name)
                    json_mode = False
                    continue
                raise
            validation_attempts += 1
            in_tok, out_tok = _usage(response)
            tele.input_tokens += in_tok
            tele.output_tokens += out_tok
            content = _content(response)
            try:
                return parse_llm_output(content) if json_mode else extract_llm_output(content)
            except (ValidationError, ValueError) as exc:
                last_error = exc
                messages += [
                    {"role": "assistant", "content": content or ""},
                    {
                        "role": "user",
                        "content": (
                            "Your previous reply was rejected by strict schema validation: "
                            f"{_describe_error(exc)}\nReply again with ONLY the corrected JSON "
                            'object ({"findings": [...]}), no extra keys and no prose.'
                        ),
                    },
                ]
        assert last_error is not None
        tele.error = _describe_error(last_error)
        return None

    @staticmethod
    def _normalise(findings: list[Finding]) -> list[Finding]:
        """Whatever the model claimed, these findings come from the LLM."""
        return [
            f if f.source is Source.LLM else f.model_copy(update={"source": Source.LLM})
            for f in findings
        ]

    # -- entry point -------------------------------------------------------

    async def review(
        self,
        parsed: ParsedDiff,
        pr_context: PRContext,
        static_findings: list[Finding] | None = None,
    ) -> ReviewResult:
        state: ReviewState = {
            "parsed_diff": parsed,
            "pr_context": pr_context,
            "static_findings": list(static_findings or []),
            "telemetry": ReviewTelemetry(model=self.model),
        }
        out = await self.graph.ainvoke(state)
        return ReviewResult(
            all_findings=out.get("all_findings", []),
            bug_findings=out.get("bug_findings", []),
            security_findings=out.get("security_findings", []),
            test_findings=out.get("test_findings", []),
            telemetry=out.get("telemetry", ReviewTelemetry(model=self.model)),
        )


async def review_pr(
    parsed: ParsedDiff,
    pr_context: PRContext,
    static_findings: list[Finding] | None = None,
    *,
    client: Any | None = None,
    settings: Settings | None = None,
) -> ReviewResult:
    """Convenience wrapper: build a reviewer and run every pass once."""
    return await LLMReviewer(client=client, settings=settings).review(
        parsed, pr_context, static_findings
    )
