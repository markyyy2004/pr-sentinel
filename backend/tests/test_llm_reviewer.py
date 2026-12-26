import asyncio
import json
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import ValidationError

from app.config import Settings
from app.models.schemas import Category, Finding, Severity, Source
from app.services.context_builder import build_pr_context
from app.services.diff_parser import parse_diff
from app.services.llm_reviewer import (
    BUG_PASS,
    SECURITY_PASS,
    TEST_PASS,
    LLMReviewer,
    PassTelemetry,
    ReviewTelemetry,
    _compress_ranges,
    build_system_prompt,
    build_user_prompt,
    extract_llm_output,
    merge_telemetry,
    parse_llm_output,
    rate_limit_delay,
    review_pr,
)

SOURCE = '''\
import subprocess


def login(user, cmd):
    """Log a user in."""
    subprocess.call(cmd, shell=True)
    return user.name
'''

DIFF = "diff --git a/app/services/auth.py b/app/services/auth.py\nnew file mode 100644\n"
DIFF += "--- /dev/null\n+++ b/app/services/auth.py\n@@ -0,0 +1,7 @@\n"
DIFF += "".join(f"+{line}\n" for line in SOURCE.splitlines())

PATH = "app/services/auth.py"


# ----------------------------------------------------------------- fakes


def _response(content: str | None, prompt_tokens: int = 100, completion_tokens: int = 20) -> Any:
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
        usage=SimpleNamespace(prompt_tokens=prompt_tokens, completion_tokens=completion_tokens),
    )


Handler = Callable[[str, dict[str, Any]], Awaitable[Any]]


class FakeCompletions:
    def __init__(self, handler: Handler) -> None:
        self.handler = handler
        self.calls: list[dict[str, Any]] = []

    async def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        return await self.handler(pass_name(kwargs), kwargs)


class FakeClient:
    def __init__(self, handler: Handler) -> None:
        self.completions = FakeCompletions(handler)
        self.chat = SimpleNamespace(completions=self.completions)

    def calls_for(self, name: str) -> list[dict[str, Any]]:
        return [c for c in self.completions.calls if pass_name(c) == name]


def pass_name(kwargs: dict[str, Any]) -> str:
    system = kwargs["messages"][0]["content"]
    for spec in (BUG_PASS, SECURITY_PASS, TEST_PASS):
        if f"This is the {spec.name} review pass" in system:
            return spec.name
    raise AssertionError("unknown pass")


def finding_json(**overrides: Any) -> dict[str, Any]:
    base = {
        "file_path": PATH,
        "line_start": 7,
        "line_end": 7,
        "category": "bug",
        "severity": "high",
        "confidence": 0.9,
        "title": "Possible None dereference",
        "explanation": "user may be None.",
        "suggested_fix": "Guard against None.",
        "source": "llm",
    }
    return base | overrides


def payload(*findings: dict[str, Any]) -> str:
    return json.dumps({"findings": list(findings)})


def static_finding(line: int, **overrides: Any) -> Finding:
    data: dict[str, Any] = {
        "file_path": PATH,
        "line_start": line,
        "line_end": line,
        "category": Category.SECURITY,
        "severity": Severity.HIGH,
        "confidence": 1.0,
        "title": "[bandit B602] shell=True",
        "explanation": "subprocess call with shell=True.",
        "suggested_fix": "See bandit docs.",
        "source": Source.STATIC,
    }
    return Finding(**(data | overrides))


@pytest.fixture
def settings() -> Settings:
    return Settings(_env_file=None, llm_model="test-model", llm_api_key="k")


@pytest.fixture
def parsed():
    return parse_diff(DIFF)


@pytest.fixture
def ctx(parsed):
    return build_pr_context(parsed, {PATH: SOURCE})


def empty_handler() -> Handler:
    async def handler(name: str, kwargs: dict[str, Any]) -> Any:
        return _response(payload())

    return handler


# ------------------------------------------------------------ fan-out/in


async def test_passes_run_in_parallel(settings, parsed, ctx) -> None:
    started: list[str] = []
    all_started = asyncio.Event()

    async def handler(name: str, kwargs: dict[str, Any]) -> Any:
        started.append(name)
        if len(started) == 3:
            all_started.set()
        # Deadlocks (-> TimeoutError) unless all three passes are in flight at once.
        await asyncio.wait_for(all_started.wait(), timeout=2)
        return _response(payload())

    client = FakeClient(handler)
    result = await LLMReviewer(client=client, settings=settings).review(parsed, ctx)

    assert sorted(started) == ["bug", "security", "test"]
    assert result.telemetry.errors == {}
    assert sorted(p.name for p in result.telemetry.passes) == ["bug", "security", "test"]
    assert result.all_findings == []


async def test_fan_in_routes_and_merges_findings(settings, parsed, ctx) -> None:
    responses = {
        "bug": payload(finding_json(line_start=7, line_end=7)),
        "security": payload(
            finding_json(
                line_start=6,
                line_end=6,
                category="security",
                severity="critical",
                confidence=0.85,
                title="Command injection via shell=True",
                explanation="cmd is user controlled.",
                suggested_fix="subprocess.call([...], shell=False)",
            ),
            finding_json(line_start=99, line_end=99, category="security"),  # not in diff
        ),
        "test": payload(
            finding_json(
                line_start=4,
                line_end=7,
                category="missing_test",
                severity="medium",
                confidence=0.7,
                title="login() has no tests",
                suggested_fix="def test_login_returns_name():\n    ...",
            ),
            finding_json(line_start=5, category="missing_test", confidence=0.4),  # too unsure
        ),
    }

    async def handler(name: str, kwargs: dict[str, Any]) -> Any:
        return _response(responses[name])

    result = await LLMReviewer(client=FakeClient(handler), settings=settings).review(
        parsed, ctx, static_findings=[static_finding(6)]
    )

    assert [f.line_start for f in result.bug_findings] == [7]
    assert [f.line_start for f in result.security_findings] == [6, 99]
    assert len(result.test_findings) == 2
    assert all(
        f.source is Source.LLM
        for f in [*result.bug_findings, *result.security_findings, *result.test_findings]
    )

    final = {(f.line_start, f.category): f for f in result.all_findings}
    assert set(final) == {
        (6, Category.SECURITY),
        (7, Category.BUG),
        (4, Category.MISSING_TEST),
    }
    hybrid = final[(6, Category.SECURITY)]
    assert hybrid.source is Source.HYBRID
    assert hybrid.severity is Severity.CRITICAL
    assert hybrid.confidence == 1.0
    assert "Corroborated by static analysis" in hybrid.explanation
    assert hybrid.suggested_fix == "subprocess.call([...], shell=False)"
    # Sorted: critical first.
    assert result.all_findings[0] is hybrid or result.all_findings[0] == hybrid
    assert result.telemetry.get_pass("security").findings == 2


async def test_static_findings_survive_when_llm_finds_nothing(settings, parsed, ctx) -> None:
    result = await LLMReviewer(client=FakeClient(empty_handler()), settings=settings).review(
        parsed, ctx, static_findings=[static_finding(6)]
    )
    assert [(f.line_start, f.source) for f in result.all_findings] == [(6, Source.STATIC)]


async def test_findings_capped_at_max_per_pr(parsed, ctx) -> None:
    settings = Settings(_env_file=None, llm_model="m", max_findings_per_pr=2)
    many = [
        finding_json(line_start=n, line_end=n, category=cat, confidence=0.7 + n / 100)
        for n, cat in [(1, "bug"), (3, "maintainability"), (5, "bug"), (7, "maintainability")]
    ]

    async def handler(name: str, kwargs: dict[str, Any]) -> Any:
        return _response(payload(*many) if name == "bug" else payload())

    result = await LLMReviewer(client=FakeClient(handler), settings=settings).review(parsed, ctx)
    assert [f.line_start for f in result.all_findings] == [7, 5]


# --------------------------------------------------- validation and retries


async def test_malformed_json_is_retried_then_succeeds(settings, parsed, ctx) -> None:
    attempts: dict[str, int] = {}

    async def handler(name: str, kwargs: dict[str, Any]) -> Any:
        attempts[name] = attempts.get(name, 0) + 1
        if name == "bug" and attempts[name] == 1:
            return _response("Sure! Here are the findings: {not json", 100, 20)
        return _response(payload(finding_json()) if name == "bug" else payload(), 100, 20)

    client = FakeClient(handler)
    result = await LLMReviewer(client=client, settings=settings).review(parsed, ctx)

    bug = result.telemetry.get_pass("bug")
    assert bug.attempts == 2 and bug.error is None
    assert (bug.input_tokens, bug.output_tokens) == (200, 40)
    assert [f.line_start for f in result.bug_findings] == [7]

    retry_messages = client.calls_for("bug")[1]["messages"]
    assert retry_messages[-2] == {
        "role": "assistant",
        "content": "Sure! Here are the findings: {not json",
    }
    assert "rejected by strict schema validation" in retry_messages[-1]["content"]


async def test_persistently_invalid_output_falls_back_to_empty(settings, parsed, ctx) -> None:
    async def handler(name: str, kwargs: dict[str, Any]) -> Any:
        if name == "security":
            return _response(payload(finding_json(unexpected="extra key")))
        return _response(payload(finding_json()) if name == "bug" else payload())

    result = await LLMReviewer(client=FakeClient(handler), settings=settings, max_retries=2).review(
        parsed, ctx
    )

    sec = result.telemetry.get_pass("security")
    assert sec.attempts == 3
    assert sec.error is not None and sec.error.startswith("ValidationError")
    assert "unexpected" in sec.error
    assert result.security_findings == []
    # Other passes are unaffected.
    assert [f.line_start for f in result.bug_findings] == [7]
    assert result.telemetry.errors == {"security": sec.error}


async def test_client_exception_is_recorded_not_raised(settings, parsed, ctx) -> None:
    async def handler(name: str, kwargs: dict[str, Any]) -> Any:
        if name == "test":
            raise ConnectionError("provider unreachable")
        return _response(payload())

    result = await LLMReviewer(client=FakeClient(handler), settings=settings).review(parsed, ctx)
    assert result.telemetry.errors == {"test": "ConnectionError: provider unreachable"}
    assert result.telemetry.get_pass("test").latency_ms >= 0


async def test_model_claimed_source_is_normalised_to_llm(settings, parsed, ctx) -> None:
    async def handler(name: str, kwargs: dict[str, Any]) -> Any:
        return _response(payload(finding_json(source="static")) if name == "bug" else payload())

    result = await LLMReviewer(client=FakeClient(handler), settings=settings).review(parsed, ctx)
    assert result.bug_findings[0].source is Source.LLM


def test_parse_llm_output_accepts_valid_and_fenced_json() -> None:
    raw = payload(finding_json(confidence=1))  # JSON int is fine for a float field
    assert parse_llm_output(raw).findings[0].line_start == 7
    fenced = f"```json\n{raw}\n```"
    assert parse_llm_output(fenced).findings[0].category is Category.BUG
    assert parse_llm_output('{"findings": []}').findings == []


@pytest.mark.parametrize(
    "content",
    [
        payload(finding_json(line_start="7")),  # strict: no str -> int coercion
        payload(finding_json(severity="urgent")),  # not an enum value
        payload(finding_json(confidence=1.5)),  # out of range
        payload(finding_json(line_start=9, line_end=8)),  # inverted range
        payload(finding_json(extra="nope")),  # extra="forbid"
        json.dumps({"findings": [], "summary": "x"}),
        json.dumps([finding_json()]),  # bare list, not the wrapper object
        "Here you go: " + payload(),  # prose around JSON
    ],
)
def test_parse_llm_output_is_strict(content: str) -> None:
    with pytest.raises(ValidationError):
        parse_llm_output(content)


@pytest.mark.parametrize("content", [None, "", "   "])
def test_parse_llm_output_rejects_empty(content: str | None) -> None:
    with pytest.raises(ValueError):
        parse_llm_output(content)


# ---------------------------------------------------------------- telemetry


async def test_telemetry_aggregates_tokens_and_model(settings, parsed, ctx) -> None:
    tokens = {"bug": (300, 50), "security": (200, 25), "test": (100, 5)}

    async def handler(name: str, kwargs: dict[str, Any]) -> Any:
        return _response(payload(), *tokens[name])

    result = await LLMReviewer(client=FakeClient(handler), settings=settings).review(parsed, ctx)
    t = result.telemetry
    assert t.model == "test-model"
    assert (t.input_tokens, t.output_tokens) == (600, 80)
    for name, (inp, out) in tokens.items():
        p = t.get_pass(name)
        assert (p.input_tokens, p.output_tokens, p.attempts) == (inp, out, 1)
        assert p.latency_ms >= 0
    dumped = t.model_dump()
    assert dumped["input_tokens"] == 600 and dumped["errors"] == {}


def test_merge_telemetry_reducer() -> None:
    a = ReviewTelemetry(model="m", passes=[PassTelemetry(name="bug", input_tokens=5)])
    b = ReviewTelemetry(passes=[PassTelemetry(name="test", output_tokens=7, error="boom")])
    merged = merge_telemetry(a, b)
    assert merged.model == "m"
    assert [p.name for p in merged.passes] == ["bug", "test"]
    assert (merged.input_tokens, merged.output_tokens) == (5, 7)
    assert merged.errors == {"test": "boom"}
    assert merge_telemetry(None, b) is b
    assert merge_telemetry(a, None) is a


def test_usage_missing_counts_as_zero() -> None:
    from app.services.llm_reviewer import _usage

    assert _usage(SimpleNamespace(usage=None)) == (0, 0)


# ---------------------------------------------------------------- prompts


def test_user_prompt_has_numbered_hunks_valid_lines_and_ast_context(parsed, ctx) -> None:
    prompt = build_user_prompt(BUG_PASS, parsed, ctx)
    assert f"### File: {PATH} (added, python)" in prompt
    assert "Valid lines: L1-L7" in prompt
    assert "L6: +     subprocess.call(cmd, shell=True)" in prompt
    assert "Enclosing scopes:" in prompt
    assert "function `login` (L4-L7): def login(user, cmd):" in prompt
    assert 'docstring: "Log a user in."' in prompt
    assert "COVERAGE" not in prompt


def test_test_pass_prompt_includes_coverage(parsed, ctx) -> None:
    prompt = build_user_prompt(TEST_PASS, parsed, ctx)
    assert f"Untested source files: {PATH}" in prompt
    assert "Coverage: UNTESTED" in prompt


def test_prompt_falls_back_to_line_window_without_source(parsed) -> None:
    prompt = build_user_prompt(SECURITY_PASS, parsed, build_pr_context(parsed))
    assert "Surrounding lines (new file):" in prompt


def test_prompt_respects_char_budget(parsed, ctx) -> None:
    diff = DIFF + DIFF.replace(PATH, "app/services/other.py")
    two = parse_diff(diff)
    prompt = build_user_prompt(BUG_PASS, two, build_pr_context(two), char_budget=200)
    assert "app/services/other.py" not in prompt
    assert "1 more file(s) omitted" in prompt


def test_system_prompt_demands_grounding_and_schema() -> None:
    system = build_system_prompt(SECURITY_PASS)
    assert "This is the security review pass" in system
    assert "Only comment on lines shown as `L<num>`" in system
    assert '"additionalProperties":false' in system
    assert "path traversal" in system
    assert "pytest" in build_system_prompt(TEST_PASS)


def test_compress_ranges() -> None:
    assert _compress_ranges({1, 2, 3, 7, 9, 10}) == "L1-L3, L7, L9-L10"
    assert _compress_ranges(set()) == "(none)"


async def test_requests_use_configured_model_and_json_mode(settings, parsed, ctx) -> None:
    client = FakeClient(empty_handler())
    await LLMReviewer(client=client, settings=settings).review(parsed, ctx)
    assert len(client.completions.calls) == 3
    for call in client.completions.calls:
        assert call["model"] == "test-model"
        assert call["response_format"] == {"type": "json_object"}
        assert call["temperature"] == 0.0


# ---------------------------------------------------------- configuration


async def test_missing_model_skips_calls_and_reports_error(parsed, ctx) -> None:
    client = FakeClient(empty_handler())
    reviewer = LLMReviewer(client=client, settings=Settings(_env_file=None, llm_model=""))
    result = await reviewer.review(parsed, ctx)
    assert client.completions.calls == []
    assert set(result.telemetry.errors) == {"bug", "security", "test"}


async def test_empty_diff_makes_no_calls(settings) -> None:
    client = FakeClient(empty_handler())
    empty = parse_diff("")
    result = await review_pr(empty, build_pr_context(empty), client=client, settings=settings)
    assert client.completions.calls == []
    assert result.all_findings == [] and result.telemetry.errors == {}


def test_default_client_built_from_settings() -> None:
    settings = Settings(
        _env_file=None, llm_base_url="http://localhost:11434/v1", llm_model="llama3"
    )
    client = LLMReviewer(settings=settings).client
    assert str(client.base_url).startswith("http://localhost:11434/v1")
    assert client.api_key == "not-needed"


# ------------------------------------------- provider json_object rejection


def _json_bad_request() -> Exception:
    import httpx
    import openai

    request = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    body = {
        "error": {
            "message": "Failed to generate JSON. Please adjust your prompt.",
            "type": "invalid_request_error",
            "code": "json_validate_failed",
        }
    }
    return openai.BadRequestError(
        "Error code: 400 - Failed to generate JSON",
        response=httpx.Response(400, request=request, json=body),
        body=body["error"],
    )


async def test_json_mode_bad_request_retries_without_response_format(settings, parsed, ctx) -> None:
    async def handler(name: str, kwargs: dict[str, Any]) -> Any:
        if name == "test":
            if "response_format" in kwargs:
                raise _json_bad_request()
            # Without json mode the model may wrap the object in prose or fences.
            fix = "def test_login_returns_name():\n    assert login(user, 'ls') == 'bob'"
            body = payload(finding_json(category="missing_test", suggested_fix=fix))
            return _response(f"Here is the review:\n```json\n{body}\n```")
        return _response(payload())

    client = FakeClient(handler)
    result = await LLMReviewer(client=client, settings=settings).review(parsed, ctx)

    test = result.telemetry.get_pass("test")
    assert test.error is None and test.attempts == 2
    calls = client.calls_for("test")
    assert calls[0]["response_format"] == {"type": "json_object"}
    assert "response_format" not in calls[1]
    assert [f.category for f in result.test_findings] == [Category.MISSING_TEST]
    # Other passes keep json mode and made a single call each.
    assert len(client.calls_for("bug")) == 1 and len(client.calls_for("security")) == 1


async def test_json_mode_bad_request_fallback_still_validates_strictly(
    settings, parsed, ctx
) -> None:
    async def handler(name: str, kwargs: dict[str, Any]) -> Any:
        if name == "test" and "response_format" in kwargs:
            raise _json_bad_request()
        if name == "test":
            return _response("Findings: " + payload(finding_json(unexpected="x")))
        return _response(payload())

    client = FakeClient(handler)
    result = await LLMReviewer(client=client, settings=settings).review(parsed, ctx)
    test = result.telemetry.get_pass("test")
    # 1 rejected json-mode call + 2 plain-mode calls (initial + schema correction).
    assert test.attempts == 3
    assert test.error is not None and "unexpected" in test.error
    assert all("response_format" not in c for c in client.calls_for("test")[1:])
    assert result.test_findings == []


async def test_json_mode_bad_request_twice_records_error(settings, parsed, ctx) -> None:
    async def handler(name: str, kwargs: dict[str, Any]) -> Any:
        if name == "test":
            raise _json_bad_request()
        return _response(payload(finding_json()) if name == "bug" else payload())

    client = FakeClient(handler)
    result = await LLMReviewer(client=client, settings=settings).review(parsed, ctx)

    test = result.telemetry.get_pass("test")
    assert test.attempts == 2
    assert len(client.calls_for("test")) == 2
    assert test.error is not None and test.error.startswith("BadRequestError")
    assert result.test_findings == []
    assert result.telemetry.errors == {"test": test.error}
    assert [f.line_start for f in result.bug_findings] == [7]


async def test_unrelated_bad_request_is_not_retried(settings, parsed, ctx) -> None:
    import httpx
    import openai

    async def handler(name: str, kwargs: dict[str, Any]) -> Any:
        if name == "bug":
            request = httpx.Request("POST", "https://example.invalid/v1/chat/completions")
            raise openai.BadRequestError(
                "Error code: 400 - model not found",
                response=httpx.Response(400, request=request),
                body={"message": "model not found", "code": "model_not_found"},
            )
        return _response(payload())

    client = FakeClient(handler)
    result = await LLMReviewer(client=client, settings=settings).review(parsed, ctx)
    assert len(client.calls_for("bug")) == 1
    assert result.telemetry.get_pass("bug").error.startswith("BadRequestError")


def test_extract_llm_output_handles_prose_but_stays_strict() -> None:
    assert extract_llm_output("Sure:\n" + payload(finding_json()) + "\nDone.").findings
    with pytest.raises(ValidationError):
        extract_llm_output("x " + payload(finding_json(unexpected=1)))
    with pytest.raises(ValueError):
        extract_llm_output("no json here")
    with pytest.raises(ValueError):
        extract_llm_output("  ")


async def test_max_tokens_floor_and_default(settings, parsed, ctx) -> None:
    client = FakeClient(empty_handler())
    await LLMReviewer(client=client, settings=settings).review(parsed, ctx)
    assert all("max_tokens" not in c for c in client.completions.calls)

    client = FakeClient(empty_handler())
    await LLMReviewer(client=client, settings=settings, max_tokens=512).review(parsed, ctx)
    assert {c["max_tokens"] for c in client.completions.calls} == {2048}

    assert LLMReviewer(client=client, settings=settings, max_tokens=8000).max_tokens == 8000


def test_prompts_split_security_from_bugs_and_bound_test_snippets() -> None:
    bug = build_system_prompt(BUG_PASS)
    assert "Do NOT report security vulnerabilities" in bug
    for term in ("SQL/command injection", "hardcoded secrets", "SSRF", "path traversal"):
        assert term in bug
    assert "dedicated security reviewer" in bug
    test = build_system_prompt(TEST_PASS)
    assert "5-12 lines" in test and "valid JSON" in test


# ----------------------------------------------------------- rate limits


def _rate_limit(message: str = "Rate limit reached", headers: dict[str, str] | None = None) -> Any:
    import httpx
    import openai

    request = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    body = {"message": message, "type": "tokens", "code": "rate_limit_exceeded"}
    return openai.RateLimitError(
        f"Error code: 429 - {message}",
        response=httpx.Response(429, request=request, headers=headers or {}, json=body),
        body=body,
    )


class RecordingSleep:
    def __init__(self) -> None:
        self.delays: list[float] = []

    async def __call__(self, seconds: float) -> None:
        self.delays.append(seconds)


GROQ_TPM_MESSAGE = (
    "Rate limit reached for model `llama-3.3-70b-versatile` on tokens per minute (TPM): "
    "Limit 8000, Used 7420, Requested 2410. Please try again in 13.65s."
)


def test_rate_limit_delay_prefers_retry_after_header() -> None:
    exc = _rate_limit(GROQ_TPM_MESSAGE, headers={"retry-after": "3"})
    assert rate_limit_delay(exc, 0) == pytest.approx(3.5)


def test_rate_limit_delay_parses_retry_after_http_date() -> None:
    from email.utils import format_datetime

    when = datetime.now(UTC) + timedelta(seconds=10)
    exc = _rate_limit(headers={"retry-after": format_datetime(when, usegmt=True)})
    assert 8.0 <= rate_limit_delay(exc, 0) <= 10.5


@pytest.mark.parametrize(
    ("message", "expected"),
    [
        (GROQ_TPM_MESSAGE, 14.15),
        ("Please try again in 450ms.", 0.95),
        ("Please try again in 1m2.5s.", 60.0),  # 62.5s + buffer, capped at 60s
    ],
)
def test_rate_limit_delay_parses_groq_try_again_hint(message: str, expected: float) -> None:
    assert rate_limit_delay(_rate_limit(message), 0) == pytest.approx(expected)


def test_rate_limit_delay_falls_back_to_exponential_backoff() -> None:
    exc = _rate_limit("slow down")
    assert [rate_limit_delay(exc, n) for n in range(4)] == [1.5, 2.5, 4.5, 8.5]
    assert rate_limit_delay(exc, 10) == 60.0


async def test_rate_limit_is_retried_after_waiting(settings, parsed, ctx) -> None:
    failures = {"bug": 2}

    async def handler(name: str, kwargs: dict[str, Any]) -> Any:
        if failures.get(name, 0) > 0:
            failures[name] -= 1
            raise _rate_limit(GROQ_TPM_MESSAGE)
        return _response(payload(finding_json()) if name == "bug" else payload())

    client = FakeClient(handler)
    sleep = RecordingSleep()
    reviewer = LLMReviewer(client=client, settings=settings, max_retries=0, sleep_fn=sleep)
    result = await reviewer.review(parsed, ctx)

    bug = result.telemetry.get_pass("bug")
    assert bug.error is None and bug.findings == 1
    assert bug.rate_limit_retries == 2
    # 429s do not consume the JSON-validation budget (max_retries=0 still succeeded).
    assert bug.attempts == 1
    assert len(client.calls_for("bug")) == 3
    assert sleep.delays == [pytest.approx(14.15)] * 2
    assert result.telemetry.get_pass("security").rate_limit_retries == 0


async def test_rate_limit_exhaustion_records_error(settings, parsed, ctx) -> None:
    async def handler(name: str, kwargs: dict[str, Any]) -> Any:
        if name == "security":
            raise _rate_limit("slow down")
        return _response(payload())

    client = FakeClient(handler)
    sleep = RecordingSleep()
    result = await LLMReviewer(client=client, settings=settings, sleep_fn=sleep).review(parsed, ctx)

    sec = result.telemetry.get_pass("security")
    assert sec.error is not None and sec.error.startswith("RateLimitError")
    assert sec.rate_limit_retries == 4
    assert len(client.calls_for("security")) == 5  # first try + 4 retries
    assert sleep.delays == [1.5, 2.5, 4.5, 8.5]
    assert result.telemetry.get_pass("bug").error is None


async def test_rate_limit_retries_are_configurable(settings, parsed, ctx) -> None:
    async def handler(name: str, kwargs: dict[str, Any]) -> Any:
        raise _rate_limit("slow down")

    client = FakeClient(handler)
    reviewer = LLMReviewer(
        client=client, settings=settings, rate_limit_retries=0, sleep_fn=RecordingSleep()
    )
    result = await reviewer.review(parsed, ctx)
    assert len(client.completions.calls) == 3
    assert all(p.error.startswith("RateLimitError") for p in result.telemetry.passes)
