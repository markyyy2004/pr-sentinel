from __future__ import annotations

import json
from typing import Any

import httpx
import pytest
from httpx import ASGITransport, AsyncClient

from app.config import Settings
from app.main import create_app
from app.models.schemas import Finding, Verdict
from app.services.diff_parser import parse_diff
from app.services.github_client import (
    DIFF_MEDIA_TYPE,
    MAX_SOURCE_FILE_BYTES,
    GitHubAuthError,
    GitHubClient,
    GitHubError,
    GitHubNotFoundError,
    GitHubRateLimitError,
    build_inline_comment,
    compute_webhook_signature,
    extract_suggestion_code,
    format_review_payload,
    format_summary_markdown,
    parse_pr_url,
    verify_webhook_signature,
)
from tests.fakes import DIFF, PATH, SOURCE, FakeLLMClient, finding_json
from tests.github_fakes import BASE_SHA, HEAD_SHA, NUMBER, OWNER, PR_URL, REPO, FakeGitHubAPI

# A modified file with two hunks: new-side lines 1-5 and 11-14.
MOD_PATH = "pkg/mod.py"
MOD_DIFF = (
    f"diff --git a/{MOD_PATH} b/{MOD_PATH}\n"
    f"--- a/{MOD_PATH}\n+++ b/{MOD_PATH}\n"
    "@@ -1,4 +1,5 @@\n"
    " import os\n"
    "+import subprocess\n"
    " \n"
    " \n"
    " def run(cmd):\n"
    "@@ -10,3 +11,4 @@ def run(cmd):\n"
    "     x = 1\n"
    "-    return x\n"
    "+    y = os.system(cmd)\n"
    "+    return y\n"
    " # end\n"
)
MOD = parse_diff(MOD_DIFF)


def finding(**overrides: Any) -> Finding:
    base = finding_json(file_path=MOD_PATH, line_start=12, line_end=12)
    # Strict model: enum strings are only accepted through the JSON path.
    return Finding.model_validate_json(json.dumps(base | overrides))


# ------------------------------------------------------------------ parse_pr_url


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("https://github.com/acme/app/pull/42", ("acme", "app", 42)),
        ("http://github.com/acme/app/pull/42", ("acme", "app", 42)),
        ("https://www.github.com/acme/app/pull/42/", ("acme", "app", 42)),
        ("https://github.com/acme/app/pull/42/files", ("acme", "app", 42)),
        ("https://github.com/acme/app/pull/42/commits", ("acme", "app", 42)),
        ("https://github.com/acme/app/pull/42?w=1#discussion_r1", ("acme", "app", 42)),
        ("  https://github.com/my-org/my.repo_v2/pull/7  ", ("my-org", "my.repo_v2", 7)),
    ],
)
def test_parse_pr_url_valid(url, expected):
    assert parse_pr_url(url) == expected


@pytest.mark.parametrize(
    "url",
    [
        "",
        "   ",
        "not a url",
        "https://github.com/acme/app",
        "https://github.com/acme/app/pulls/42",
        "https://github.com/acme/app/issues/42",
        "https://github.com/acme/app/pull/",
        "https://github.com/acme/app/pull/abc",
        "https://github.com/acme/app/pull/0",
        "https://github.com/acme/app/pull/42/extra/segments",
        "https://gitlab.com/acme/app/pull/42",
        "https://github.com.evil.com/acme/app/pull/42",
        "https://evil.com/github.com/acme/app/pull/42",
        "ftp://github.com/acme/app/pull/42",
        "https://github.com/-acme/app/pull/42",
        "https://github.com/acme/../pull/42",
        "https://github.com/acme/app.git/pull/42",
    ],
)
def test_parse_pr_url_invalid(url):
    with pytest.raises(ValueError, match="(?i)invalid|non-empty"):
        parse_pr_url(url)


# ------------------------------------------------------------- webhook signature

PAYLOAD = b'{"action":"opened","number":1}'
SECRET = "s3cret"  # noqa: S105 - test fixture


def test_signature_valid():
    sig = compute_webhook_signature(PAYLOAD, SECRET)
    assert sig.startswith("sha256=") and len(sig) == 7 + 64
    assert verify_webhook_signature(PAYLOAD, sig, SECRET)


def test_signature_accepts_uppercase_hex():
    sig = compute_webhook_signature(PAYLOAD, SECRET)
    assert verify_webhook_signature(PAYLOAD, "sha256=" + sig[7:].upper(), SECRET)


def test_signature_tampered_payload():
    sig = compute_webhook_signature(PAYLOAD, SECRET)
    assert not verify_webhook_signature(PAYLOAD + b" ", sig, SECRET)


def test_signature_wrong_secret():
    sig = compute_webhook_signature(PAYLOAD, "other")
    assert not verify_webhook_signature(PAYLOAD, sig, SECRET)


@pytest.mark.parametrize("header", [None, "", "   "])
def test_signature_missing(header):
    assert not verify_webhook_signature(PAYLOAD, header, SECRET)


@pytest.mark.parametrize(
    "transform",
    [
        lambda s: s[7:],  # no prefix
        lambda s: "sha1=" + s[7:],  # wrong algorithm prefix
        lambda s: "SHA256=" + s[7:],
        lambda s: s[:-1],  # too short
        lambda s: s + "0",  # too long
        lambda s: s[:-1] + "z",  # not hex
        lambda s: "sha256=",
    ],
)
def test_signature_malformed(transform):
    sig = compute_webhook_signature(PAYLOAD, SECRET)
    assert not verify_webhook_signature(PAYLOAD, transform(sig), SECRET)


def test_signature_empty_secret_rejected():
    # Even a header computed with the empty key must not pass.
    sig = compute_webhook_signature(PAYLOAD, "")
    assert not verify_webhook_signature(PAYLOAD, sig, "")


# -------------------------------------------------------------- inline comments


def test_single_line_comment():
    comment = build_inline_comment(finding(), MOD)
    assert comment is not None
    assert comment["path"] == MOD_PATH
    assert comment["line"] == 12
    assert comment["side"] == "RIGHT"
    assert "start_line" not in comment
    body = comment["body"]
    assert "🟠 High" in body and "`bug`" in body and "LLM" in body and "0.90" in body
    assert "**Possible None dereference**" in body
    assert "user may be None." in body
    # Prose fix -> plain text, never a suggestion block.
    assert "```suggestion" not in body
    assert "**Suggested fix:** Guard against None." in body


def test_multi_line_comment_with_suggestion_and_reindent():
    f = finding(
        line_start=12,
        line_end=13,
        suggested_fix="y = subprocess.run(shlex.split(cmd), check=True)\nreturn y.returncode",
    )
    comment = build_inline_comment(f, MOD)
    assert comment is not None
    assert comment["start_line"] == 12 and comment["line"] == 13
    assert comment["side"] == comment["start_side"] == "RIGHT"
    # Indentation of the replaced line (4 spaces) is restored.
    assert (
        "```suggestion\n"
        "    y = subprocess.run(shlex.split(cmd), check=True)\n"
        "    return y.returncode\n"
        "```"
    ) in comment["body"]
    assert "**Suggested fix:**" not in comment["body"]


def test_fenced_suggestion_block():
    f = finding(suggested_fix="```python\n    y = os.system(shlex.quote(cmd))\n```")
    comment = build_inline_comment(f, MOD)
    assert comment is not None
    assert "```suggestion\n    y = os.system(shlex.quote(cmd))\n```" in comment["body"]


@pytest.mark.parametrize(
    "fix",
    [
        "Guard against None.",
        "Remove",
        "Use `subprocess.run` with a list:\n```python\nsubprocess.run([cmd])\n```",
        "",
        "```python\ndef broken(:\n```",
        "    y = os.system(cmd)",  # identical to the original line: no-op
    ],
)
def test_no_suggestion_for_prose_or_noop(fix):
    comment = build_inline_comment(finding(suggested_fix=fix), MOD)
    assert comment is not None
    assert "```suggestion" not in comment["body"]


def test_extract_suggestion_non_python_needs_fence():
    assert extract_suggestion_code("x = 1", "README.md") is None
    assert extract_suggestion_code("```\nnew text\n```", "README.md") == "new text"
    assert extract_suggestion_code("x = 1", "a.py") == "x = 1"


@pytest.mark.parametrize(
    ("overrides", "why"),
    [
        ({"line_start": 8, "line_end": 8}, "between hunks"),
        ({"line_start": 40, "line_end": 41}, "after the diff"),
        ({"file_path": "other.py"}, "file not in diff"),
    ],
)
def test_out_of_diff_findings_are_dropped(overrides, why):
    assert build_inline_comment(finding(**overrides), MOD) is None, why


def test_range_spanning_hunks_falls_back_to_single_line_without_suggestion():
    f = finding(line_start=5, line_end=12, suggested_fix="x = 2")
    comment = build_inline_comment(f, MOD)
    assert comment is not None
    assert comment["line"] == 5 and "start_line" not in comment
    assert "```suggestion" not in comment["body"]


def test_range_partially_outside_diff_anchors_on_valid_end():
    comment = build_inline_comment(finding(line_start=9, line_end=11), MOD)
    assert comment is not None
    assert comment["line"] == 11 and "start_line" not in comment


def test_comment_lines_always_in_valid_new_lines():
    file = MOD.get_file(MOD_PATH)
    assert file is not None
    for start in range(1, 20):
        for end in range(start, 20):
            c = build_inline_comment(finding(line_start=start, line_end=end), MOD)
            if c is None:
                continue
            assert file.is_valid_line(c["line"])
            if "start_line" in c:
                assert all(file.is_valid_line(n) for n in range(c["start_line"], c["line"] + 1))


def test_format_review_payload():
    findings = [
        finding(severity="critical", category="security", source="hybrid", confidence=0.95),
        finding(line_start=2, line_end=2, severity="low", category="maintainability"),
        finding(line_start=8, line_end=8),  # out of diff
    ]
    summary = format_summary_markdown(Verdict.REQUEST_CHANGES, findings)
    payload = format_review_payload(HEAD_SHA, Verdict.REQUEST_CHANGES, findings, MOD, summary)

    assert set(payload) == {"commit_id", "event", "body", "comments"}
    assert payload["commit_id"] == HEAD_SHA
    assert payload["event"] == "REQUEST_CHANGES"
    assert payload["body"] == summary
    assert [c["line"] for c in payload["comments"]] == [12, 2]
    assert "🔴 Critical" in payload["comments"][0]["body"]
    assert "static + LLM" in payload["comments"][0]["body"]
    json.dumps(payload)  # serializable


def test_summary_markdown():
    assert "No issues found" in format_summary_markdown(Verdict.APPROVE, [])
    md = format_summary_markdown(
        Verdict.COMMENT, [finding(severity="medium"), finding(severity="low")]
    )
    assert "Comment" in md and "2 findings (1 medium, 1 low)" in md


# ------------------------------------------------------------------ GitHubClient


async def test_fetch_pr_bundle():
    api = FakeGitHubAPI()
    async with api.client() as gh:
        bundle = await gh.fetch_pr_bundle(OWNER, REPO, NUMBER)

    assert bundle.title == "Add login"
    assert bundle.head_sha == HEAD_SHA and bundle.base_sha == BASE_SHA
    assert bundle.html_url == PR_URL
    assert bundle.repo_full_name == f"{OWNER}/{REPO}"
    assert bundle.raw_diff == DIFF
    assert bundle.source_files == {PATH: SOURCE}

    accepts = {r.headers["accept"] for r in api.requests_to(r"/pulls/42$")}
    assert DIFF_MEDIA_TYPE in accepts
    (content_req,) = api.requests_to("/contents/")
    assert content_req.url.params["ref"] == HEAD_SHA
    for r in api.requests:
        assert r.headers["authorization"] == "Bearer test-token"
        assert r.headers["x-github-api-version"] == "2022-11-28"
        assert r.headers["user-agent"]


async def test_fetch_pr_bundle_without_token_is_anonymous():
    api = FakeGitHubAPI()
    async with api.client(token=None) as gh:
        assert not gh.has_token
        await gh.fetch_pr_bundle(OWNER, REPO, NUMBER)
    assert all("authorization" not in r.headers for r in api.requests)


async def test_fetch_pr_bundle_skips_large_failed_and_non_python_files():
    files = ["big.py", "broken.py", "missing.py", "ok.py", "notes.md", "gone.py"]
    diff = "".join(
        f"diff --git a/{p} b/{p}\n--- a/{p}\n+++ b/{p}\n@@ -1 +1 @@\n-a\n+b\n" for p in files[:-1]
    ) + (
        "diff --git a/gone.py b/gone.py\ndeleted file mode 100644\n"
        "--- a/gone.py\n+++ /dev/null\n@@ -1 +0,0 @@\n-a\n"
    )
    api = FakeGitHubAPI(
        diff=diff,
        files={"big.py": b"x" * (MAX_SOURCE_FILE_BYTES + 1), "ok.py": "b\n", "notes.md": "b"},
        broken_files={"broken.py"},
    )
    async with api.client() as gh:
        bundle = await gh.fetch_pr_bundle(OWNER, REPO, NUMBER)

    assert bundle.source_files == {"ok.py": "b\n"}
    assert bundle.skipped_source_files == {
        "big.py": "too_large",
        "broken.py": "fetch_error",
        "missing.py": "fetch_error",
    }
    fetched = {r.url.path.rsplit("/", 1)[-1] for r in api.requests_to("/contents/")}
    assert fetched == {"big.py", "broken.py", "missing.py", "ok.py"}


async def test_fetch_pr_bundle_include_source_false():
    api = FakeGitHubAPI()
    async with api.client() as gh:
        bundle = await gh.fetch_pr_bundle(OWNER, REPO, NUMBER, include_source=False)
    assert bundle.source_files == {}
    assert api.requests_to("/contents/") == []


@pytest.mark.parametrize(
    ("code", "headers", "error"),
    [
        (404, {}, GitHubNotFoundError),
        (
            403,
            {"x-ratelimit-remaining": "0", "x-ratelimit-reset": "1700000000"},
            GitHubRateLimitError,
        ),
        (429, {}, GitHubRateLimitError),
        (401, {}, GitHubAuthError),
        (500, {}, GitHubError),
    ],
)
async def test_fetch_pr_bundle_errors(code, headers, error):
    api = FakeGitHubAPI(pr_status=code, pr_headers=headers)
    async with api.client() as gh:
        with pytest.raises(error) as exc_info:
            await gh.fetch_pr_bundle(OWNER, REPO, NUMBER)
    assert exc_info.value.status_code == code


async def test_network_error_is_github_error():
    def boom(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("unreachable", request=request)

    gh = GitHubClient("t", http=httpx.AsyncClient(transport=httpx.MockTransport(boom)))
    with pytest.raises(GitHubError, match="request failed"):
        await gh.fetch_pr_bundle(OWNER, REPO, NUMBER)


async def test_post_pr_review():
    api = FakeGitHubAPI()
    payload = format_review_payload(HEAD_SHA, Verdict.COMMENT, [finding()], MOD, "summary")
    async with api.client() as gh:
        posted = await gh.post_pr_review(OWNER, REPO, NUMBER, payload)

    (request,) = api.requests
    assert request.method == "POST"
    assert request.url.path == f"/repos/{OWNER}/{REPO}/pulls/{NUMBER}/reviews"
    assert api.posted_reviews == [payload]
    assert posted.review_id > 2**31  # GitHub ids exceed 32-bit
    assert posted.html_url and posted.event == "COMMENT" and posted.comment_count == 1


async def test_post_pr_review_requires_token():
    api = FakeGitHubAPI()
    async with api.client(token=None) as gh:
        with pytest.raises(GitHubAuthError, match="GITHUB_TOKEN"):
            await gh.post_pr_review(OWNER, REPO, NUMBER, {"event": "COMMENT"})
    assert api.requests == []


async def test_post_pr_review_downgrades_rejected_event_to_comment():
    api = FakeGitHubAPI(review_statuses=[422, 200])
    payload = format_review_payload(HEAD_SHA, Verdict.REQUEST_CHANGES, [], MOD, "s")
    async with api.client() as gh:
        posted = await gh.post_pr_review(OWNER, REPO, NUMBER, payload)
    assert posted.event == "COMMENT"
    assert [json.loads(r.content)["event"] for r in api.requests] == [
        "REQUEST_CHANGES",
        "COMMENT",
    ]
    assert payload["event"] == "REQUEST_CHANGES"  # caller's payload untouched


async def test_post_pr_review_comment_422_is_raised():
    api = FakeGitHubAPI(review_statuses=[422])
    async with api.client() as gh:
        with pytest.raises(GitHubError):
            await gh.post_pr_review(OWNER, REPO, NUMBER, {"event": "COMMENT", "comments": []})
    assert len(api.requests) == 1


async def test_injected_http_client_is_not_closed():
    http = httpx.AsyncClient(transport=httpx.MockTransport(FakeGitHubAPI().handler))
    async with GitHubClient("t", http=http):
        pass
    assert not http.is_closed
    await http.aclose()


# ---------------------------------------------- POST /api/reviews/analyze (pr_url)


@pytest.fixture
async def api_with_github(tmp_path):
    github = FakeGitHubAPI()
    llm = FakeLLMClient(
        {
            "bug": [finding_json()],
            "security": [
                finding_json(
                    line_start=6,
                    line_end=6,
                    category="security",
                    severity="critical",
                    confidence=0.95,
                    title="Command injection via shell=True",
                )
            ],
        }
    )
    settings = Settings(
        _env_file=None,
        llm_model="test-model",
        llm_api_key="k",
        database_url=f"sqlite+aiosqlite:///{tmp_path / 'api.db'}",
    )
    app = create_app(settings, llm_client=llm, github_client=github.client())
    async with app.router.lifespan_context(app):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
            yield c, github, llm


async def test_analyze_pr_url(api_with_github):
    client, github, llm = api_with_github
    resp = await client.post("/api/reviews/analyze", json={"pr_url": PR_URL + "/files"})
    assert resp.status_code == 201, resp.text
    data = resp.json()

    run = data["run"]
    assert run["title"] == "Add login"
    assert run["repo_name"] == f"{OWNER}/{REPO}"
    assert run["pr_number"] == NUMBER
    assert run["pr_url"] == PR_URL
    assert data["raw_diff"] == DIFF
    assert data["verdict"] == "REQUEST_CHANGES"
    assert {6, 7} <= {f["line_start"] for f in data["findings"]}
    assert len(llm.calls) == 3
    # Fetched full source reached the static scanner (bandit -> hybrid on line 6).
    assert {f["line_start"]: f["source"] for f in data["findings"]}[6] == "hybrid"
    assert github.posted_reviews == []  # analyze never writes to GitHub

    stored = (await client.get(f"/api/reviews/{run['id']}")).json()
    assert stored["run"]["pr_url"] == PR_URL


async def test_analyze_pr_url_title_override(api_with_github):
    client, _, _ = api_with_github
    resp = await client.post("/api/reviews/analyze", json={"pr_url": PR_URL, "title": "Mine"})
    assert resp.status_code == 201
    assert resp.json()["run"]["title"] == "Mine"


@pytest.mark.parametrize(
    "body",
    [
        {"pr_url": "https://github.com/acme/app/issues/1"},
        {"pr_url": "nonsense"},
        {"pr_url": PR_URL, "raw_diff": DIFF},
    ],
)
async def test_analyze_pr_url_bad_input_is_422(api_with_github, body):
    client, github, _ = api_with_github
    resp = await client.post("/api/reviews/analyze", json=body)
    assert resp.status_code == 422
    assert github.requests == []


@pytest.mark.parametrize(
    ("code", "headers", "expected"),
    [
        (404, {}, 404),
        (403, {"x-ratelimit-remaining": "0"}, 502),
        (429, {}, 502),
        (401, {}, 502),
        (503, {}, 502),
    ],
)
async def test_analyze_pr_url_upstream_errors(api_with_github, code, headers, expected):
    client, github, llm = api_with_github
    github.pr_status, github.pr_headers = code, headers
    resp = await client.post("/api/reviews/analyze", json={"pr_url": PR_URL})
    assert resp.status_code == expected
    assert resp.json()["detail"]
    assert llm.calls == []
