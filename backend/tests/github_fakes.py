"""An in-memory GitHub REST API behind ``httpx.MockTransport``.

Drives the real ``GitHubClient`` so headers, routing and error mapping are exercised.
"""

from __future__ import annotations

import json
import re
from typing import Any

import httpx

from app.services.github_client import DIFF_MEDIA_TYPE, GitHubClient
from tests.fakes import DIFF, PATH, SOURCE

OWNER, REPO, NUMBER = "acme", "app", 42
HEAD_SHA = "a" * 40
BASE_SHA = "b" * 40
PR_URL = f"https://github.com/{OWNER}/{REPO}/pull/{NUMBER}"

_PR_RE = re.compile(r"^/repos/(?P<owner>[^/]+)/(?P<repo>[^/]+)/pulls/(?P<number>\d+)$")
_REVIEWS_RE = re.compile(r"^/repos/[^/]+/[^/]+/pulls/\d+/reviews$")
_CONTENTS_RE = re.compile(r"^/repos/[^/]+/[^/]+/contents/(?P<path>.+)$")


class FakeGitHubAPI:
    def __init__(
        self,
        *,
        diff: str = DIFF,
        files: dict[str, str | bytes] | None = None,
        title: str = "Add login",
        pr_status: int = 200,
        pr_headers: dict[str, str] | None = None,
        review_statuses: list[int] | None = None,
        broken_files: set[str] | None = None,
    ) -> None:
        self.diff = diff
        self.files: dict[str, str | bytes] = {PATH: SOURCE} if files is None else files
        self.title = title
        self.pr_status = pr_status
        self.pr_headers = pr_headers or {}
        self.review_statuses = list(review_statuses or [])
        self.broken_files = broken_files or set()
        self.requests: list[httpx.Request] = []
        self.posted_reviews: list[dict[str, Any]] = []

    # ------------------------------------------------------------ helpers

    def client(self, token: str | None = "test-token") -> GitHubClient:  # noqa: S107
        http = httpx.AsyncClient(transport=httpx.MockTransport(self.handler))
        return GitHubClient(token, http=http)

    def requests_to(self, pattern: str) -> list[httpx.Request]:
        return [r for r in self.requests if re.search(pattern, r.url.path)]

    # ------------------------------------------------------------ routing

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        path = request.url.path

        if request.method == "POST" and _REVIEWS_RE.match(path):
            body = json.loads(request.content)
            code = self.review_statuses.pop(0) if self.review_statuses else 200
            if code >= 400:
                return httpx.Response(code, json={"message": "Unprocessable Entity"})
            self.posted_reviews.append(body)
            review_id = 3_000_000_000 + len(self.posted_reviews)
            return httpx.Response(
                code,
                json={
                    "id": review_id,
                    "html_url": f"{PR_URL}#pullrequestreview-{review_id}",
                    "state": body["event"],
                },
            )

        if request.method == "GET" and (m := _PR_RE.match(path)):
            if self.pr_status != 200:
                return httpx.Response(
                    self.pr_status, headers=self.pr_headers, json={"message": "nope"}
                )
            if request.headers.get("accept") == DIFF_MEDIA_TYPE:
                return httpx.Response(200, text=self.diff)
            owner, repo, number = m["owner"], m["repo"], int(m["number"])
            return httpx.Response(
                200,
                json={
                    "number": number,
                    "title": self.title,
                    "html_url": f"https://github.com/{owner}/{repo}/pull/{number}",
                    "head": {"sha": HEAD_SHA},
                    "base": {"sha": BASE_SHA},
                },
            )

        if request.method == "GET" and (m := _CONTENTS_RE.match(path)):
            file_path = m["path"]
            if file_path in self.broken_files:
                return httpx.Response(500, json={"message": "boom"})
            if file_path not in self.files:
                return httpx.Response(404, json={"message": "Not Found"})
            content = self.files[file_path]
            return httpx.Response(
                200, content=content.encode() if isinstance(content, str) else content
            )

        return httpx.Response(404, json={"message": f"unrouted {request.method} {path}"})
