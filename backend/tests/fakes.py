"""Shared test doubles: a scripted OpenAI-compatible client and sample diffs."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

from app.services.llm_reviewer import PASSES

SOURCE = '''\
import subprocess


def login(user, cmd):
    """Log a user in."""
    subprocess.call(cmd, shell=True)
    return user.name
'''
PATH = "app/services/auth.py"
DIFF = (
    f"diff --git a/{PATH} b/{PATH}\nnew file mode 100644\n"
    f"--- /dev/null\n+++ b/{PATH}\n@@ -0,0 +1,7 @@\n"
    + "".join(f"+{line}\n" for line in SOURCE.splitlines())
)
MALFORMED_DIFF = "--- a/x.py\n+++ b/x.py\n@@ -1,2 +1,2 @@\n+x\n"


def finding_json(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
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


def _pass_name(kwargs: dict[str, Any]) -> str:
    system = kwargs["messages"][0]["content"]
    for spec in PASSES:
        if f"This is the {spec.name} review pass" in system:
            return spec.name
    raise AssertionError("unknown pass")


class FakeLLMClient:
    """Answers each review pass (``bug`` / ``security`` / ``test``) from a script.

    ``replies`` maps pass name -> list of finding dicts, or a raw string reply.
    Missing passes return no findings.
    """

    def __init__(
        self,
        replies: dict[str, list[dict[str, Any]] | str] | None = None,
        *,
        prompt_tokens: int = 100,
        completion_tokens: int = 20,
    ) -> None:
        self.replies = replies or {}
        self.prompt_tokens = prompt_tokens
        self.completion_tokens = completion_tokens
        self.calls: list[dict[str, Any]] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    async def _create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        reply = self.replies.get(_pass_name(kwargs), [])
        content = reply if isinstance(reply, str) else json.dumps({"findings": reply})
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
            usage=SimpleNamespace(
                prompt_tokens=self.prompt_tokens, completion_tokens=self.completion_tokens
            ),
        )
