import subprocess
from pathlib import Path

import pytest

from app.models.schemas import Category, Severity, Source
from app.services import static_scanner
from app.services.diff_parser import FileStatus, ParsedDiff, ParsedFile, ParsedHunk, parse_diff
from app.services.static_scanner import (
    _materialize,
    _Materialized,
    bandit_findings,
    reconstruct_source,
    ruff_findings,
    scan_python_tools,
    scan_secrets,
    scan_static,
    scan_static_async,
)

# Built by concatenation so repository secret scanners don't flag this test file.
AWS_KEY = "AKIA" + "Q" * 4 + "7" * 4 + "ZRTW" * 2
GH_TOKEN = "ghp_" + "aB3d" * 9
GH_PAT = "github_pat_" + "11ABCDEFG0" + "x" * 20
PRIVATE_KEY_HEADER = "-----BEGIN RSA " + "PRIVATE KEY-----"


def _new_file_diff(path: str, lines: list[str]) -> str:
    body = "\n".join(f"+{line}" for line in lines)
    return (
        f"diff --git a/{path} b/{path}\nnew file mode 100644\n--- /dev/null\n+++ b/{path}\n"
        f"@@ -0,0 +1,{len(lines)} @@\n{body}\n"
    )


# ------------------------------------------------------------------ secrets


def test_detects_each_secret_kind_on_added_lines() -> None:
    parsed = parse_diff(
        _new_file_diff(
            "deploy/creds.txt",
            [
                f"aws_key_id: {AWS_KEY}",
                f"token {GH_TOKEN}",
                f"pat={GH_PAT}",
                PRIVATE_KEY_HEADER,
                'api_key = "s3cr3tV4lue9876"',
                'client_secret: "Zk29dkLp0qq1"',
                "timeout = 30",
            ],
        )
    )
    findings = scan_secrets(parsed)
    by_line = {f.line_start: f for f in findings}

    assert sorted(by_line) == [1, 2, 3, 4, 5, 6]
    assert by_line[1].title == "Hardcoded AWS access key ID"
    assert by_line[2].title == "Hardcoded GitHub token"
    assert "fine-grained" in by_line[3].title
    assert "Private key" in by_line[4].title
    assert by_line[5].title == "Hardcoded API key or secret"
    for line in (1, 2, 3, 4):
        assert by_line[line].severity is Severity.CRITICAL
        assert by_line[line].confidence == 1.0
    assert by_line[5].severity is Severity.HIGH and by_line[5].confidence == 0.95
    for f in findings:
        assert f.category is Category.SECURITY
        assert f.source is Source.STATIC
        assert f.file_path == "deploy/creds.txt"


def test_secret_values_are_redacted_in_explanations() -> None:
    parsed = parse_diff(_new_file_diff("a.cfg", [f"GITHUB_TOKEN={GH_TOKEN}"]))
    [finding] = scan_secrets(parsed)
    assert GH_TOKEN not in finding.explanation
    assert GH_TOKEN not in finding.title
    assert "ghp_…" in finding.explanation


def test_specific_pattern_wins_over_generic_on_same_line() -> None:
    parsed = parse_diff(_new_file_diff("a.py", [f'auth_token = "{GH_TOKEN}"']))
    [finding] = scan_secrets(parsed)
    assert finding.title == "Hardcoded GitHub token"


def test_only_added_lines_are_scanned() -> None:
    diff = (
        "diff --git a/app/conf.py b/app/conf.py\n--- a/app/conf.py\n+++ b/app/conf.py\n"
        "@@ -1,3 +1,3 @@\n"
        f' OLD_KEY = "{AWS_KEY}"\n'
        f'-TOKEN = "{GH_TOKEN}"\n'
        '+TOKEN = os.environ["TOKEN"]\n'
        " DEBUG = False\n"
    )
    assert scan_secrets(parse_diff(diff)) == []


@pytest.mark.parametrize(
    "line",
    [
        'password = "changeme123"',
        'api_key = "${API_KEY_FROM_ENV}"',
        'secret = "<your-secret-here>"',
        'API_KEY = "xxxxxxxxxxxx"',
        'api_key = "your_api_key"',
        'password = "short"',
        'max_tokens = "1234567890"',
        "api_key = os.environ['API_KEY']",
    ],
)
def test_generic_secret_ignores_placeholders_and_non_secrets(line: str) -> None:
    assert scan_secrets(parse_diff(_new_file_diff("a.py", [line]))) == []


def test_generic_secret_matches_json_and_yaml_keys() -> None:
    parsed = parse_diff(
        _new_file_diff("cfg.json", ['{"apiKey": "q8Yf2LmZ0pR5"}', 'db_password: "hunter2hunter2"'])
    )
    assert [f.line_start for f in scan_secrets(parsed)] == [1, 2]


def test_deleted_files_are_ignored() -> None:
    diff = (
        "diff --git a/old.py b/old.py\ndeleted file mode 100644\n--- a/old.py\n+++ /dev/null\n"
        f'@@ -1 +0,0 @@\n-KEY = "{AWS_KEY}"\n'
    )
    assert scan_static(parse_diff(diff)) == []


# ------------------------------------------------------------- ruff / bandit

NEW_SOURCE = """\
import pickle
import subprocess


def old(data):
    return pickle.loads(data)


def run(cmd):
    subprocess.call(cmd, shell=True)
    return missing_name
"""

MODIFY_DIFF = """\
diff --git a/pkg/runner.py b/pkg/runner.py
index 1111111..2222222 100644
--- a/pkg/runner.py
+++ b/pkg/runner.py
@@ -7,4 +7,5 @@ def old(data):
 
 
 def run(cmd):
-    return None
+    subprocess.call(cmd, shell=True)
+    return missing_name
"""


def test_tools_keep_only_issues_on_valid_new_lines() -> None:
    parsed = parse_diff(MODIFY_DIFF)
    assert parsed.files[0].valid_new_lines == {7, 8, 9, 10, 11}

    findings = scan_static(parsed, {"pkg/runner.py": NEW_SOURCE})

    lines = {f.line_start for f in findings}
    # pickle import (L1), subprocess import (L2) and pickle.loads (L6) predate the diff.
    assert lines == {10, 11}
    assert all(f.file_path == "pkg/runner.py" and f.source is Source.STATIC for f in findings)

    shell = [f for f in findings if f.line_start == 10]
    assert len(shell) == 1, "ruff S602 and bandit B602 must be deduplicated"
    assert shell[0].category is Category.SECURITY
    assert shell[0].title.startswith("[bandit B602]")
    assert shell[0].severity is Severity.HIGH

    [undefined] = [f for f in findings if f.line_start == 11]
    assert undefined.title.startswith("[ruff F821]")
    assert undefined.category is Category.BUG
    assert undefined.severity is Severity.HIGH
    assert undefined.confidence == 1.0


TEST_FILE_SOURCE = [
    "import random",
    "import subprocess",
    "",
    "",
    "def test_jitter(items=[]):",
    "    rng = random.Random(42)",
    "    subprocess.call('echo hi', shell=True)",
    f"    key = '{AWS_KEY}'",
    "    assert rng.random() < 1",
]


def test_test_files_skip_security_lint_but_keep_secrets_and_bug_rules() -> None:
    diff = _new_file_diff("tests/test_jitter.py", TEST_FILE_SOURCE)
    findings = scan_static(parse_diff(diff))
    titles = [f.title for f in findings]

    assert not any(t.startswith("[bandit") for t in titles)
    assert not any(t.startswith("[ruff S") for t in titles)
    [secret] = [f for f in findings if f.title == "Hardcoded AWS access key ID"]
    assert secret.line_start == 8 and secret.severity is Severity.CRITICAL
    assert any(t.startswith("[ruff B006]") for t in titles)  # bug rules still run


def test_same_code_outside_tests_still_gets_security_lint() -> None:
    diff = _new_file_diff("app/jitter.py", TEST_FILE_SOURCE)
    findings = scan_static(parse_diff(diff))
    by_line = {f.line_start: f.title for f in findings if f.category is Category.SECURITY}
    assert by_line[6].startswith("[bandit B311]")  # random.Random
    assert by_line[7].startswith("[bandit")  # subprocess shell=True


def test_new_file_is_reconstructed_from_diff_when_source_missing() -> None:
    parsed = parse_diff(_new_file_diff("pkg/new.py", NEW_SOURCE.splitlines()))
    findings = scan_python_tools(parsed)
    titles = {f.title.split("]")[0] + "]" for f in findings}

    assert "[bandit B301]" in titles  # pickle.loads, L6 is an added line here
    assert "[bandit B602]" in titles
    # F821 is suppressed for reconstructed files: the name may live in unseen code.
    assert not any("F821" in f.title for f in findings)
    assert {f.line_start for f in findings} <= parsed.files[0].valid_new_lines


def test_reconstruct_source_preserves_line_numbers() -> None:
    parsed = parse_diff(MODIFY_DIFF)
    text = reconstruct_source(parsed.files[0])
    lines = text.splitlines()
    assert len(lines) == 11
    assert lines[:7] == [""] * 7
    assert lines[8] == "def run(cmd):"
    assert lines[9] == "    subprocess.call(cmd, shell=True)"


def test_partial_unparsable_fragment_does_not_crash() -> None:
    diff = (
        "diff --git a/pkg/deep.py b/pkg/deep.py\n--- a/pkg/deep.py\n+++ b/pkg/deep.py\n"
        "@@ -40,2 +40,3 @@ class Thing:\n"
        "             if ready:\n"
        "+                value = compute(\n"
        "                 return value\n"
    )
    findings = scan_static(parse_diff(diff))
    assert all(f.title.startswith(("[ruff", "[bandit")) for f in findings)
    assert not any("syntax" in f.title.lower() for f in findings)


def test_non_python_files_are_not_sent_to_tools(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*args, **kwargs):
        raise AssertionError("tools must not run without python files")

    monkeypatch.setattr(static_scanner.subprocess, "run", boom)
    parsed = parse_diff(_new_file_diff("web/app.ts", ["const x = eval(input);"]))
    assert scan_static(parsed) == []


def test_unsafe_paths_are_never_written(tmp_path: Path) -> None:
    hunk = ParsedHunk(
        source_start=0,
        source_length=0,
        target_start=1,
        target_length=1,
        text="L1: + x = 1",
        added_lines=[1],
        target_lines={1: "x = 1"},
    )
    files = [
        ParsedFile(file_path=p, status=FileStatus.ADDED, hunks=[hunk], valid_new_lines={1})
        for p in ("../evil.py", "/etc/abs.py", "C:/win.py", "ok/fine.py")
    ]
    written = _materialize(ParsedDiff(files=files), {}, tmp_path)
    assert list(written) == ["ok/fine.py"]
    assert not (tmp_path.parent / "evil.py").exists()


# -------------------------------------------------- tool-output line filtering


def _meta(valid: set[int], reconstructed: bool = False) -> dict[str, _Materialized]:
    pf = ParsedFile(file_path="pkg/a.py", status=FileStatus.MODIFIED, valid_new_lines=valid)
    return {"pkg/a.py": _Materialized(pf, reconstructed)}


def _ruff_diag(code: str, row: int, end_row: int | None = None, filename: str = "") -> dict:
    return {
        "code": code,
        "filename": filename,
        "location": {"row": row, "column": 1},
        "end_location": {"row": end_row or row, "column": 5},
        "message": f"message for {code}",
        "name": "rule-name",
        "fix": None,
        "url": f"https://docs.astral.sh/ruff/rules/{code}",
    }


def test_ruff_output_filtered_and_clamped_to_valid_lines(tmp_path: Path) -> None:
    fname = str(tmp_path / "pkg" / "a.py")
    diags = [
        _ruff_diag("B006", 3, filename=fname),  # outside diff
        _ruff_diag("B007", 5, end_row=9, filename=fname),  # spans past the hunk
        _ruff_diag("S608", 6, filename=fname),
        _ruff_diag("F401", 5, filename=fname),
        {**_ruff_diag("E999", 5, filename=fname), "code": None},  # syntax error
        _ruff_diag("B006", 5, filename=str(tmp_path / "other.py")),  # unknown file
    ]
    findings = ruff_findings(diags, tmp_path, _meta({4, 5, 6, 7}))

    assert [(f.title.split("]")[0], f.line_start, f.line_end) for f in findings] == [
        ("[ruff B007", 5, 7),
        ("[ruff S608", 6, 6),
        ("[ruff F401", 5, 5),
    ]
    b007, s608, f401 = findings
    assert b007.category is Category.BUG and b007.confidence == 0.95
    assert s608.category is Category.SECURITY and s608.severity is Severity.HIGH
    assert f401.category is Category.MAINTAINABILITY and f401.severity is Severity.LOW
    assert s608.suggested_fix.endswith("/S608")


def test_ruff_partial_unsafe_codes_dropped_only_for_reconstructed(tmp_path: Path) -> None:
    fname = str(tmp_path / "pkg" / "a.py")
    diags = [_ruff_diag("F821", 5, filename=fname), _ruff_diag("F841", 5, filename=fname)]
    assert ruff_findings(diags, tmp_path, _meta({5}, reconstructed=True)) == []
    assert len(ruff_findings(diags, tmp_path, _meta({5}, reconstructed=False))) == 2


def test_bandit_output_filtered_by_valid_lines(tmp_path: Path) -> None:
    results = [
        {
            "filename": ".\\pkg\\a.py",
            "line_number": 2,
            "line_range": [2],
            "test_id": "B404",
            "issue_severity": "LOW",
            "issue_confidence": "HIGH",
            "issue_text": "subprocess import",
        },
        {
            "filename": "./pkg/a.py",
            "line_number": 10,
            "line_range": [10, 11, 12],
            "test_id": "B602",
            "test_name": "subprocess_popen_with_shell_equals_true",
            "issue_severity": "HIGH",
            "issue_confidence": "MEDIUM",
            "issue_text": "shell=True",
            "more_info": "https://bandit.example/b602",
        },
        {"filename": "./pkg/a.py", "line_number": "garbage"},
    ]
    [finding] = bandit_findings(results, tmp_path, _meta({10, 11}))
    assert (finding.line_start, finding.line_end) == (10, 11)
    assert finding.severity is Severity.HIGH
    assert finding.confidence == 0.95
    assert finding.suggested_fix == "See https://bandit.example/b602"


# ------------------------------------------------------------ graceful failure


@pytest.mark.parametrize(
    "failure",
    [
        FileNotFoundError("ruff not installed"),
        subprocess.TimeoutExpired(cmd="ruff", timeout=60),
        PermissionError("denied"),
    ],
)
def test_tool_failures_degrade_to_secret_findings_only(
    monkeypatch: pytest.MonkeyPatch, failure: Exception
) -> None:
    def fail(*args, **kwargs):
        raise failure

    monkeypatch.setattr(static_scanner.subprocess, "run", fail)
    parsed = parse_diff(_new_file_diff("pkg/a.py", [f'KEY = "{AWS_KEY}"', "eval(x)"]))
    findings = scan_static(parsed)
    assert [f.title for f in findings] == ["Hardcoded AWS access key ID"]


@pytest.mark.parametrize("stdout", ["", "not json at all", "{broken", '{"results": "nope"}'])
def test_garbage_tool_output_is_ignored(monkeypatch: pytest.MonkeyPatch, stdout: str) -> None:
    monkeypatch.setattr(
        static_scanner.subprocess,
        "run",
        lambda *a, **k: subprocess.CompletedProcess(a, 0, stdout=stdout, stderr=""),
    )
    parsed = parse_diff(_new_file_diff("pkg/a.py", ["eval(x)"]))
    assert scan_static(parsed) == []


def test_unexpected_tooling_error_is_contained(monkeypatch: pytest.MonkeyPatch) -> None:
    def explode(*args, **kwargs):
        raise RuntimeError("unexpected")

    monkeypatch.setattr(static_scanner, "scan_python_tools", explode)
    parsed = parse_diff(_new_file_diff("pkg/a.py", [f'T = "{GH_TOKEN}"']))
    assert len(scan_static(parsed)) == 1


def test_empty_diff() -> None:
    assert scan_static(parse_diff("")) == []


async def test_async_wrapper_matches_sync() -> None:
    parsed = parse_diff(MODIFY_DIFF)
    sources = {"pkg/runner.py": NEW_SOURCE}
    assert await scan_static_async(parsed, sources) == scan_static(parsed, sources)
