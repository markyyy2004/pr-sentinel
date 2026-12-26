import pytest

from app.services.context_builder import (
    ContextStrategy,
    ScopeKind,
    build_line_window,
    build_pr_context,
    build_test_coverage_map,
    extract_enclosing_scopes,
    is_test_file,
)
from app.services.diff_parser import parse_diff

PY_SOURCE = '''\
import os


def top_level(a: int,
              b: int) -> int:
    """Add two numbers.

    Longer description.
    """
    total = a + b
    return total


class Service:
    """A service."""

    @staticmethod
    def helper():
        return 1

    async def run(self, x):
        y = x * 2
        return y


CONSTANT = 5
'''

PY_DIFF = """\
diff --git a/app/services/auth.py b/app/services/auth.py
index 1..2 100644
--- a/app/services/auth.py
+++ b/app/services/auth.py
@@ -9,3 +9,3 @@ def top_level(a: int,
     \"\"\"
-    total = a - b
+    total = a + b
     return total
@@ -21,3 +21,3 @@ class Service:
     async def run(self, x):
-        y = x
+        y = x * 2
         return y
@@ -25,2 +25,2 @@ class Service:

-CONSTANT = 4
+CONSTANT = 5
"""


def _file_diff(path: str, status: str = "modified") -> str:
    if status == "added":
        return (
            f"diff --git a/{path} b/{path}\nnew file mode 100644\n--- /dev/null\n+++ b/{path}\n"
            "@@ -0,0 +1 @@\n+x\n"
        )
    if status == "deleted":
        return (
            f"diff --git a/{path} b/{path}\ndeleted file mode 100644\n--- a/{path}\n+++ /dev/null\n"
            "@@ -1 +0,0 @@\n-x\n"
        )
    return f"diff --git a/{path} b/{path}\n--- a/{path}\n+++ b/{path}\n@@ -1 +1 @@\n-x\n+y\n"


# ------------------------------------------------------------ AST extraction


def test_extract_function_signature_and_docstring():
    scopes = extract_enclosing_scopes(PY_SOURCE, [10])
    assert len(scopes) == 1
    s = scopes[0]
    assert s.kind is ScopeKind.FUNCTION
    assert s.name == "top_level"
    assert s.signature == "def top_level(a: int, b: int) -> int:"
    assert s.docstring == "Add two numbers.\n\nLonger description."
    assert (s.start_line, s.end_line) == (4, 11)


def test_extract_method_inside_class_returns_chain():
    scopes = extract_enclosing_scopes(PY_SOURCE, [22])
    assert [(s.kind, s.name) for s in scopes] == [
        (ScopeKind.CLASS, "Service"),
        (ScopeKind.METHOD, "run"),
    ]
    cls, method = scopes
    assert cls.docstring == "A service."
    assert cls.signature == "class Service:"
    assert method.signature == "async def run(self, x):"
    assert method.docstring is None


def test_decorators_captured_and_included_in_range():
    scopes = extract_enclosing_scopes(PY_SOURCE, [19])
    helper = scopes[-1]
    assert helper.name == "helper"
    assert helper.decorators == ["@staticmethod"]
    assert helper.start_line == 17  # decorator line


def test_multiple_lines_deduplicate_scopes():
    scopes = extract_enclosing_scopes(PY_SOURCE, [10, 11, 22, 23])
    assert [s.name for s in scopes] == ["top_level", "Service", "run"]


def test_module_level_and_blank_lines_have_no_scope():
    assert extract_enclosing_scopes(PY_SOURCE, [1, 26]) == []
    assert extract_enclosing_scopes(PY_SOURCE, [2, 999]) == []


def test_broken_python_still_yields_scope():
    src = "def ok(x):\n    return x +\n"
    scopes = extract_enclosing_scopes(src, [2])
    assert scopes and scopes[0].name == "ok"


# --------------------------------------------------------------- line window


def test_line_window_radius_and_gaps():
    lines = {i: f"line{i}" for i in range(1, 31)}
    out = build_line_window(lines, [5, 25], radius=1).splitlines()
    assert out == [
        "L4 : line4",
        "L5 : line5",
        "L6 : line6",
        "...",
        "L24: line24",
        "L25: line25",
        "L26: line26",
    ]


def test_line_window_empty_inputs():
    assert build_line_window({}, [1]) == ""
    assert build_line_window({1: "a"}, []) == ""


def test_line_window_caps_lines():
    lines = {i: "x" for i in range(1, 500)}
    out = build_line_window(lines, range(1, 500), radius=0, max_lines=10)
    assert len(out.splitlines()) == 10


# -------------------------------------------------------------- PR context


def test_pr_context_uses_ast_for_python_with_source():
    parsed = parse_diff(PY_DIFF)
    ctx = build_pr_context(parsed, {"app/services/auth.py": PY_SOURCE})
    fc = ctx.files[0]
    assert fc.language == "python"
    h1, h2, h3 = fc.hunks
    assert h1.strategy is ContextStrategy.AST
    assert h1.changed_lines == [10]
    assert [s.name for s in h1.enclosing_scopes] == ["top_level"]
    assert [s.name for s in h2.enclosing_scopes] == ["Service", "run"]
    # Module-level change: falls back to a window over the real source.
    assert h3.strategy is ContextStrategy.LINE_WINDOW
    assert "L26: CONSTANT = 5" in h3.line_window


def test_pr_context_falls_back_without_source():
    parsed = parse_diff(PY_DIFF)
    ctx = build_pr_context(parsed)
    h1 = ctx.files[0].hunks[0]
    assert h1.strategy is ContextStrategy.LINE_WINDOW
    assert h1.enclosing_scopes == []
    # Window is built only from the diff's own new-side lines.
    assert h1.line_window.splitlines() == [
        'L9 :     """',
        "L10:     total = a + b",
        "L11:     return total",
    ]


def test_pr_context_non_python_uses_window_from_source():
    diff = (
        "diff --git a/src/utils.ts b/src/utils.ts\n--- a/src/utils.ts\n+++ b/src/utils.ts\n"
        "@@ -3 +3 @@\n-const b = 1;\n+const b = 2;\n"
    )
    source = "\n".join(f"const l{i} = {i};" for i in range(1, 10))
    ctx = build_pr_context(parse_diff(diff), {"src/utils.ts": source}, radius=2)
    h = ctx.files[0].hunks[0]
    assert ctx.files[0].language == "typescript"
    assert h.strategy is ContextStrategy.LINE_WINDOW
    assert [ln.split(":")[0] for ln in h.line_window.splitlines()] == ["L1", "L2", "L3", "L4", "L5"]


def test_pure_deletion_hunk_uses_context_lines():
    diff = (
        "diff --git a/a.py b/a.py\n--- a/a.py\n+++ b/a.py\n@@ -1,3 +1,2 @@\n"
        " def f():\n-    x = 1\n     return 2\n"
    )
    ctx = build_pr_context(parse_diff(diff), {"a.py": "def f():\n    return 2\n"})
    h = ctx.files[0].hunks[0]
    assert h.changed_lines == [1, 2]
    assert [s.name for s in h.enclosing_scopes] == ["f"]


def test_deleted_files_excluded_from_context():
    ctx = build_pr_context(parse_diff(_file_diff("app/gone.py", "deleted")))
    assert ctx.files == []
    assert ctx.untested_source_files == []


# ------------------------------------------------------------- test files


@pytest.mark.parametrize(
    "path,expected",
    [
        ("tests/test_auth.py", True),
        ("app/auth_test.py", True),
        ("src/utils.test.ts", True),
        ("src/Button.spec.tsx", True),
        ("src/__tests__/utils.ts", True),
        ("pkg/server_test.go", True),
        ("src/main/java/FooTest.java", True),
        ("app/services/auth.py", False),
        ("src/utils.ts", False),
        ("docs/testing.md", False),
        ("app/latest.py", False),
    ],
)
def test_is_test_file(path, expected):
    assert is_test_file(path) is expected


def _diff_of(*paths: str) -> str:
    return "".join(_file_diff(p) for p in paths)


def test_coverage_map_matches_python_and_ts_tests():
    parsed = parse_diff(
        _diff_of(
            "app/services/auth.py",
            "tests/test_auth.py",
            "src/utils.ts",
            "src/utils.test.ts",
            "app/services/billing.py",
        )
    )
    report = build_test_coverage_map(parsed)
    assert report.test_coverage_map == {
        "app/services/auth.py": ["tests/test_auth.py"],
        "src/utils.ts": ["src/utils.test.ts"],
        "app/services/billing.py": [],
    }
    assert report.untested_source_files == ["app/services/billing.py"]
    assert report.test_files == ["tests/test_auth.py", "src/utils.test.ts"]


def test_coverage_map_prefix_and_suffix_variants():
    parsed = parse_diff(
        _diff_of(
            "app/auth.py",
            "tests/services/test_auth_login.py",
            "pkg/server.go",
            "pkg/server_test.go",
            "src/Button.tsx",
            "src/__tests__/Button.spec.tsx",
        )
    )
    report = build_test_coverage_map(parsed)
    assert report.test_coverage_map["app/auth.py"] == ["tests/services/test_auth_login.py"]
    assert report.test_coverage_map["pkg/server.go"] == ["pkg/server_test.go"]
    assert report.test_coverage_map["src/Button.tsx"] == ["src/__tests__/Button.spec.tsx"]
    assert report.untested_source_files == []


def test_coverage_map_ignores_non_code_and_init_files():
    parsed = parse_diff(_diff_of("README.md", "app/__init__.py", "config.yaml", "src/types.d.ts"))
    report = build_test_coverage_map(parsed)
    assert report.test_coverage_map == {}
    assert report.untested_source_files == []


def test_deleted_test_file_does_not_count_as_coverage():
    parsed = parse_diff(_file_diff("app/auth.py") + _file_diff("tests/test_auth.py", "deleted"))
    report = build_test_coverage_map(parsed)
    assert report.untested_source_files == ["app/auth.py"]


def test_similar_names_do_not_match():
    parsed = parse_diff(_diff_of("app/auth.py", "tests/test_authz.py"))
    assert build_test_coverage_map(parsed).untested_source_files == ["app/auth.py"]


def test_pr_context_exposes_coverage():
    parsed = parse_diff(
        _diff_of("app/services/auth.py", "app/services/billing.py", "tests/test_auth.py")
    )
    ctx = build_pr_context(parsed)
    assert ctx.test_coverage_map["app/services/auth.py"] == ["tests/test_auth.py"]
    assert ctx.untested_source_files == ["app/services/billing.py"]
