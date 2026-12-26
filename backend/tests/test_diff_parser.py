import pytest

from app.services.diff_parser import (
    DiffParseError,
    FileStatus,
    ParsedDiff,
    SkipReason,
    parse_diff,
)

MULTI_HUNK = """\
diff --git a/app/calc.py b/app/calc.py
index 1111111..2222222 100644
--- a/app/calc.py
+++ b/app/calc.py
@@ -1,4 +1,5 @@
 import math
+import os


 def add(a, b):
@@ -10,3 +11,3 @@ def sub(a, b):
     x = 1
-    return a - b
+    return b - a
     # end
"""

ADDED = """\
diff --git a/app/new.py b/app/new.py
new file mode 100644
index 0000000..3333333
--- /dev/null
+++ b/app/new.py
@@ -0,0 +1,3 @@
+def hello():
+    return "hi"
+
"""

DELETED = """\
diff --git a/app/old.py b/app/old.py
deleted file mode 100644
index 4444444..0000000
--- a/app/old.py
+++ /dev/null
@@ -1,2 +0,0 @@
-x = 1
-y = 2
"""

RENAMED_WITH_EDIT = """\
diff --git a/app/util.py b/app/helpers.py
similarity index 90%
rename from app/util.py
rename to app/helpers.py
index 5555555..6666666 100644
--- a/app/util.py
+++ b/app/helpers.py
@@ -1,2 +1,2 @@
-VALUE = 1
+VALUE = 2
 OTHER = 3
"""

PURE_RENAME = """\
diff --git a/docs/a.md b/docs/b.md
similarity index 100%
rename from docs/a.md
rename to docs/b.md
"""

BINARY = """\
diff --git a/assets/logo.png b/assets/logo.png
new file mode 100644
index 0000000..7777777
Binary files /dev/null and b/assets/logo.png differ
"""


def _lockfile(name: str) -> str:
    return f"""\
diff --git a/{name} b/{name}
index 1..2 100644
--- a/{name}
+++ b/{name}
@@ -1 +1 @@
-old
+new
"""


def test_empty_diff_returns_empty_result():
    assert parse_diff("") == ParsedDiff()
    assert parse_diff("   \n") == ParsedDiff()


def test_invalid_diff_raises():
    with pytest.raises(DiffParseError):
        parse_diff("--- a/x\n+++ b/x\n@@ -1,5 +1,5 @@\n+only one line\n")


def test_multi_hunk_modified_file():
    parsed = parse_diff(MULTI_HUNK)
    assert len(parsed.files) == 1
    f = parsed.files[0]
    assert f.file_path == "app/calc.py"
    assert f.status is FileStatus.MODIFIED
    assert f.old_path is None
    assert len(f.hunks) == 2

    h1, h2 = f.hunks
    assert h1.added_lines == [2]
    assert h2.added_lines == [12]
    assert h2.removed_lines == [11]
    assert h2.section_header == "def sub(a, b):"
    assert f.added_lines == [2, 12]

    # Valid new lines are exactly the added + context lines on the new side.
    assert f.valid_new_lines == {1, 2, 3, 4, 5, 11, 12, 13}
    assert f.is_valid_line(12)
    assert not f.is_valid_line(6)
    assert not f.is_valid_line(10)


def test_line_numbered_text_format():
    f = parse_diff(MULTI_HUNK).files[0]
    lines = f.hunks[0].text.splitlines()
    assert lines[0] == "L1: " + "  import math"
    assert lines[1] == "L2: + import os"
    h2 = f.hunks[1].text.splitlines()
    assert h2[0] == "L11:       x = 1"
    assert h2[1].lstrip().startswith(": -     return a - b")
    assert not h2[1].startswith("L")  # removed lines carry no new-file line number
    assert h2[2] == "L12: +     return b - a"


def test_line_to_position_follows_github_rules():
    f = parse_diff(MULTI_HUNK).files[0]
    # Hunk 1 lines occupy positions 1..5; hunk 2 header is position 6;
    # then context(11)=7, removed=8, added(12)=9, context(13)=10.
    assert f.line_to_position == {1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 11: 7, 12: 9, 13: 10}
    assert set(f.line_to_position) == f.valid_new_lines


def test_added_file():
    f = parse_diff(ADDED).files[0]
    assert f.status is FileStatus.ADDED
    assert f.file_path == "app/new.py"
    assert f.valid_new_lines == {1, 2, 3}
    assert f.hunks[0].added_lines == [1, 2, 3]
    assert f.hunks[0].target_lines[2] == '    return "hi"'


def test_deleted_file_has_no_valid_lines():
    f = parse_diff(DELETED).files[0]
    assert f.status is FileStatus.DELETED
    assert f.file_path == "app/old.py"
    assert f.valid_new_lines == set()
    assert f.line_to_position == {}
    assert f.hunks[0].removed_lines == [1, 2]


def test_renamed_file_with_edits():
    f = parse_diff(RENAMED_WITH_EDIT).files[0]
    assert f.status is FileStatus.RENAMED
    assert f.file_path == "app/helpers.py"
    assert f.old_path == "app/util.py"
    assert f.valid_new_lines == {1, 2}


def test_pure_rename_without_hunks():
    f = parse_diff(PURE_RENAME).files[0]
    assert f.status is FileStatus.RENAMED
    assert f.file_path == "docs/b.md"
    assert f.old_path == "docs/a.md"
    assert f.hunks == []
    assert f.valid_new_lines == set()


def test_binary_file_skipped():
    parsed = parse_diff(BINARY + MULTI_HUNK)
    assert parsed.file_paths == ["app/calc.py"]
    assert [(s.file_path, s.reason) for s in parsed.skipped] == [
        ("assets/logo.png", SkipReason.BINARY)
    ]


@pytest.mark.parametrize(
    "name",
    [
        "package-lock.json",
        "yarn.lock",
        "pnpm-lock.yaml",
        "poetry.lock",
        "uv.lock",
        "frontend/package-lock.json",
    ],
)
def test_lockfiles_skipped(name):
    parsed = parse_diff(_lockfile(name) + MULTI_HUNK)
    assert parsed.file_paths == ["app/calc.py"]
    assert parsed.skipped[0].file_path == name
    assert parsed.skipped[0].reason is SkipReason.LOCKFILE


@pytest.mark.parametrize("name", ["static/app.min.js", "static/site.min.css"])
def test_minified_files_skipped(name):
    parsed = parse_diff(_lockfile(name))
    assert parsed.files == []
    assert parsed.skipped[0].reason is SkipReason.GENERATED


def test_regular_js_not_skipped():
    parsed = parse_diff(_lockfile("static/app.js"))
    assert parsed.file_paths == ["static/app.js"]
    assert parsed.skipped == []


def test_multiple_files_and_get_file():
    parsed = parse_diff(MULTI_HUNK + ADDED + DELETED + RENAMED_WITH_EDIT)
    assert parsed.file_paths == ["app/calc.py", "app/new.py", "app/old.py", "app/helpers.py"]
    assert parsed.get_file("app/new.py").status is FileStatus.ADDED
    assert parsed.get_file("missing.py") is None


def test_crlf_diff_is_normalised():
    parsed = parse_diff(MULTI_HUNK.replace("\n", "\r\n"))
    f = parsed.files[0]
    assert f.valid_new_lines == {1, 2, 3, 4, 5, 11, 12, 13}
    assert "\r" not in f.hunks[0].text


def test_no_newline_marker_does_not_create_valid_line():
    diff = (
        "diff --git a/a.py b/a.py\n--- a/a.py\n+++ b/a.py\n@@ -1 +1 @@\n"
        "-x = 1\n\\ No newline at end of file\n+x = 2\n\\ No newline at end of file\n"
    )
    f = parse_diff(diff).files[0]
    assert f.valid_new_lines == {1}
    assert f.line_to_position == {1: 3}
    assert "No newline at end of file" in f.hunks[0].text


def test_models_are_json_serialisable():
    parsed = parse_diff(MULTI_HUNK)
    restored = ParsedDiff.model_validate_json(parsed.model_dump_json())
    assert restored == parsed
