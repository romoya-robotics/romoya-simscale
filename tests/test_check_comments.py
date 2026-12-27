import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parents[1] / "scripts" / "check_comments.py"
OLD_CODE = "speed = 1  # Old\n"
EDIT = "speed = 2  # Old\n"
COPY = "mass = 4  # Old\n"
OLD_CONFIG = "# Old heading.\nname: pot\n"
PIN = "actions/checkout@3d3c42e"
ALIAS = f"env:\n  tool: &ref {PIN} # v7\njobs:\n  x:\n    uses: *ref\n"
WORKFLOW = ".github/workflows/build.yml"
YAMLLINT = "# yamllint disable-line rule:line-length"


def git(repo: Path, *args: str) -> None:
    identity = ("-c", "user.name=Test", "-c", "user.email=test@example.com")
    subprocess.run(["git", *identity, *args], cwd=repo, check=True)


def run_check(repo: Path) -> subprocess.CompletedProcess[str]:
    git(repo, "add", "--all")
    cmd = [sys.executable, str(SCRIPT), "HEAD"]
    return subprocess.run(cmd, cwd=repo, capture_output=True, text=True)


def check(repo: Path, *errors: str) -> None:
    result = run_check(repo)
    assert result.returncode == int(bool(errors)), result.stderr
    footer = ["Remove these comments. See AGENTS.md."] if errors else []
    assert result.stderr.splitlines() == [*errors, *footer]


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    git(tmp_path, "init", "--quiet")
    (tmp_path / "old.py").write_text(OLD_CODE)
    (tmp_path / "old.yaml").write_text(OLD_CONFIG)
    git(tmp_path, "add", "--all")
    git(tmp_path, "commit", "--quiet", "--message", "Base")
    return tmp_path


@pytest.mark.parametrize(
    ("name", "text", "expected"),
    [
        (WORKFLOW, ALIAS, "2: # v7"),
        (WORKFLOW, f"env:\n  uses: {PIN} # v7\n", "2: # v7"),
        ("old.py", OLD_CODE + "# New\nmass = 2\n", "2: # New"),
        ("new.py", "mass = 2  # New\n", "1: # New"),
        ("new.toml", 'a = "x"\n# New\n', "2: # New"),
        ("old.yaml", OLD_CONFIG + "size: 2  # New\n", "3: # New"),
        ("new.toml", 'a = """\n# text\n"""" # New\n', "3: # New"),
        ("new.yml", 'x: "a\u2028b" # New', "1: # New"),
        ("new.yml", 'x: "a\u0085b"\ny: 1 # New\n', "2: # New"),
        ("new.yml", 'x: "a\u2029b" # New\n', "1: # New"),
        ("new.yml", "url: a#b  # New\n", "1: # New"),
        ("new.yml", "a: 1\nb: don't  # New\n", "2: # New"),
        ("new.toml", 'a = "x\\"y"# New\n', "1: # New"),
        ("old.py", "speed = 3  # Old\n", ""),
        ("new.py", '"""Explain # this."""\n\ncolor = "# red"\n', ""),
        ("new.py", "#!/usr/bin/env python3\nimport os  # noqa: F401\n", ""),
        ("new.py", "a = b  # type: ignore[name-defined]\n", ""),
        ("new.toml", "a = \"# x\"\nb = '# y'\n", ""),
        ("new.toml", 'a = """\n# Title\n"""\n', ""),
        ("new.yml", "text: |\n  # Title\n  body\n", ""),
        (WORKFLOW, f"- uses: {PIN} # v7.0.1\n", ""),
        ("action.yml", f"- uses: {PIN} # v7.0.1\n", ""),
        ("new.py", "#!/usr/bin/python3.12 -u\n", ""),
        ("new.py", "#!/usr/bin/env -S python3 -u\n", ""),
        ("new.py", "# -*- coding: utf-8 -*-\nimport sys  # noqa:F401\n", ""),
        ("new.py", "# pyright: reportUnusedImport=false\n", ""),
        ("new.yml", f'x: "a\u2028b" {YAMLLINT}', ""),
        ("new.yml", "---\na: 1\n---\nb: 2\n", ""),
        ("new.yml", "name: !custom a\n", ""),
        ("new.yml", f"x: 1  {YAMLLINT}\n", ""),
        ("new.py", "import os  # isort: skip\n", ""),
        ("new.py", "x = 1  # type: ignore[attr-defined, name-defined]\n", ""),
        ("new.md", "# Title\n", ""),
        ("new.py", "# ruff: noqa: E402\n", ""),
        ("new.py", "import sys  # NOQA: E402\n", ""),
        ("new.py", "import sys  #noqa: E402\n", ""),
        ("new.py", "import sys  # noqa:  E402\n", ""),
        ("new.py", "#ruff: NOQA: E402,  F401\n", ""),
        (WORKFLOW, '- uses: "actions/\\\n    checkout@3d3c42e" # v7', ""),
        (WORKFLOW, "- {uses: a/b@abcdef0, env: {A: x # v7\n  }}", "1: # v7"),
        (WORKFLOW, f"- {{uses: {PIN}}} # v7", ""),
        (WORKFLOW, f"- {{uses: {PIN}, # v7\n  name: Test}}", ""),
        (WORKFLOW, f"- {{uses: {PIN}, name: Test}} # v7", "1: # v7"),
        (WORKFLOW, f"- uses: >- # v7\n    {PIN}\n  # v7\n", "3: # v7"),
        (WORKFLOW, f'jobs:\n  x:\n    steps:\n    - uses: "{PIN}" # v7', ""),
        ("action.yml", f"runs:\n  steps:\n    - uses: '{PIN}' # v7\n", ""),
        ("a.yml", "x: >- # A\n  # x\n---\ny: !t z # B", "1: # A\n4: # B"),
        ("b.yml", "x: |\u2028  # x\ny: 1 # A\u0085z: 2 # B", "2: # A\n2: # B"),
        ("new.py", "# encoding: latin-1\n", ""),
        ("new.py", "# vim: set fileencoding=latin-1 :\n", ""),
        ("new.py", "import os  # noqa: F401  # fmt: skip\n", ""),
        ("new.py", "import os  # fmt: skip  # noqa: F401\n", ""),
        ("new.py", "import os  # noqa: F401  #fmt: skip\n", ""),
        ("new.py", "import os  # fmt:skip  # noqa: F401\n", ""),
        ("new.py", "import os  #noqa: F401#fmt:\tskip\n", ""),
        ("new.py", "#fmt:off\nx=1\n# fmt:  on\n", ""),
        ("new.py", "x = 1  # fmt : skip\n", None),
        ("new.py", "x = 1  # noqa  # fmt: skip  # why\n", None),
        ("new.py", "import os  # noqa: F401  # fmt: off\n", None),
        ("new.py", "x = 1  # noqa  # ruff: noqa\n", None),
        ("new.py", "# encoding: utf-8 because we need it\n", None),
        ("new.py", "import os  # noqa: F401 because it starts first\n", None),
        ("new.py", "import os  # noqa: F401  # The app starts first.\n", None),
        ("new.py", "import sys  # ruff: noqa: E402\n", None),
        ("new.py", "import sys  #NOQA: E402 because\n", None),
        ("new.py", "import sys  # noqa: e402\n", None),
        ("new.py", "speed = 1  #! Keep this small.\n", None),
        ("new.py", "speed = 1  # v1.2.3\n", None),
        ("new.py", "speed = 1  # pragma: this is prose\n", None),
        ("new.py", "# coding: utf-8 because we need it\n", None),
        ("new.py", "#! Keep this small.\n", None),
        ("new.py", "#!/usr/bin/env python3 because we need it\n", None),
        ("new.py", "x = 1  # pyright: reportWhatever=false\n", None),
        ("settings.yml", "uses: vendor/config@abcdef0 # v2\n", None),
        ("settings.yaml", "uses: physics # v1\n", None),
        ("settings.yml", "uses: someone/tool@main # v2\n", None),
        ("new.py", "x = 1  # isort: whatever\n", None),
        ("new.py", "x = 1  # type: ignore[keep this small]\n", None),
        ("new.py", "x = 1  # pyright: ignore[keep this small]\n", None),
        ("new.py", "x = 1  # pyright: hello=world\n", None),
    ],
)
def test_files(repo: Path, name: str, text: str, expected: str | None) -> None:
    if expected is None:
        expected = "1: " + text[text.index("#") :].rstrip()
    (repo / name).parent.mkdir(parents=True, exist_ok=True)
    (repo / name).write_text(text)
    check(repo, *(f"{name}:{error}" for error in expected.splitlines()))


@pytest.mark.parametrize("original", [OLD_CODE + "mass = 2\n", EDIT])
def test_reports_the_copy_in_a_new_file(repo: Path, original: str) -> None:
    (repo / "copy.py").write_text(OLD_CODE)
    (repo / "old.py").write_text(original)
    check(repo, "copy.py:1: # Old")


def test_copies_after_a_rename(repo: Path) -> None:
    (repo / "old.py").rename(repo / "middle.py")
    (repo / "old.yaml").unlink()
    check(repo)
    for name in ("a.py", "z.py"):
        (repo / name).write_text(COPY)
    check(repo, "a.py:1: # Old", "z.py:1: # Old")


def test_rename_rechecks_action_version_notes(repo: Path) -> None:
    path = repo / "action.yml"
    path.write_text(f"- uses: {PIN} # v7.0.1\n")
    check(repo)
    git(repo, "commit", "-qm", "Action metadata")
    path.rename(repo / "config.yml")
    check(repo, "config.yml:1: # v7.0.1")


def test_reads_declared_python_encoding(repo: Path) -> None:
    path = repo / "legacy.py"
    source = b"# coding: latin-1\nname = 'caf\xe9'\n"
    path.write_bytes(source)
    check(repo)
    git(repo, "commit", "-qm", "Latin-1 source")
    path.write_bytes(source + b"# caf\xe9\n")
    check(repo, "legacy.py:3: # café")


@pytest.mark.parametrize(
    ("name", "text"),
    [("a.toml", b"a=# x\n"), ("a.yml", b"x: [1\n"), ("a.py", b"x='\xff'\n")],
)
def test_malformed_revisions(repo: Path, name: str, text: bytes) -> None:
    path = repo / name
    path.write_bytes(text)
    result = run_check(repo)
    assert result.returncode == 1
    assert f"Cannot parse {name}" in result.stderr
    git(repo, "commit", "-qm", "Malformed baseline")
    path.write_bytes(b"# Added\n")
    result = run_check(repo)
    assert result.returncode == 1
    assert f"{name}:1: # Added" in result.stderr
    path.write_bytes(b"value = 1\n")
    repaired = run_check(repo)
    assert repaired.returncode == 0
    assert f"Cannot parse base {name}" in repaired.stderr
    path.unlink()
    assert run_check(repo).returncode == 0


@pytest.mark.parametrize(
    ("name", "before", "after", "line"),
    [
        ("note.py", '"""\n# Old\n"""\n', "# Old\n", 1),
        ("note.toml", 's = """\n# Old\n"""\n', "# Old\n", 1),
        ("note.yml", "s: |\n  # Old\n", "s: null\n  # Old\n", 2),
        ("note.py", "x=1\n" + OLD_CODE, OLD_CODE + "x=1\n" + OLD_CODE, 1),
        ("note.py", OLD_CODE, "mass = 1  # Old\n" + OLD_CODE, 1),
        ("note.py", OLD_CODE + "steps = 3\n", EDIT + "steps = 3\n" + COPY, 3),
        ("note.py", OLD_CODE, EDIT + COPY, 2),
        ("note.py", OLD_CODE, COPY + EDIT, 1),
        ("note.py", '# Old\ns = """\n# Old\n"""\n', "# Old\n# Old\n", 2),
    ],
)
def test_reports_new_copies(
    repo: Path, name: str, before: str, after: str, line: int
) -> None:
    (repo / name).write_text(before)
    git(repo, "add", name)
    git(repo, "commit", "-qm", "Before edit")
    (repo / name).write_text(after)
    check(repo, f"{name}:{line}: # Old")
