import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parents[1] / "scripts" / "check_comments.py"
OLD_CODE = "speed = 1  # Old reason.\n"
OLD_CONFIG = "# Old heading.\nname: pot\n"


def git(repo: Path, *args: str) -> None:
    identity = ("-c", "user.name=Test", "-c", "user.email=test@example.com")
    subprocess.run(["git", *identity, *args], cwd=repo, check=True)


def run_check(repo: Path) -> subprocess.CompletedProcess[str]:
    git(repo, "add", "--all")
    return subprocess.run(
        [sys.executable, str(SCRIPT), "HEAD"],
        cwd=repo,
        capture_output=True,
        text=True,
        check=False,
    )


def check(repo: Path, *errors: str) -> None:
    result = run_check(repo)
    assert result.returncode == int(bool(errors)), result.stderr
    expected = (
        [*errors, "Remove these comments. See AGENTS.md."] if errors else []
    )
    assert result.stderr.splitlines() == expected


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    git(tmp_path, "init", "--quiet")
    (tmp_path / "old.py").write_text(OLD_CODE)
    (tmp_path / "old.yaml").write_text(OLD_CONFIG)
    git(tmp_path, "add", "--all")
    git(tmp_path, "commit", "--quiet", "--message", "Base")
    return tmp_path


@pytest.mark.parametrize(
    ("name", "text", "line"),
    [
        ("old.py", OLD_CODE + "# New reason.\nmass = 2\n", 2),
        ("new.py", "mass = 2  # New reason.\n", 1),
        ("new.toml", 'a = "x"\n# New reason.\n', 2),
        ("old.yaml", OLD_CONFIG + "size: 2  # New reason.\n", 3),
        ("new.toml", 'a = """\n# text\n"""" # New reason.\n', 3),
        ("new.yml", 'x: "a\u2028b" # New reason.', 1),
        ("new.yml", 'x: "a\u0085b"\ny: 1 # New reason.\n', 2),
        ("new.yml", 'x: "a\u2029b" # New reason.\n', 1),
        ("new.yml", "url: a#b  # New reason.\n", 1),
        ("new.yml", "a: 1\nb: don't  # New reason.\n", 2),
        ("new.toml", 'a = "x\\"y"# New reason.\n', 1),
    ],
)
def test_reports_a_new_comment(
    repo: Path, name: str, text: str, line: int
) -> None:
    (repo / name).write_text(text)
    check(repo, f"{name}:{line}: # New reason.")


@pytest.mark.parametrize(
    "original", [OLD_CODE + "mass = 2\n", "speed = 2  # Old reason.\n"]
)
def test_reports_the_copy_in_a_new_file(repo: Path, original: str) -> None:
    (repo / "copy.py").write_text(OLD_CODE)
    (repo / "old.py").write_text(original)
    check(repo, "copy.py:1: # Old reason.")


def test_reports_copies_on_both_sides_of_a_rename(repo: Path) -> None:
    (repo / "old.py").rename(repo / "middle.py")
    for name in ("a.py", "z.py"):
        (repo / name).write_text("mass = 9  # Old reason.\n")
    check(repo, "a.py:1: # Old reason.", "z.py:1: # Old reason.")


def test_rename_rechecks_action_version_notes(repo: Path) -> None:
    path = repo / "action.yml"
    path.write_text("- uses: actions/checkout@3d3c42e # v7.0.1\n")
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
    [
        ("broken.toml", b"a = # New reason.\n"),
        ("broken.yml", b"x: [1, 2\n"),
        ("broken.py", b"x = '\xff'\n"),
    ],
)
def test_names_unreadable_file(repo: Path, name: str, text: bytes) -> None:
    (repo / name).write_bytes(text)
    result = run_check(repo)
    assert result.returncode == 1
    assert f"Cannot parse {name}" in result.stderr


@pytest.mark.parametrize(
    ("name", "text"),
    [
        ("old.py", "speed = 3  # Old reason.\n"),
        ("new.py", '"""Explain # this."""\n\ncolor = "# red"\n'),
        ("new.py", "#!/usr/bin/env python3\nimport os  # noqa: F401\n"),
        ("new.py", "a = b  # type: ignore[name-defined]\n"),
        ("new.toml", "a = \"# x\"\nb = '# y'\n"),
        ("new.toml", 'a = """\n# Title\n"""\n'),
        ("new.yml", "text: |\n  # Title\n  body\n"),
        (
            ".github/workflows/build.yml",
            "- uses: actions/checkout@3d3c42e # v7.0.1\n",
        ),
        ("action.yml", "- uses: actions/checkout@3d3c42e # v7.0.1\n"),
        ("new.py", "#!/usr/bin/python3.12 -u\n"),
        ("new.py", "#!/usr/bin/env -S python3 -u\n"),
        ("new.py", "# -*- coding: utf-8 -*-\nimport sys  # noqa:F401\n"),
        ("new.py", "# pyright: reportUnusedImport=false\n"),
        (
            "new.yml",
            'title: "a\u2028b" # yamllint disable-line rule:line-length',
        ),
        ("new.yml", "---\na: 1\n---\nb: 2\n"),
        ("new.yml", "name: !custom a\n"),
        ("new.yml", "x: 1  # yamllint disable-line rule:line-length\n"),
        ("new.py", "import os  # isort: skip\n"),
        ("new.py", "x = 1  # type: ignore[attr-defined, name-defined]\n"),
        ("new.md", "# Title\n"),
    ],
)
def test_accepts_no_new_comments(repo: Path, name: str, text: str) -> None:
    (repo / name).parent.mkdir(parents=True, exist_ok=True)
    (repo / name).write_text(text)
    check(repo)


def test_accepts_a_moved_or_deleted_comment(repo: Path) -> None:
    (repo / "old.py").rename(repo / "moved.py")
    (repo / "old.yaml").unlink()
    check(repo)


@pytest.mark.parametrize(
    ("name", "before", "after", "line"),
    [
        ("note.py", '"""\n# Title\n"""\n', "# Title\n", 1),
        ("note.toml", 's = """\n# Title\n"""\n', "# Title\n", 1),
        ("note.yml", "s: |\n  # Title\n", "s: null\n  # Title\n", 2),
    ],
)
def test_reports_text_that_becomes_a_comment(
    repo: Path, name: str, before: str, after: str, line: int
) -> None:
    (repo / name).write_text(before)
    git(repo, "add", name)
    git(repo, "commit", "-qm", "String value")
    (repo / name).write_text(after)
    check(repo, f"{name}:{line}: # Title")


@pytest.mark.parametrize(
    ("original", "edited", "copy_line"),
    [
        ("mass = 1\n" + OLD_CODE, OLD_CODE + "mass = 1\n" + OLD_CODE, 1),
        (OLD_CODE, "mass = 1  # Old reason.\n" + OLD_CODE, 1),
        (
            OLD_CODE + "steps = 3\n",
            "speed = 2  # Old reason.\nsteps = 3\nmass = 4  # Old reason.\n",
            3,
        ),
        (OLD_CODE, "speed = 2  # Old reason.\nmass = 4  # Old reason.\n", 2),
        (OLD_CODE, "mass = 4  # Old reason.\nspeed = 2  # Old reason.\n", 1),
        (
            '# Old reason.\ns = """\n# Old reason.\n"""\n',
            "# Old reason.\n# Old reason.\n",
            2,
        ),
    ],
)
def test_reports_only_the_new_copy(
    repo: Path, original: str, edited: str, copy_line: int
) -> None:
    path = repo / "old.py"
    if original != OLD_CODE:
        path.write_text(original)
        git(repo, "commit", "-qam", "Add context")
    path.write_text(edited)
    check(repo, f"old.py:{copy_line}: # Old reason.")


@pytest.mark.parametrize(
    ("name", "text"),
    [
        ("new.py", "import os  # noqa: F401 because the app starts first\n"),
        ("new.py", "import os  # noqa: F401  # The app starts first.\n"),
        ("new.py", "speed = 1  #! Keep this small.\n"),
        ("new.py", "speed = 1  # v1.2.3\n"),
        ("new.py", "speed = 1  # pragma: this is prose\n"),
        ("new.py", "# coding: utf-8 because we need it\n"),
        ("new.py", "#! Keep this small.\n"),
        ("new.py", "#!/usr/bin/env python3 because we need it\n"),
        ("new.py", "x = 1  # pyright: reportWhatever=false\n"),
        ("settings.yml", "uses: vendor/config@abcdef0 # v2\n"),
        ("settings.yaml", "uses: physics # v1\n"),
        ("settings.yml", "uses: someone/tool@main # v2\n"),
        ("new.py", "x = 1  # isort: whatever\n"),
        ("new.py", "x = 1  # type: ignore[keep this small]\n"),
        ("new.py", "x = 1  # pyright: ignore[keep this small]\n"),
        ("new.py", "x = 1  # pyright: hello=world\n"),
    ],
)
def test_rejects_fake_directives(repo: Path, name: str, text: str) -> None:
    (repo / name).write_text(text)
    comment = text[text.index("#") :].rstrip()
    check(repo, f"{name}:1: {comment}")


def test_reports_yaml_header_but_not_scalar_content(repo: Path) -> None:
    (repo / "text.yml").write_text(
        "text: >- # Heading\n  # Data\n---\nname: !custom a # End\n"
    )
    check(repo, "text.yml:1: # Heading", "text.yml:4: # End")


def test_yaml_separators_preserve_git_lines(repo: Path) -> None:
    (repo / "notes.yml").write_text(
        "a: |\u2028  # literal\nb: 1 # first\u0085c: 2 # second\n"
    )
    check(repo, "notes.yml:2: # first", "notes.yml:2: # second")
