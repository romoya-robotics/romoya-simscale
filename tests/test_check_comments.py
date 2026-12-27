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


def check(repo: Path) -> subprocess.CompletedProcess[str]:
    git(repo, "add", "--all")
    return subprocess.run(
        [sys.executable, str(SCRIPT), "HEAD"],
        cwd=repo,
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    git(tmp_path, "init", "--quiet")
    (tmp_path / "old.py").write_text(OLD_CODE)
    (tmp_path / "old.yaml").write_text(OLD_CONFIG)
    git(tmp_path, "add", "--all")
    git(tmp_path, "commit", "--quiet", "--message", "Base")
    return tmp_path


@pytest.mark.parametrize(
    ("name", "text", "location"),
    [
        ("old.py", OLD_CODE + "# New reason.\nmass = 2\n", "old.py:2:"),
        ("new.py", "mass = 2  # New reason.\n", "new.py:1:"),
        ("new.toml", 'a = "x"\n# New reason.\n', "new.toml:2:"),
        ("old.yaml", OLD_CONFIG + "size: 2  # New reason.\n", "old.yaml:3:"),
        ("new.toml", 'a = """\n# text\n"""" # New reason.\n', "new.toml:3:"),
        ("new.yml", "url: a#b  # New reason.\n", "new.yml:1:"),
        ("new.yml", "a: 1\nb: don't  # New reason.\n", "new.yml:2:"),
        ("new.toml", 'a = "x\\"y"# New reason.\n', "new.toml:1:"),
    ],
)
def test_reports_a_new_comment(
    repo: Path, name: str, text: str, location: str
) -> None:
    (repo / name).write_text(text)
    result = check(repo)
    assert result.returncode == 1
    assert f"{location} # New reason." in result.stderr
    assert "Old" not in result.stderr


@pytest.mark.parametrize(
    "original", [OLD_CODE + "mass = 2\n", "speed = 2  # Old reason.\n"]
)
def test_reports_the_new_copy_of_an_old_comment(
    repo: Path, original: str
) -> None:
    (repo / "copy.py").write_text(OLD_CODE)
    (repo / "old.py").write_text(original)
    result = check(repo)
    assert result.returncode == 1
    assert "copy.py:1: # Old reason." in result.stderr
    assert "old.py" not in result.stderr


@pytest.mark.parametrize(
    ("name", "text"),
    [("broken.toml", "a = # New reason.\n"), ("broken.yml", "x: [1, 2\n")],
)
def test_names_a_file_that_it_cannot_parse(
    repo: Path, name: str, text: str
) -> None:
    (repo / name).write_text(text)
    result = check(repo)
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
        ("new.yml", "- uses: actions/checkout@3d3c42e # v7.0.1\n"),
        ("new.yml", "---\na: 1\n---\nb: 2\n"),
        ("new.yml", "name: !custom a\n"),
        ("new.yml", "x: 1  # yamllint disable-line rule:line-length\n"),
        ("new.py", "import os  # isort: skip\n"),
        ("new.py", "x = 1  # type: ignore[attr-defined, name-defined]\n"),
        ("new.md", "# Title\n"),
    ],
)
def test_accepts_text_that_adds_no_comment(
    repo: Path, name: str, text: str
) -> None:
    (repo / name).write_text(text)
    result = check(repo)
    assert result.returncode == 0, result.stderr


def test_accepts_a_moved_or_deleted_comment(repo: Path) -> None:
    (repo / "old.py").rename(repo / "moved.py")
    (repo / "old.yaml").unlink()
    result = check(repo)
    assert result.returncode == 0, result.stderr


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
    result = check(repo)
    assert result.returncode == 1
    assert f"{name}:{line}: # Title" in result.stderr


def test_reports_exact_copy_above_unchanged_lines(repo: Path) -> None:
    path = repo / "old.py"
    original = "mass = 1\n" + OLD_CODE
    path.write_text(original)
    git(repo, "commit", "-qam", "Add context")
    path.write_text(OLD_CODE + original)
    result = check(repo)
    assert result.returncode == 1
    assert "old.py:1: # Old reason." in result.stderr
    assert "old.py:3:" not in result.stderr


def test_reports_copy_inserted_before_the_original(repo: Path) -> None:
    (repo / "old.py").write_text("mass = 1  # Old reason.\n" + OLD_CODE)
    result = check(repo)
    assert result.returncode == 1
    assert "old.py:1: # Old reason." in result.stderr
    assert "old.py:2:" not in result.stderr


@pytest.mark.parametrize(
    ("name", "text"),
    [
        ("new.py", "import os  # noqa: F401 because the app starts first\n"),
        ("new.py", "import os  # noqa: F401  # The app starts first.\n"),
        ("new.py", "speed = 1  #! Keep this small.\n"),
        ("new.py", "speed = 1  # v1.2.3\n"),
        ("new.py", "speed = 1  # pragma: this is prose\n"),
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
    result = check(repo)
    assert result.returncode == 1
    assert f"{name}:1: #" in result.stderr


def test_reports_yaml_header_but_not_scalar_content(repo: Path) -> None:
    (repo / "text.yml").write_text(
        "text: >- # Heading\n  # Data\n---\nname: !custom a # End\n"
    )
    result = check(repo)
    assert result.returncode == 1
    assert result.stderr.splitlines()[:-1] == [
        "text.yml:1: # Heading",
        "text.yml:4: # End",
    ]
