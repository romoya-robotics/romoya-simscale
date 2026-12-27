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


def test_reports_the_new_copy_of_an_old_comment(repo: Path) -> None:
    (repo / "copy.py").write_text(OLD_CODE)
    (repo / "old.py").write_text(OLD_CODE + "mass = 2\n")
    result = check(repo)
    assert result.returncode == 1
    assert "copy.py:1:" in result.stderr
    assert "old.py" not in result.stderr


@pytest.mark.parametrize(
    "text",
    [
        "import os  # noqa: F401 because the app starts first\n",
        "import os  # noqa: F401  # The app starts first.\n",
        "speed = 1  #! Keep this small.\n",
        "speed = 1  # v1.2.3\n",
        "speed = 1  # pragma: this is prose\n",
    ],
)
def test_reports_prose_that_looks_like_a_tool_comment(
    repo: Path, text: str
) -> None:
    (repo / "new.py").write_text(text)
    assert check(repo).returncode == 1


def test_names_a_file_that_it_cannot_parse(repo: Path) -> None:
    (repo / "broken.toml").write_text("a = # New reason.\n")
    result = check(repo)
    assert result.returncode == 1
    assert "broken.toml" in result.stderr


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
