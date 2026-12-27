"""Fail if a change adds comments to Python, TOML, or YAML files."""

import argparse
import io
import re
import subprocess
import sys
import tokenize
import tomllib
from collections import Counter
from pathlib import Path

import yaml

CHECKED_FILES = ("*.py", "*.toml", "*.yaml", "*.yml")
CODES = r"[A-Z]+\d+(, ?[A-Z]+\d+)*"
RULES = r"\[[\w, -]+\]"
TOOL_COMMENT = re.compile(
    rf"# ((ruff: )?noqa(: {CODES})?|type: ignore({RULES})?"
    rf"|pyright: (basic|strict|ignore({RULES})?|\w+=\w+)"
    r"|fmt: (off|on|skip)|isort: \w+|pragma: no cover)"
)
ACTION_VERSION = re.compile(r"[\s-]*uses: \S+ # v\d+(\.\d+)*")
HUNK = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@", re.MULTILINE)


def git(*args: str) -> str:
    """Return the output of a Git command."""
    return subprocess.run(
        ["git", *args], check=True, stdout=subprocess.PIPE, encoding="utf-8"
    ).stdout


def python_comments(text: str) -> dict[int, str]:
    """Map line numbers to the comments in Python code."""
    return {
        token.start[0]: token.string
        for token in tokenize.generate_tokens(io.StringIO(text).readline)
        if token.type == tokenize.COMMENT
        and not TOOL_COMMENT.fullmatch(token.string)
        and not (token.start == (1, 0) and token.string.startswith("#!"))
    }


def config_comments(path: str, text: str) -> dict[int, str]:
    """Map line numbers to the text that TOML or YAML parsers ignore."""

    def parse(source: str) -> str:
        if path.endswith(".toml"):
            return repr(tomllib.loads(source))
        return repr(yaml.safe_load(source))

    data = parse(text)
    lines = text.split("\n")
    comments: dict[int, str] = {}
    for index, line in enumerate(lines):
        if ACTION_VERSION.fullmatch(line):
            continue
        for mark in re.finditer("#", line):
            shortened = [*lines[:index], line[: mark.start()]]
            try:
                ignored = data == parse(
                    "\n".join([*shortened, *lines[index + 1 :]])
                )
            except (ValueError, yaml.YAMLError):
                continue
            if ignored:
                comments[index + 1] = line[mark.start() :]
                break
    return comments


def find_comments(path: str, text: str) -> dict[int, str]:
    """Map line numbers to the comments that no tool reads."""
    try:
        if path.endswith(".py"):
            return python_comments(text)
        return config_comments(path, text)
    except (SyntaxError, ValueError, tokenize.TokenError, yaml.YAMLError) as e:
        sys.exit(f"Cannot parse {path}: {e}")


def changed_lines(base: str, path: str) -> tuple[set[int], set[int]]:
    """Return the removed and the added line numbers of a file."""
    removed: set[int] = set()
    added: set[int] = set()
    diff = git(
        "diff", "-U0", "--no-renames", "--no-ext-diff", base, "--", path
    )
    for hunk in HUNK.finditer(diff):
        old, old_count, new, new_count = (int(n or 1) for n in hunk.groups())
        removed.update(range(old, old + old_count))
        added.update(range(new, new + new_count))
    return removed, added


def main() -> None:
    """Compare the checkout with the commit where it left the base."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", help="branch or commit to compare with")
    base = git("merge-base", parser.parse_args().base, "HEAD").strip()
    options = ("--name-only", "--no-renames", "-z")
    paths = git("diff", *options, base, "--", *CHECKED_FILES).split("\0")[:-1]

    moved: Counter[str] = Counter()
    added: list[tuple[str, int, str]] = []
    for path in paths:
        old_lines, new_lines = changed_lines(base, path)
        if old_lines:
            old = find_comments(path, git("show", f"{base}:{path}"))
            moved.update(old[line] for line in old_lines & old.keys())
        if new_lines:
            new = find_comments(path, Path(path).read_text(encoding="utf-8"))
            added += [
                (path, line, new[line])
                for line in sorted(new_lines & new.keys())
            ]

    errors: list[str] = []
    for path, line, comment in added:
        if moved[comment]:
            moved[comment] -= 1
        else:
            errors.append(f"{path}:{line}: {comment}")
    if errors:
        sys.exit("\n".join([*errors, "Remove these comments. See AGENTS.md."]))


if __name__ == "__main__":
    main()
