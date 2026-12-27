"""Fail if a change adds comments to Python, TOML, or YAML files."""

import argparse
import io
import re
import subprocess
import sys
import tokenize
import tomllib
from collections import Counter
from collections.abc import Iterable
from pathlib import Path
from typing import Protocol

import yaml
from yaml.tokens import ScalarToken, Token

CHECKED_FILES = ("*.py", "*.toml", "*.yaml", "*.yml")
HUNK = re.compile(r"^@@ -[0-9,]+ \+(\d+)(?:,(\d+))? @@", re.MULTILINE)
CODES = r"[A-Z]+\d+(, ?[A-Z]+\d+)*"
RULES = r"\[[\w-]+(, ?[\w-]+)*\]"
TOOL_COMMENT = re.compile(
    rf"# ((ruff: )?noqa(: {CODES})?|type: ignore({RULES})?"
    rf"|pyright: (basic|strict|standard|ignore({RULES})?"
    r"|report[A-Z]\w*=(true|false|error|warning|information|none))"
    r"|fmt: (off|on|skip)"
    r"|isort: (off|on|skip|skip_file|split|dont-add-imports)"
    r"|pragma: no cover)"
)
ACTION_VERSION = re.compile(
    r"\s*(-\s+)?uses:\s+[\w.-]+/[\w./-]+@[a-fA-F0-9]{7,40}\s+# v\d+(\.\d+)*"
)
YAML_COMMENT = re.compile(r"#[^\n]*")
YAMLLINT = re.compile(r"# yamllint (disable(-line)?|enable)( rule:[\w-]+)*")
TOML_TOKEN = re.compile(
    r'"""(?:\\.|[^"\\]|"(?!""))*"{3,5}'
    r"""|'''(?:[^']|'(?!''))*'{3,5}"""
    r"""|"(?:\\.|[^"\\])*"|'[^']*'|#[^\n]*""",
    re.DOTALL,
)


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


def toml_comments(text: str) -> dict[int, str]:
    """Skip quoted values and keys after validating the document."""
    tomllib.loads(text)
    comments: dict[int, str] = {}
    start = 0
    line = 1
    for match in TOML_TOKEN.finditer(text):
        if match[0].startswith("#"):
            line += text.count("\n", start, match.start())
            comments[line] = match[0]
            start = match.end()
    return comments


class YamlParser(Protocol):
    def scan(
        self, stream: str, loader: type[yaml.SafeLoader], /
    ) -> Iterable[Token]: ...

    def compose_all(
        self, stream: str, loader: type[yaml.SafeLoader], /
    ) -> Iterable[object]: ...


def yaml_comments(text: str, parser: YamlParser = yaml) -> dict[int, str]:
    """Find comments between YAML tokens and on block scalar headers."""
    for _ in parser.compose_all(text, yaml.SafeLoader):
        pass
    tokens = parser.scan(text, yaml.SafeLoader)
    lines = text.split("\n")
    comments: dict[int, str] = {}
    start = 0
    line = 1
    for token in tokens:
        end = token.start_mark.index
        if isinstance(token, ScalarToken) and token.style in ("|", ">"):
            newline = text.find("\n", end)
            end = len(text) if newline == -1 else newline
        for match in YAML_COMMENT.finditer(text, start, end):
            line += text.count("\n", start, match.start())
            start = match.end()
            if not (
                ACTION_VERSION.fullmatch(lines[line - 1])
                or YAMLLINT.fullmatch(match[0])
            ):
                comments[line] = match[0]
        start = token.end_mark.index
        line = token.end_mark.line + 1
    return comments


def find_comments(path: str, text: str) -> dict[int, str]:
    """Map line numbers to the comments that no tool reads."""
    try:
        if path.endswith(".py"):
            return python_comments(text)
        if path.endswith(".toml"):
            return toml_comments(text)
        return yaml_comments(text)
    except (SyntaxError, ValueError, tokenize.TokenError, yaml.YAMLError) as e:
        sys.exit(f"Cannot parse {path}: {e}")


def added_lines(base: str, path: str) -> set[int]:
    """Locate new copies when a file contains identical comments."""
    diff = git(
        "--literal-pathspecs",
        "diff",
        "-U0",
        "--no-renames",
        "--no-ext-diff",
        base,
        "--",
        path,
    )
    lines: set[int] = set()
    for match in HUNK.finditer(diff):
        start = int(match[1])
        lines.update(range(start, start + int(match[2] or 1)))
    return lines


def main() -> None:
    """Compare the checkout with the commit where it left the base."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", help="branch or commit to compare with")
    base = git("merge-base", parser.parse_args().base, "HEAD").strip()
    options = ("--name-status", "--no-renames", "-z")
    diff = git("diff", *options, base, "--", *CHECKED_FILES).split("\0")[:-1]

    moved: Counter[str] = Counter()
    added: list[tuple[str, int, str]] = []
    for status, path in zip(diff[::2], diff[1::2], strict=True):
        before = "" if status == "A" else git("show", f"{base}:{path}")
        after = "" if status == "D" else Path(path).read_text(encoding="utf-8")
        old = Counter(find_comments(path, before).values())
        new = find_comments(path, after)
        current = Counter(new.values())
        moved.update(old - current)
        extra = current - old
        if not extra:
            continue
        changed: set[int] = set()
        if old.keys() & extra.keys():
            changed = added_lines(base, path)
        for line in sorted(new, key=lambda n: n not in changed):
            comment = new[line]
            if extra[comment]:
                added.append((path, line, comment))
                extra[comment] -= 1

    errors: list[str] = []
    for path, line, comment in sorted(added):
        if moved[comment]:
            moved[comment] -= 1
        else:
            errors.append(f"{path}:{line}: {comment}")
    if errors:
        sys.exit("\n".join([*errors, "Remove these comments. See AGENTS.md."]))


if __name__ == "__main__":
    main()
