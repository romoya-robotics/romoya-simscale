"""Fail if a change adds comments to Python, TOML, or YAML files."""

import argparse
import io
import os
import re
import subprocess
import sys
import tomllib
from collections import Counter
from collections.abc import Iterable
from difflib import SequenceMatcher
from pathlib import Path
from tokenize import COMMENT, TokenError, detect_encoding, generate_tokens
from typing import Protocol

import yaml
from yaml import SafeLoader, YAMLError
from yaml import tokens as yt
from yaml.nodes import MappingNode, Node, ScalarNode, SequenceNode

CHECKED_FILES = ("*.py", "*.toml", "*.yaml", "*.yml")
SHEBANG = re.compile(
    r"#![ \t]*/(?:[\w.+-]+/)*(?:env (?:-S )?)?"
    r"python(?:\d+(?:\.\d+)*)?(?: -[a-zA-Z0-9]+)*"
)
ENCODING = re.compile(
    r"#\s*(?:(?:-\*- )?(?:en)?coding[:=][ \t]*[\w.-]+(?: -\*-)?"
    r"|vim:\s*set\s+fileencoding=[\w.-]+\s*:)\s*",
    re.ASCII,
)
CODE = r"[A-Z]+[0-9]+"
CODES = rf"{CODE}((,[ \t]*|[ \t]+){CODE})*,?"
NOQA = rf"(?i:noqa)([ \t]*:[ \t]*{CODES})?[ \t]*"
FILE_DIRECTIVE = re.compile(
    rf"#[ \t]*ruff:[ \t]*{NOQA}|# pyright: (basic|strict|standard"
    r"|report[A-Z]\w*=(true|false|error|warning|information|none))"
)
RULES = r"\[[\w-]+(, ?[\w-]+)*\]"
INLINE_DIRECTIVE = re.compile(
    rf"#[ \t]*{NOQA}|# ((type|pyright): ignore({RULES})?"
    r"|fmt: skip"
    r"|isort: (off|on|skip|skip_file|split|dont-add-imports)"
    r"|pragma: no cover)[ \t]*"
)
ACTION_REF = re.compile(r"[\w.-]+/[\w./-]+@[a-fA-F0-9]{7,40}")
ACTION_VERSION = re.compile(r"# v\d+(\.\d+)*")
FLOW_ENDS = yt.FlowEntryToken, yt.FlowMappingEndToken, yt.FlowSequenceEndToken
YAML_SEPARATOR = re.compile(r"[\x85\u2028\u2029]")
YAML_COMMENT = re.compile(r"#[^\n]*")
YAMLLINT = re.compile(r"# yamllint (disable(-line)?|enable)( rule:[\w-]+)*")
TOML_TOKEN = re.compile(
    r'"""(?:\\.|[^"\\]|"(?!""))*"{3,5}'
    r"""|'''(?:[^']|'(?!''))*'{3,5}"""
    r"""|"(?:\\.|[^"\\])*"|'[^']*'|#[^\n]*""",
    re.DOTALL,
)


def git(*args: str) -> bytes:
    """Return the output of a Git command."""
    return subprocess.check_output(["git", *args])


def python_comments(text: str, cookie_line: int) -> dict[int, str]:
    """Map line numbers to the comments in Python code."""
    comments: dict[int, str] = {}
    for token in generate_tokens(io.StringIO(text).readline):
        if token.type != COMMENT:
            continue
        line, column = token.start
        value = token.string
        if token.start == (1, 0) and SHEBANG.fullmatch(value):
            continue
        if not token.line[:column].strip():
            if line == cookie_line and ENCODING.fullmatch(value):
                continue
            if FILE_DIRECTIVE.fullmatch(value):
                continue
        if value in {"# fmt: off", "# fmt: on"}:
            continue
        parts = re.split(r"[ \t](?=#)", value)
        if not all(map(INLINE_DIRECTIVE.fullmatch, parts)):
            comments[line] = value
    return comments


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
        self, stream: str, loader: type[SafeLoader], /
    ) -> Iterable[yt.Token]: ...

    def compose_all(
        self, stream: str, loader: type[SafeLoader], /
    ) -> Iterable[Node]: ...


def pin_ends(node: Node, *path: str) -> Iterable[int]:
    """Yield the end offsets of pinned action references."""
    if not path:
        if isinstance(node, ScalarNode) and ACTION_REF.fullmatch(node.value):
            yield node.end_mark.index
    elif isinstance(node, SequenceNode) and path[0] == "[]":
        for item in node.value:
            if item.start_mark.index >= node.start_mark.index:
                yield from pin_ends(item, *path[1:])
    elif isinstance(node, MappingNode):
        for key, value in node.value:
            if value.start_mark.index < key.end_mark.index:
                continue
            if path[0] in ("*", key.value):
                yield from pin_ends(value, *path[1:])


def yaml_comments(
    path: str, text: str, parser: YamlParser = yaml
) -> dict[int, str]:
    """Find comments between YAML tokens and on block scalar headers."""
    pins: set[int] = set()
    for root in parser.compose_all(text, SafeLoader):
        if path.startswith(".github/workflows/"):
            pins.update(pin_ends(root, "jobs", "*", "uses"))
            pins.update(pin_ends(root, "jobs", "*", "steps", "[]", "uses"))
        elif Path(path).name in {"action.yml", "action.yaml"}:
            pins.update(pin_ends(root, "runs", "steps", "[]", "uses"))
        else:
            continue
        pins.update(pin_ends(root, "[]", "uses"))
    tokens = parser.scan(text, SafeLoader)
    text = YAML_SEPARATOR.sub("\n", text)
    comments: dict[int, str] = {}
    start, line, version_line = 0, 1, 0
    for token in tokens:
        end = token.start_mark.index
        scalar = isinstance(token, yt.ScalarToken)
        pin = scalar and token.end_mark.index in pins
        block = scalar and token.style in ("|", ">")
        if block:
            version_line = token.start_mark.line + 1 if pin else 0
            newline = text.find("\n", end)
            end = len(text) if newline == -1 else newline
        for match in YAML_COMMENT.finditer(text, start, end):
            line += text.count("\n", start, match.start())
            if not (
                (line == version_line and ACTION_VERSION.fullmatch(match[0]))
                or YAMLLINT.fullmatch(match[0])
            ):
                comments[line] = match[0]
            start = match.end()
        start, line = token.end_mark.index, token.end_mark.line + 1
        if not isinstance(token, FLOW_ENDS):
            version_line = line if pin and not block else 0
    return comments


def find_comments(
    path: str, data: bytes, *, base: bool = False
) -> tuple[str, dict[int, str]]:
    """Decode source and map line numbers to comments that no tool reads."""
    try:
        if path.endswith(".py"):
            encoding, lines = detect_encoding(io.BytesIO(data).readline)
            text = io.TextIOWrapper(io.BytesIO(data), encoding=encoding).read()
            return text, python_comments(text, len(lines))
        text = io.TextIOWrapper(io.BytesIO(data), encoding="utf-8").read()
        if path.endswith(".toml"):
            return text, toml_comments(text)
        return text, yaml_comments(path, text)
    except (SyntaxError, ValueError, LookupError, TokenError, YAMLError) as e:
        if base:
            sys.stderr.write(f"Cannot parse base {path}: {e}\n")
            return "", {}
        sys.exit(f"Cannot parse {path}: {e}")


def git_locations(
    path: str, text: str, comments: dict[int, str]
) -> Iterable[tuple[str, int, str]]:
    """Map multiple YAML lines to one Git line when separators are Unicode."""
    physical = None
    if path.endswith((".yaml", ".yml")) and YAML_SEPARATOR.search(text):
        physical = [
            number
            for number, line in enumerate(text.split("\n"), 1)
            for _ in YAML_SEPARATOR.split(line)
        ]
    for line, comment in comments.items():
        yield path, physical[line - 1] if physical else line, comment


def comment_changes(
    old_path: str, before: bytes, path: str, after: bytes
) -> tuple[Counter[str], Iterable[tuple[str, int, str]]]:
    """Return removed comment counts and the locations of extra copies."""
    left_text, old = find_comments(old_path, before, base=True)
    right_text, new = find_comments(path, after)
    previous = Counter(old.values())
    current = Counter(new.values())
    removed = previous - current
    extra = current - previous
    if not extra:
        return removed, ()
    candidates = {i: c for i, c in new.items() if c in extra}
    originals = {i: c for i, c in old.items() if c in extra}
    if not originals:
        return removed, git_locations(path, right_text, candidates)

    def lines(name: str, text: str) -> list[str]:
        if name.endswith((".yaml", ".yml")):
            text = YAML_SEPARATOR.sub("\n", text)
        return text.split("\n")

    left = lines(old_path, left_text)
    right = lines(path, right_text)
    blocks = SequenceMatcher(None, left, right).get_matching_blocks()
    for a, b, size in blocks:
        for i in range(a + 1, a + size + 1):
            j = i + b - a
            if i in originals and candidates.get(j) == originals[i]:
                del originals[i]
                del candidates[j]

    def similarity(i: int, j: int) -> tuple[float, int]:
        source = left[i - 1].removesuffix(old[i]).strip()
        target = right[j - 1].removesuffix(new[j]).strip()
        return SequenceMatcher(None, source, target).ratio(), -abs(i - j)

    for i, comment in originals.items():
        _, retained = max(
            (similarity(i, j), j)
            for j, value in candidates.items()
            if value == comment
        )
        del candidates[retained]
    return removed, git_locations(path, right_text, candidates)


def main() -> None:
    """Compare the checkout with the commit where it left the base."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", help="branch or commit to compare with")
    base = git("merge-base", parser.parse_args().base, "HEAD").decode().strip()
    options = ("--name-status", "--find-renames", "-z")
    diff = git("diff", *options, base, "--", *CHECKED_FILES)
    fields = iter(os.fsdecode(diff).split("\0")[:-1])

    moved: Counter[str] = Counter()
    added: list[tuple[str, int, str]] = []
    for status in fields:
        old_path = next(fields)
        path = next(fields) if status.startswith("R") else old_path
        before = b"" if status == "A" else git("show", f"{base}:{old_path}")
        after = b"" if status == "D" else Path(path).read_bytes()
        removed, extra = comment_changes(old_path, before, path, after)
        moved.update(removed)
        added.extend(extra)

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
