"""Verify OpenArm files against the rights holders' approved versions."""

import hashlib
import re
import stat
import tomllib
from collections.abc import Iterator, KeysView
from pathlib import Path, PureWindowsPath
from typing import TypeGuard
from urllib.parse import unquote

from pydantic import AnyHttpUrl

_DIGEST = re.compile("[0-9a-f]{64}")
_FIELDS = {"rights_holder", "license", "source", "approved_sha256"}
_SOURCE = re.compile(
    r"https://(?=[^/]{1,253}/)(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+"
    r"(?!(?:localhost|local|internal|lan|invalid|example|onion|alt|test|arpa|"
    r"corp|home|private|intranet|mail|localdomain)/)"
    r"(?:[a-z]{2,63}|xn--[a-z0-9][a-z0-9-]{0,57}[a-z0-9])/"
    r"(?:[a-z0-9._~!$&'()*+,;=:@/-]|%[a-f0-9]{2})+",
    re.IGNORECASE | re.ASCII,
)


def _valid_source(value: object) -> TypeGuard[str]:
    if not isinstance(value, str) or not _SOURCE.fullmatch(value):
        return False
    try:
        AnyHttpUrl(value)
    except ValueError:
        return False
    return "//" not in unquote(value.partition("://")[2])


def _table(value: object) -> TypeGuard[dict[str, object]]:
    return isinstance(value, dict)


def _describe(value: object) -> str:
    if value is None:
        return "missing"
    if isinstance(value, str) and re.search(r"(^|[\s:])//|//[^/]*@", value):
        return "URL (redacted)"
    if isinstance(value, (dict, list)):
        return "table" if isinstance(value, dict) else "array"
    if isinstance(value, int) and value.bit_length() > 64:
        return f"{value.bit_length()}-bit integer"
    return repr(value) if isinstance(value, str) else str(value)


def _problems(entry: object, actual: str) -> Iterator[str]:
    if not _table(entry):
        yield f"expected an approval table, got {_describe(entry)}"
        entry = {}
    for key in sorted(entry.keys() - _FIELDS):
        remedy = f"remove unexpected field {_describe(key)}"
        if _table(entry[key]) and not entry.keys() & _FIELDS:
            remedy += " or quote the full path"
        yield remedy
    for key in ("rights_holder", "license"):
        value = entry.get(key)
        if isinstance(value, str) and value.isprintable() and value.strip():
            continue
        yield f"{key} {_describe(value)}: supply nonblank printable text"

    source = entry.get("source")
    if not _valid_source(source):
        reason = "invalid" if isinstance(source, str) else _describe(source)
        if isinstance(source, str) and source.strip() != source:
            reason = "has surrounding whitespace"
        yield (
            f"source {reason}: supply a public HTTPS file URL with a DNS "
            "name up to 253 characters and no credentials, port, query or "
            "fragment. Use Punycode and percent-encode spaces and other "
            "disallowed characters. Avoid embedded URLs or double slashes"
        )
        source = None
    version = entry.get("approved_sha256")
    if not isinstance(version, str) or not _DIGEST.fullmatch(version):
        yield (
            f"approved_sha256 {_describe(version)}, found {actual}. Supply "
            "the rights holder's approved SHA-256 as 64 lowercase hex digits"
        )
        if not _DIGEST.fullmatch(actual) and actual != "unverified" and source:
            yield f"Get the approved file from {source}"
    elif actual == "unverified":
        yield f"expected SHA-256 {version}. Fix the path error above and retry"
    elif actual != version:
        remedy = f"Get the file from {source}" if source else "Fix the source"
        yield f"expected SHA-256 {version}, found {actual}. {remedy}"


def _reject_links(path: Path) -> None:
    for part in (*reversed(path.parents), path):
        if part.is_symlink():
            raise ValueError(f"replace symlink {part} with a local copy")


def _inventory(
    root: Path, names: KeysView[str], errors: list[str],
) -> dict[str, str]:
    found: dict[str, str] = {}
    try:
        _reject_links(root)
        pending = list(root.iterdir())
    except FileNotFoundError:
        return found
    except (OSError, ValueError) as error:
        errors.append(f"{root}: supply a readable release directory ({error})")
        return dict.fromkeys(names, "unverified")
    while pending:
        path = pending.pop()
        name = str(path.relative_to(root))
        mode = 0
        try:
            mode = path.lstat().st_mode
            if stat.S_ISDIR(mode):
                if name in names:
                    found[name] = "directory"
                pending.extend(path.iterdir())
            elif stat.S_ISLNK(mode):
                found[name] = "symlink"
            elif not stat.S_ISREG(mode):
                found[name] = "special file"
            else:
                with path.open("rb") as f:
                    found[name] = hashlib.file_digest(f, "sha256").hexdigest()
        except OSError as error:
            why = error.strerror or str(error)
            if stat.S_ISREG(mode) and name not in names:
                found[name] = f"unreadable file ({why})"
                continue
            errors.append(f"{_describe(name)}: make this path readable: {why}")
            for key in (name,) if stat.S_ISREG(mode) else names:
                if key == name or key.startswith(name + "/"):
                    found.setdefault(key, "unverified")
    return found


def check_release(manifest: Path, root: Path) -> None:
    """Check every staged or installed file without launching the simulator."""
    try:
        _reject_links(manifest)
        if not manifest.is_file():
            raise ValueError("missing or not a regular file")
        with manifest.open("rb") as stream:
            entries = tomllib.load(stream)
    except (OSError, ValueError, RecursionError) as error:
        reason = str(error)
        if "//" in reason:
            reason = re.sub(r"""[('"].*[)'"] """, "URL (redacted) ", reason)
        message = f"{manifest}: supply a readable TOML manifest ({reason})"
        raise ValueError(message) from None
    errors: list[str] = []
    if not entries:
        errors.append("supply at least one approved file")
    found = _inventory(root, entries.keys(), errors)
    errors.extend(
        f"{_describe(name)}: expected no file, found {found[name]}. "
        "Check the manifest path or exclude this file"
        for name in sorted(found.keys() - entries.keys())
    )
    for name, entry in entries.items():
        path, label = Path(name), _describe(name)
        if (
            not name.strip()
            or {"", ".", ".."}.intersection(name.split("/"))
            or PureWindowsPath(name).drive
            or "\\" in name
            or not name.isprintable()
        ):
            errors.append(
                f"{label}: use a canonical, printable, nonblank relative path "
                "with / separators. Omit empty, '.' and '..' components, "
                "backslashes and drive prefixes")
        for parent in path.parents:
            if parent.parts and str(parent) in entries:
                conflict = f"{label} conflicts with {_describe(str(parent))}"
                errors.append(f"{conflict}. Correct the manifest paths")
                break
        errors.extend(
            f"{label}: {problem}"
            for problem in _problems(entry, found.get(name, "missing"))
        )
    if errors:
        raise ValueError(f"{manifest}:\n" + "\n".join(errors))
