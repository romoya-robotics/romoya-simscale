"""Verify OpenArm files against the rights holders' approved versions."""

import hashlib
import re
import stat
import tomllib
from collections.abc import Iterator, KeysView
from pathlib import Path, PureWindowsPath
from typing import TypeGuard

_FIELDS = {"rights_holder", "license", "source", "approved_sha256"}
_SOURCE = re.compile(
    r"https://(?=[^/]{1,253}/)(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+"
    r"(?!(?:localhost|local|internal|lan)/)[a-z]{2,63}/"
    r"(?:[a-z0-9._~!$&'()*+,;=:@/-]|%[a-f0-9]{2})+",
    re.IGNORECASE | re.ASCII,
)


def _table(value: object) -> TypeGuard[dict[str, object]]:
    return isinstance(value, dict)


def _problems(entry: object, actual: str) -> Iterator[str]:
    if not _table(entry):
        yield f"expected an approval table, got {type(entry).__name__}"
        entry = {}
    for key in sorted(entry.keys() - _FIELDS):
        yield f"remove unexpected field {key!r}"
    for key in ("rights_holder", "license"):
        value = entry.get(key)
        if (
            not isinstance(value, str)
            or not value.strip()
            or not value.isprintable()
        ):
            yield f"{key} {value!r}: supply nonblank printable text"

    source = entry.get("source")
    if not isinstance(source, str) or not _SOURCE.fullmatch(source):
        reason = "missing" if source is None else "invalid"
        yield (
            f"{reason} source: supply a public HTTPS file URL with a DNS "
            "name up to 253 characters and no credentials, port, query or "
            "fragment"
        )
        source = None
    version = entry.get("approved_sha256")
    if not isinstance(version, str) or not re.fullmatch(
        "[0-9a-f]{64}", version
    ):
        yield f"approved_sha256 {version!r}: supply 64 lowercase hex digits"
        version = "unknown"
    if actual == "unverified":
        yield f"expected SHA-256 {version}. Restore read access to verify it"
    elif actual != version:
        remedy = f"Get the file from {source}" if source else "Fix the source"
        yield f"expected SHA-256 {version}, found {actual}. {remedy}"


def _reject_links(path: Path) -> None:
    for part in (*reversed(path.parents), path):
        if part.is_symlink():
            raise ValueError(f"replace symlink {part} with a local copy")


def _inventory(
    root: Path,
    names: KeysView[str],
    errors: list[str],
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
        try:
            mode = path.lstat().st_mode
            if stat.S_ISDIR(mode):
                pending.extend(path.iterdir())
                if name in names:
                    found[name] = "directory"
            elif stat.S_ISLNK(mode):
                found[name] = "symlink"
            elif not stat.S_ISREG(mode):
                found[name] = "special file"
            elif name not in names:
                found[name] = "unapproved file"
            else:
                with path.open("rb") as stream:
                    digest = hashlib.file_digest(stream, "sha256")
                    found[name] = digest.hexdigest()
        except OSError as error:
            errors.append(f"{name!r}: make this path readable ({error})")
            for key in names:
                if key == name or key.startswith(name + "/"):
                    found[key] = "unverified"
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
        raise ValueError(
            f"{manifest}: supply a readable TOML manifest ({error})"
        ) from error
    if not entries:
        raise ValueError(f"{manifest}: supply at least one approved file")

    errors: list[str] = []
    found = _inventory(root, entries.keys(), errors)
    errors.extend(
        f"{name!r}: {found[name]}. Supply only approved regular files"
        for name in sorted(found.keys() - entries.keys())
    )
    for name, entry in entries.items():
        path = Path(name)
        if (
            not name.strip()
            or not path.parts
            or path.anchor
            or PureWindowsPath(name).drive
            or ".." in path.parts
            or str(path) != name
            or "\\" in name
            or not name.isprintable()
        ):
            errors.append(f"{name!r}: supply a canonical relative file path")
        errors.extend(
            f"{name!r}: {problem}"
            for problem in _problems(entry, found.get(name, "missing"))
        )
    if errors:
        raise ValueError(f"{manifest}:\n" + "\n".join(errors))
