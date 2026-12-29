"""Read and write regular evaluation files without waiting on pipes."""

import errno
import os
from pathlib import Path
from stat import S_ISREG


def check_file(path: Path) -> None:
    try:
        info = path.stat()
    except FileNotFoundError:
        return
    if not S_ISREG(info.st_mode):
        raise ValueError(f"Expected a regular evaluation file: {path}")


def regular_opener(path: str, flags: int) -> int:
    try:
        fd = os.open(path, flags | getattr(os, "O_NONBLOCK", 0), 0o666)
    except OSError as exc:
        if exc.errno == errno.ENXIO:
            check_file(Path(path))
        raise
    try:
        if not S_ISREG(os.fstat(fd).st_mode):
            raise ValueError(f"Expected a regular evaluation file: {path}")
    except BaseException:
        os.close(fd)
        raise
    return fd


def read_text(path: Path) -> str:
    with open(path, opener=regular_opener) as stream:
        return stream.read()


def write_text(path: Path, text: str) -> None:
    with open(path, "w", opener=regular_opener) as stream:
        stream.write(text)
