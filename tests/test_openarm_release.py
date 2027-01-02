import hashlib
import json
import os
import re
import subprocess
import sys
from importlib import import_module
from pathlib import Path
from unittest.mock import patch

import pytest

from simscale.robot.openarm_release import check_release

SOURCE = "https://example.org/release"
DIGEST = hashlib.sha256(b"approved").hexdigest()
ENTRY = f"""["robot.usdc"]
rights_holder = "Example"
license = "MIT"
source = "{SOURCE}"
approved_sha256 = "{DIGEST}"
"""


def rejection(manifest: Path, root: Path, match: str | None = None) -> str:
    with pytest.raises(ValueError) as exc:
        check_release(manifest, root)
    message = str(exc.value).removeprefix(f"{manifest}:")
    assert match is None or re.search(match, message), message
    return message


def test_release_reports_every_mismatch(tmp_path: Path) -> None:
    manifest, root = tmp_path / "release.toml", tmp_path / "files"
    paths = ("robot.usdc", "m/%2F%2Fa.stl", "cal.yml", "arm.py", "ref.bin")
    data = "".join(ENTRY.replace("robot.usdc", p) for p in paths)
    other = hashlib.sha256(b"other").hexdigest()
    manifest.write_text(data.replace(DIGEST, other, 1))
    message = rejection(manifest, root)
    for path in paths:
        assert path in message
        target = root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"approved")
    (root / "robot.usdc").write_bytes(b"other")
    check_release(manifest, root)
    (root / "robot.usdc").write_bytes(b"approved")
    (root / "arm.py").write_bytes(b"other")
    (root / "m/%2F%2Fa.stl").unlink()
    (root / "cal.yml").unlink()
    (root / "cal.yml").mkdir()
    (root / ".extra").touch()
    lines = rejection(manifest, root).splitlines()
    extra = hashlib.sha256(b"").hexdigest()
    assert any(".extra" in line and extra in line for line in lines)
    for name, expected, found in (
        ("robot.usdc", other, DIGEST), ("arm.py", DIGEST, other),
        ("m/%2F%2Fa.stl", DIGEST, "missing"), ("cal.yml", DIGEST, "directory"),
    ):
        details = (name, f"SHA-256 {expected}", f"found {found}", SOURCE)
        assert any(all(s in line for s in details) for line in lines)


@pytest.mark.parametrize(
    ("old", "new", "error"),
    [
        ("robot.usdc", "https://secret@example.org/file", "canonical"),
        (ENTRY, '["https://secret@example.org"]\n' * 2, "twice.*line 2"),
        (ENTRY, ENTRY + '"https://secret@example.org"=1', "unexpected"),
        *(('"robot.usdc"', json.dumps(path), "canonical") for path in (
            "../a", "/a", "./a", "C:a", " ", ".", "a\\b", "a\tb", "a//b",
            "a-//b", "c.//d",
        )),
        (ENTRY, 'a={"//secret@x"=1,"//secret@x"=2}', "Duplicate.*line 1"),
        (ENTRY, '["//secret@x"]\n["//secret@x/a"]', "(?s)canonical.*conflict"),
        (SOURCE, SOURCE + "/https%3A%2F%2Fsecret%40a.local", "source"),
        (ENTRY, "", rf"(?s)at least one.*robot[.]usdc.*{DIGEST}"),
        (ENTRY, ENTRY + ENTRY.replace("usdc", "usdc/a"), "conflicts with"),
        (ENTRY, ENTRY + "metadata = {rev=1}", "remove unexpected field"),
        (SOURCE, SOURCE + " x", "spaces"),
        (SOURCE, " " + SOURCE, "surrounding whitespace"),
        (SOURCE, SOURCE + "/https://secret@example.org", "source"),
        *((SOURCE, f"https://a.{t}/x", "source") for t in (
            "local", "internal", "lan", "localhost", "invalid", "example",
            "onion", "alt", "test", "home.arpa", "corp", "home", "private",
            "intranet", "mail", "localdomain",
        )),
        ('"robot.usdc"', "robot.usdc", "quote the full path"),
        ('"MIT"', "42", "license 42"),
        ('"MIT"', "2026-01-01", "license 2026-01-01"),
        (ENTRY, '"robot.usdc" = "MIT"', "approval table.*MIT"),
        ('"MIT"', '{source="https://secret@example.org/file"}', "license"),
        (SOURCE, "https://example.org/机械臂.usd", "percent-encode"),
        ('"MIT"', '"MIT\\t"', "printable"),
        (SOURCE, "https://" + ("x" * 63 + ".") * 4 + "org/x", "source"),
        (SOURCE, SOURCE + "?x=1", "query"),
        (SOURCE, "https://example.org:443/x", "port"),
        (ENTRY, ENTRY * 2, "readable TOML"),
        ('rights_holder = "Example"', "", "rights_holder"),
        ('"MIT"', '"  "', "license"),
        ('"MIT"', "false", "license"),
        pytest.param('"MIT"', "0x" + "f" * 4000, "license", id="huge-int"),
        (DIGEST, "copy from //secret@x/file", "approved_sha256"),
        ("approved_sha256", "sha256", "approved_sha256"),
        (ENTRY, ENTRY + "denied = true", "denied"),
        (SOURCE, "http://example.org", "source"),
        (SOURCE, "https://127.0.0.1/file", "source"),
        (SOURCE, "https://bad host.org/file", "source"),
        (SOURCE, "https://example.xn--99/file", "source"),
        (SOURCE, "https://secret@example.org/file", "source"),
    ],
)
def test_bad_manifest(tmp_path: Path, old: str, new: str, error: str) -> None:
    manifest, root = tmp_path / "release.toml", tmp_path / "files"
    root.mkdir()
    (root / "robot.usdc").write_bytes(b"approved")
    manifest.write_text(ENTRY.replace(old, new))
    message = rejection(manifest, root, error)
    assert "secret" not in message
    if old == '"robot.usdc"' and error == "canonical":
        assert repr(json.loads(new)) in message and "drive" in message
    if error == "approved_sha256":
        assert "rights holder" in message and DIGEST in message
        assert "Get the file" not in message


def test_release_requires_local_files(tmp_path: Path) -> None:
    manifest, root = tmp_path / "release.toml", tmp_path / "files"
    manifest.write_text(ENTRY.replace("robot.usdc", "model/robot.usdc"))
    root.mkdir()
    (tmp_path / "robot.usdc").write_bytes(b"approved")
    (root / "model").symlink_to(tmp_path)
    os.mkfifo(root / "extra")
    message = rejection(manifest, root)
    for item in ("model/robot.usdc", "symlink", "extra", DIGEST, SOURCE):
        assert item in message
    link = tmp_path / "alias"
    link.symlink_to(tmp_path)
    rejection(link / manifest.name, root, "replace symlink")
    message = rejection(manifest, link / root.name, "symlink")
    assert "replace symlink" in message and DIGEST in message


def test_release_cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PYTHONPATH", str(Path.cwd()))
    monkeypatch.setenv("PYTHONIOENCODING", "utf-8:strict")
    case = tmp_path / os.fsdecode(b"case-\xff")
    case.mkdir()
    output = case / "output"

    def run(code: int, *args: str | Path) -> str:
        cmd = [sys.executable, "scripts/check_openarm.py", *args]
        proc = subprocess.run(cmd, capture_output=True, check=False)
        assert proc.returncode == code, proc.stderr
        assert b"Traceback" not in proc.stderr
        if code == 0 or b"release.toml" in proc.stderr:
            [directory] = proc.stdout.splitlines()
            assert Path(os.fsdecode(directory)).parent == output
        return proc.stderr.decode()

    assert "external case" in run(2, "release", case / ("x" * 256))
    assert "fixtures: supply" in run(1, "release", case)
    assert "inconclusive" in run(1, "yam", case)
    files = case / "fixtures/openarm"
    files.mkdir(parents=True)
    output.symlink_to(files)
    assert "output: replace" in run(1, "release", case)
    output.unlink()
    output.touch()
    assert "writable" in run(1, "release", case)
    output.unlink()
    (files / "robot.usdc").write_bytes(b"approved")
    source = "https://example.xn--p1ai/release"
    (files.parent / "release.toml").write_text(ENTRY.replace(SOURCE, source))
    (case / "baseline").symlink_to(files)
    assert "baseline: replace" in run(1, "yam", case)
    run(0, "release", case)
    [passed] = output.glob("*/passed.txt")
    assert passed.read_text() == "OpenArm release\n"
    (files / "robot.usdc").unlink()
    (files / os.fsdecode(b"bad\xff\n")).touch()
    error = run(1, "release", case)
    [report] = output.glob("*/failed.txt")
    for detail in (r"bad\udcff\n", "robot.usdc", DIGEST, source):
        assert detail in error and detail in report.read_text()
    assert "--capture" in run(2, "release", case, "--capture")
    assert len(list(output.iterdir())) == 2


def test_report_io(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(path: Path, _data: str, **_kwargs: object) -> None:
        path.touch()
        raise OSError("disk full")

    monkeypatch.setattr(sys, "path", ["scripts", *sys.path])
    monkeypatch.setattr(sys, "argv", ["check", "release", str(tmp_path)])
    (tmp_path / "fixtures").mkdir()
    runner = import_module("check_openarm")
    monkeypatch.setattr(Path, "write_text", fail)
    valid = patch("simscale.robot.openarm_release.check_release")
    with valid, pytest.raises(SystemExit, match="disk full"):
        runner.main()
    assert not list(tmp_path.glob("output/*/passed.txt"))


def test_invalid_metadata_keeps_file_diagnostics(tmp_path: Path) -> None:
    manifest, root = tmp_path / "release.toml", tmp_path / "files"
    root.mkdir()
    invalid = ENTRY.replace('"MIT"', "false")
    other = invalid.replace("robot.usdc", "arm.py")
    bad = invalid.replace(DIGEST, "bad").replace(SOURCE, "private")
    manifest.write_text(invalid + other + bad.replace("robot.usdc", "ref.bin"))
    (root / "arm.py").write_bytes(b"changed")
    message = rejection(manifest, root)
    changed = hashlib.sha256(b"changed").hexdigest()
    assert "license False" in message and "approved_sha256" in message
    for value in (DIGEST, SOURCE, "source", "missing", changed):
        assert value in message
    assert "expected no file" not in message
    assert "arm.py" in message and "ref.bin" in message
    manifest.write_text(ENTRY.replace(DIGEST, "bad"))
    message = rejection(manifest, root)
    assert "missing" in message and SOURCE in message


@pytest.mark.parametrize("blocked", ["", "mesh"])
def test_unreadable_release(tmp_path: Path, blocked: str) -> None:
    manifest, root = tmp_path / "release.toml", tmp_path / "files"
    mesh = ENTRY.replace("robot.usdc", "mesh")
    manifest.write_text(mesh + mesh.replace("mesh", "mesh/robot.usdc"))
    (root / "mesh").mkdir(parents=True)
    denied = PermissionError("denied")
    visits = [iter([root / "mesh"]), denied] if blocked else [denied]
    with patch.object(Path, "iterdir", side_effect=visits):
        message = rejection(manifest, root)
    assert "missing" not in message
    assert not blocked or ("found directory" in message and SOURCE in message)
    remedy = "path readable" if blocked else "supply a readable release"
    assert "denied" in message and remedy in message and DIGEST in message


def test_unreadable_extra_file(tmp_path: Path) -> None:
    manifest, root = tmp_path / "release.toml", tmp_path / "files"
    manifest.write_text(ENTRY)
    root.mkdir()
    (root / "extra").touch()
    (root / "robot.usdc").touch()
    fail = patch("hashlib.file_digest", side_effect=PermissionError("denied"))
    with fail:
        message = rejection(manifest, root)
    assert "'extra': expected no file" in message and "denied" in message
    assert "'robot.usdc': make this path readable" in message
    assert DIGEST in message and "missing" not in message
