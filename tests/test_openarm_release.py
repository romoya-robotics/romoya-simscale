import hashlib
import os
import subprocess
import sys
from pathlib import Path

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


def test_release_reports_every_mismatch(tmp_path: Path) -> None:
    manifest, root = tmp_path / "release.toml", tmp_path / "files"
    paths = ("robot.usdc", "mesh/a.stl", "calib.yml", "arm.py", "ref.bin")
    manifest.write_text("".join(ENTRY.replace("robot.usdc", p) for p in paths))
    with pytest.raises(ValueError) as exc:
        check_release(manifest, root)
    for path in paths:
        assert path in str(exc.value)
        target = root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"approved")
    check_release(manifest, root)
    (root / "arm.py").write_bytes(b"other")
    (root / "mesh/a.stl").unlink()
    (root / ".extra").touch()
    with pytest.raises(ValueError) as exc:
        check_release(manifest, root)
    lines = str(exc.value).splitlines()
    assert any(".extra" in line for line in lines)
    for name, found in (
        ("arm.py", hashlib.sha256(b"other").hexdigest()),
        ("mesh/a.stl", "missing"),
    ):
        assert any(
            all(s in line for s in (name, DIGEST, found, SOURCE))
            for line in lines
        )


@pytest.mark.parametrize(
    ("old", "new", "error"),
    [
        (ENTRY, "", "at least one"),
        ('"MIT"', '"MIT\\t"', "printable"),
        (SOURCE, "https://" + ("x" * 63 + ".") * 4 + "org/x", "source"),
        (SOURCE, SOURCE + "?x=1", "query"),
        (SOURCE, "https://example.org:443/x", "port"),
        (ENTRY, ENTRY * 2, "release.toml"),
        ('rights_holder = "Example"', "", "rights_holder"),
        ('"MIT"', '"  "', "license"),
        ('"MIT"', "false", "license"),
        (DIGEST, "unknown", "approved_sha256"),
        ("approved_sha256", "sha256", "approved_sha256"),
        (ENTRY, ENTRY + "denied = true", "denied"),
        (SOURCE, "http://example.org", "source"),
        (SOURCE, "https://127.0.0.1/file", "source"),
        (SOURCE, "https://bad host.org/file", "source"),
        (SOURCE, "https://secret@example.org/file", "source"),
        ("robot.usdc", "../robot.usdc", "path"),
        ("robot.usdc", "/robot.usdc", "path"),
        ("robot.usdc", "./robot.usdc", "path"),
    ],
)
def test_bad_manifest(tmp_path: Path, old: str, new: str, error: str) -> None:
    manifest, root = tmp_path / "release.toml", tmp_path / "files"
    root.mkdir()
    (root / "robot.usdc").write_bytes(b"approved")
    manifest.write_text(ENTRY.replace(old, new))
    with pytest.raises(ValueError, match=error) as exc:
        check_release(manifest, root)
    assert "secret" not in str(exc.value)


def test_release_requires_local_files(tmp_path: Path) -> None:
    manifest, root = tmp_path / "release.toml", tmp_path / "files"
    manifest.write_text(ENTRY.replace("robot.usdc", "model/robot.usdc"))
    root.mkdir()
    (tmp_path / "robot.usdc").write_bytes(b"approved")
    (root / "model").symlink_to(tmp_path)
    os.mkfifo(root / "extra")
    with pytest.raises(ValueError) as exc:
        check_release(manifest, root)
    for item in ("model/robot.usdc", "symlink", "extra", DIGEST, SOURCE):
        assert item in str(exc.value)


def test_release_binds_approval_to_path(tmp_path: Path) -> None:
    manifest, root = tmp_path / "release.toml", tmp_path / "files"
    root.mkdir()
    digest = hashlib.sha256(b"calibration").hexdigest()
    manifest.write_text(
        ENTRY + ENTRY.replace("robot.usdc", "arm.yml").replace(DIGEST, digest)
    )
    (root / "robot.usdc").write_bytes(b"calibration")
    (root / "arm.yml").write_bytes(b"approved")
    with pytest.raises(ValueError) as exc:
        check_release(manifest, root)
    for name in ("robot.usdc", "arm.yml"):
        assert name in str(exc.value)


def test_release_rejects_linked_inputs(tmp_path: Path) -> None:
    manifest, root = tmp_path / "release.toml", tmp_path / "files"
    root.mkdir()
    manifest.write_text(ENTRY)
    (root / "robot.usdc").write_bytes(b"approved")
    link = tmp_path / "alias"
    link.symlink_to(tmp_path)
    with pytest.raises(ValueError, match="symlink"):
        check_release(link / manifest.name, root)
    with pytest.raises(ValueError, match="symlink"):
        check_release(manifest, link / root.name)


def test_release_cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PYTHONPATH", str(Path.cwd()))
    cmd = [sys.executable, "scripts/check_openarm.py", "release", tmp_path]
    files = tmp_path / "fixtures/openarm"
    files.mkdir(parents=True)
    model = files / "robot.usdc"
    model.write_bytes(b"approved")
    (files.parent / "release.toml").write_text(ENTRY)
    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr
    output = tmp_path / "output"
    assert len(list(output.glob("*/passed.txt"))) == 1

    model.unlink()
    (files / os.fsdecode(b"bad\xff\n")).touch()
    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert result.returncode != 0
    assert "Traceback" not in result.stderr
    [report] = output.glob("*/failed.txt")
    assert r"bad\udcff\n" in report.read_text()
    for detail in ("robot.usdc", DIGEST, SOURCE):
        assert detail in result.stderr and detail in report.read_text()

    result = subprocess.run(
        [*cmd, "--capture"], capture_output=True, text=True, check=False
    )
    assert result.returncode != 0 and "--capture" in result.stderr
    assert len(list(output.iterdir())) == 2


def test_invalid_metadata_keeps_file_diagnostics(tmp_path: Path) -> None:
    manifest, root = tmp_path / "release.toml", tmp_path / "files"
    root.mkdir()
    invalid = ENTRY.replace('"MIT"', "false")
    other = invalid.replace("robot.usdc", "arm.py")
    bad = invalid.replace(DIGEST, "bad").replace(SOURCE, "private")
    manifest.write_text(invalid + other + bad.replace("robot.usdc", "ref.bin"))
    (root / "arm.py").write_bytes(b"changed")
    with pytest.raises(ValueError) as exc:
        check_release(manifest, root)
    message = str(exc.value)
    for value in (
        "license",
        "False",
        "approved_sha256",
        "source",
        "missing",
        DIGEST,
        SOURCE,
        hashlib.sha256(b"changed").hexdigest(),
    ):
        assert value in message
    assert "unapproved file" not in message


def test_unreadable_release(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest, root = tmp_path / "release.toml", tmp_path / "files"
    manifest.write_text(ENTRY)
    root.mkdir()
    (root / "robot.usdc").write_bytes(b"approved")

    def denied(path: Path) -> None:
        raise PermissionError(f"denied {path}")

    monkeypatch.setattr(Path, "iterdir", denied)
    with pytest.raises(ValueError) as exc:
        check_release(manifest, root)
    message = str(exc.value)
    assert "missing" not in message
    assert "denied" in message and "readable" in message and DIGEST in message
