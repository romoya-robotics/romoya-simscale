import fcntl
import hashlib
import json
import os
import subprocess
import sys
from importlib import import_module
from pathlib import Path

import pytest

RESET = "start prepare reset"


def run(path: Path, command: str = RESET) -> str:
    result = subprocess.run(
        [sys.executable, "scripts/pipeline.py", *command.split(), path],
        env={**os.environ, "TMPDIR": str(path.parent)},
        capture_output=True, text=True, check=False,
    )
    assert result.returncode != 0 and "Traceback" not in result.stderr
    cause, _, log = result.stderr.rpartition("log: ")
    assert Path(log.strip()).is_absolute()
    assert cause.strip() in Path(log.strip()).read_text()
    return cause


@pytest.mark.parametrize("verb", ["start", "resume"])
def test_startup_errors_together(tmp_path: Path, verb: str) -> None:
    path = tmp_path / "request.json"
    settings = {
        "gpus": [["host", -1]], "target": True, "seed": 2**31,
        "generators_per_gpu": 2, "time_limit_h": 0,
    }
    path.write_text(json.dumps({"settings": settings}))
    error = run(path, f"{verb} prepare bogus")
    for key in (*settings, "job_path", "task", "simscale_commit", "bogus"):
        assert key in error


@pytest.fixture
def job(tmp_path: Path) -> Path:
    asset = tmp_path / "assets/cups/red"
    asset.mkdir(parents=True)
    (asset / "red.usd").write_bytes(b"cup")
    (tmp_path / "scene.usd").write_bytes(b"scene")
    task = tmp_path / "task.yaml"
    task.write_text(f"scene_path: {tmp_path}/scene.usd\n")
    demo = tmp_path / "demo.hdf5"
    with import_module("h5py").File(demo, "w") as file:
        attrs = file.create_group("data").attrs
        attrs["ASSETS_INSTANCE_PATHS"] = '{"cup":"cups/red"}'
    frames = tmp_path / "frames"
    frames.mkdir()
    (frames / "video.mp4").write_bytes(b"video")
    path = tmp_path / "job.json"
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True)
    path.write_text(json.dumps({
        "job_id": "example", "job_path": str(tmp_path / "job"),
        "output_path": str(tmp_path / "out"), "simscale_commit": head.strip(),
        "asset_root": str(tmp_path / "assets"), "caller_commit": "a" * 40,
        "settings": {
            "task": str(task), "robot": "arm", "target": 10,
            "demonstrations": [{"hdf5": str(demo), "lerobot": str(frames)}],
            "compute_mode": "hybrid", "gpus": [["localhost", 0]],
            "generators_per_gpu": 1, "envs_per_generator": 16,
            "seed": 2**31 - 1, "time_limit_h": 1,
        },
    }))
    return path


def test_reject_mismatches(job: Path) -> None:
    data = json.loads(job.read_text())
    assert "controller" in run(job, "record")
    for command in ("resume prepare reset", "start prepare annotate"):
        assert "reset" in run(job, command)
    data["job_path"] = str(job.parent / "frames/job")
    job.write_text(json.dumps(data))
    assert "frames" in run(job)
    data.update(simscale_commit="0" * 40, job_path=data["output_path"])
    data["settings"].update(
        gpus=[["a", 0], ["b", 1]], generators_per_gpu=2,
        randomization={"x": {"values": [1, 1]}, "size": {"min": 0, "max": 0}},
    )
    job.write_text(json.dumps(data))
    error = run(job, "start production 11")
    for key in ("gpus", "generators_per_gpu", "simscale_commit",
                "randomization.x", "size", "production", "overlap"):
        assert key in error
    assert not (job.parent / "out").exists()


def test_journal_and_input_changes(job: Path, tmp_path: Path) -> None:
    assert "unavailable" in run(job)
    journal = tmp_path / "job/journal.json"
    saved = json.loads(journal.read_text())
    assert saved["job"] == json.loads(job.read_text())
    assert saved["next_seed"] == 2**31 - 1 and 0 < saved["remaining_s"] <= 3600
    assert saved["starts"] == saved["decisions"] == []
    assert saved["owner_id"] == (tmp_path / "out/owner_id").read_text().strip()
    files = ["task.yaml", "scene.usd", "demo.hdf5", "frames/video.mp4",
             "assets/cups/red/red.usd"]
    assert saved["input_hashes"] == {
        str(p): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in (tmp_path / name for name in files)
    }
    for invalid in ("prepare reset 10", "prepare 10", "trials 10",
                    "trials 12", "production 12"):
        assert "unavailable" not in run(job, f"start {invalid}")
    assert "unavailable" in run(job)
    saved = json.loads(journal.read_text())
    commands = saved["commands"]
    assert len(commands) == 2
    assert len({c["service_invocation_id"] for c in commands}) == 2
    for command in commands:
        assert command["argv"][-4:] == [*RESET.split(), str(job)]
        assert "unavailable" in Path(command["log_path"]).read_text()
    saved["starts"] = [{"phase": "prepare", "operation": "reset"}]
    journal.write_text(json.dumps(saved))
    assert "resume" in run(job)
    assert "unavailable" in run(job, "resume prepare reset")
    saved["remaining_s"] = 0
    journal.write_text(json.dumps(saved))
    assert "exhausted" in run(job, "resume prepare reset")
    (tmp_path / files[-1]).write_bytes(b"changed")
    assert "red.usd" in run(job, "resume prepare reset")
    assert json.loads(journal.read_text()) == saved


def test_lock_and_output_ownership(job: Path, tmp_path: Path) -> None:
    root = tmp_path / "job"
    root.mkdir()
    with (root / "job.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        assert "busy" in run(job)
        assert not (root / "journal.json").exists()
    out = tmp_path / "out"
    out.mkdir()
    assert "unavailable" not in run(job)
    assert not list(out.iterdir())
    out.rmdir()
    for command in ("resume prepare reset", "start production 10"):
        assert "reset" in run(job, command)
        assert not out.exists()
    assert "unavailable" in run(job)
    (out / "owner_id").write_text("foreign")
    assert "owner_id" in run(job)
    out.rename(tmp_path / "moved")
    assert "unavailable" not in run(job)
    assert not out.exists()
