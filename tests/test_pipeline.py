import fcntl
import json
import os
import subprocess
import sys
from hashlib import sha256
from importlib import import_module
from pathlib import Path

import pytest
import yaml

RESET = "start prepare reset"
FILES = ("assets/cups/red/red.usd", "scene.usd", "frames/video.mp4")

def run(path: Path, command: str = RESET) -> str:
    args = [sys.executable, "scripts/pipeline.py", *command.split(), path]
    result = subprocess.run(args, capture_output=True, text=True, timeout=10,
        env={**os.environ, "TMPDIR": str(path.parent)}, check=False)
    assert result.returncode != 0 and "Traceback" not in result.stderr
    cause, _, log = result.stderr.rpartition("log: ")
    file = Path(log.strip())
    assert file.is_absolute() and cause.strip() in file.read_text()
    return cause

@pytest.fixture
def job(tmp_path: Path) -> Path:
    for name in FILES:
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_bytes(name.encode())
    task = Path("tests/pipeline_task.yaml").read_text()
    scene = yaml.safe_dump(f"{tmp_path}/scene.usd", default_style='"').strip()
    (tmp_path / "task.yaml").write_text(task.replace("SCENE", scene))
    demo, frames = f"{tmp_path}/demo.hdf5", f"{tmp_path}/frames"
    with import_module("h5py").File(demo, "w") as file:
        attrs = file.create_group("data").attrs
        attrs["ASSETS_INSTANCE_PATHS"] = '{"cup":"cups/red"}'
    path = tmp_path / "job.json"
    path.write_text(json.dumps({
        "job_path": f"{tmp_path}/job", "output_path": f"{tmp_path}/out",
        "simscale_commit": subprocess.getoutput("git rev-parse HEAD"),
        "asset_root": f"{tmp_path}/assets", "caller_commit": "a" * 40,
        "job_id": "example", "settings": {
            "task": f"{tmp_path}/task.yaml", "robot": "arm", "target": 10,
            "demonstrations": [{"hdf5": demo, "lerobot": frames}],
            "compute_mode": "hybrid", "gpus": [["localhost", 0]],
            "generators_per_gpu": 1, "envs_per_generator": 16,
            "seed": 2**31 - 1, "time_limit_h": 1}}))
    return path

@pytest.mark.parametrize("verb", ["start", "resume"])
def test_startup_errors_together(job: Path, verb: str) -> None:
    data = json.loads(job.read_text())
    dest = str(job.parent / "frames/video.mp4/job")
    data.update(simscale_commit="0" * 40, output_path=dest, job_path=dest)
    del data["settings"]["task"], data["job_id"]
    settings = data["settings"]
    settings.update(gpus=[["a", -1], ["b", 1]], generators_per_gpu=2,
                    time_limit_h=0, target=True, seed=2**31)
    job.write_text(json.dumps(data))
    error = run(job, f"{verb} prepare bogus")
    for k in (".gpus", ".generators_per_gpu", ".seed", "task", ".time_limit_h",
              ".simscale_commit", "job_id", ".target", "bogus", ".output_path",
              "overlaps input", ".job_path", "too_long", "greater_than_equal"):
        assert k in error
    settings.update(target=10, task="README.md", randomization={
        "x": {"values": [1, 1]}, "size": {"min": 0, "max": 0}})
    job.write_text(json.dumps(data))
    error = run(job, f"{verb} production 11")
    assert "randomization.x" in error and "randomization.size" in error
    assert "absolute" in error and "production" in error
    assert "invalid parent" in error and not Path(dest).exists()

def test_valid_requests(job: Path) -> None:
    data = json.loads(job.read_text())
    assert "controller" in run(job, "record extra")
    data["settings"].update(target=12, randomization={"x": {"values": [1, 2]}})
    job.write_text(json.dumps(data))
    steps = ("prepare reset", "prepare annotate", "trials 10", "production 12")
    assert all("unavailable" in run(job, f"start {step}") for step in steps)
    data["settings"].update(target=1, randomization={"x": {"values": [1]}})
    job.write_text(json.dumps(data))
    assert "job mismatch" in run(job)
    job.write_text(json.dumps({
        "asset_root": data["asset_root"], "task": data["settings"]["task"],
        "robot": "arm", "controller": "pad", "view": "local", "seed": 0,
        "output_path": str(job.parent / "record")}))
    assert "recording unavailable" in run(job, "record")

def test_journal_and_input_changes(job: Path, tmp_path: Path) -> None:
    assert "unavailable" in run(job)
    state = tmp_path / "job/journal.json"
    old = json.loads(state.read_text())
    assert old["job"] == json.loads(job.read_text())
    assert old["next_seed"] == 2**31 - 1 and 0 < old["remaining_s"] <= 3600
    assert old["starts"] == old["decisions"] == []
    assert old["owner_id"] == (tmp_path / "out/owner_id").read_text().strip()
    paths = (tmp_path / n for n in (*FILES, "task.yaml", "demo.hdf5"))
    assert old["input_hashes"] == {str(p): sha256(p.read_bytes()).hexdigest()
                                   for p in paths}
    for invalid in ("prepare reset 10", "prepare 10", "trials 10",
                    "trials 12", "production 12"):
        assert "unavailable" not in run(job, f"start {invalid}")
    assert "unavailable" in run(job)
    old = json.loads(state.read_text())
    cmds = old["commands"]
    assert len(cmds) == len({c["service_invocation_id"] for c in cmds}) == 2
    for command in cmds:
        assert command["argv"][-4:] == [*RESET.split(), str(job)]
        assert "unavailable" in Path(command["log_path"]).read_text()
    old["starts"] = [{"phase": "prepare", "operation": "reset"}]
    state.write_text(json.dumps(old))
    cmd = "resume prepare reset"
    assert "resume" in run(job) and "unavailable" in run(job, cmd)
    (tmp_path / FILES[0]).write_bytes(b"changed")
    assert "red.usd" in run(job, cmd)
    j = json.loads(state.read_text())
    assert len(j["commands"]) == 4 and j["remaining_s"] < old["remaining_s"]
    assert j["input_hashes"] == old["input_hashes"]
    (tmp_path / FILES[0]).write_bytes(FILES[0].encode())
    old["remaining_s"] = 0
    state.write_text(json.dumps(old))
    assert "exhausted" in run(job, cmd)
    old["output_hashes"] = {str(tmp_path / "out/render"): "missing"}
    state.write_text(json.dumps(old))
    assert "render" in run(job, cmd)
    (tmp_path / FILES[0]).write_bytes(b"changed")
    assert "red.usd" in run(job, cmd) and json.loads(state.read_text()) == old

def test_lock_and_output_ownership(job: Path, tmp_path: Path) -> None:
    p = tmp_path / "job/job.lock"
    p.parent.mkdir()
    os.mkfifo(p)
    assert "job.lock" in run(job)
    p.unlink()
    with p.open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        assert "busy" in run(job) and not (p.parent / "journal.json").exists()
    out = tmp_path / "out"
    out.mkdir()
    assert "occupied" in run(job) and not list(out.iterdir())
    out.rmdir()
    for cmd in ("resume prepare reset", "start prepare annotate",
                "start production 10"):
        assert "reset" in run(job, cmd) and not out.exists()
    assert "unavailable" in run(job)
    (out / "owner_id").write_text("foreign")
    assert "owner_id" in run(job)
    out.rename(tmp_path / "moved")
    assert "unavailable" not in run(job) and not out.exists()

def test_invalid_task_stops_before_journaling(job: Path) -> None:
    task = job.parent / "task.yaml"
    task.write_text(task.read_text().replace("cup.z_m", "unknown.z_m"))
    assert "unknown" in run(job)
    assert not (job.parent / "job").exists()
