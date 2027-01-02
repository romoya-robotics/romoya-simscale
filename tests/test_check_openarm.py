import json
import subprocess
import sys
from importlib import import_module
from pathlib import Path

import numpy as np
import pytest


def audit(case: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "scripts/check_openarm.py", "yam", case],
        text=True, capture_output=True, check=False,
    )


def test_requires_external_case(tmp_path: Path) -> None:
    for path in (Path.cwd(), tmp_path):
        result = audit(path)
        assert result.returncode and str(path) in result.stderr
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("drift", [False, True])
def test_capture_and_audit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, drift: bool
) -> None:
    monkeypatch.setattr(sys, "path", ["scripts", *sys.path])
    runner = import_module("check_openarm")
    order: list[tuple[str, str]] = []
    for task in runner.TASKS:
        folder = tmp_path / "fixtures" / task
        folder.mkdir(parents=True)
        (tmp_path / "assets" / task).mkdir(parents=True)
        for device in ("cpu", "cuda:0"):
            path = folder / f"{device}.hdf5"
            with import_module("h5py").File(path, "w") as demo:
                demo["data/demo_0/actions"] = np.zeros((1, 14))
                demo["data/demo_0"].attrs.update(device=device, success=True)

    def simulate(
        case: Path, task: str, device: str, demo: Path, dest: Path
    ) -> None:
        assert demo == case / "fixtures" / task / f"{device}.hdf5"
        order.append((task, device))
        control = dest.name == "6"
        assert (dest.parent / "tolerances.npy").exists() == control
        roles = runner.TASKS[task]
        names = [f"joint{i}" for i in range(1, 7)]
        names += ["left_finger", "right_finger"]
        joints = {arm: dict.fromkeys(names, 0.) for arm in runner.ARMS}
        if "cabinet" in roles:
            joints["cabinet"] = dict.fromkeys(runner.DRAWERS, 0.)
        if control and drift:
            joints["left_arm"]["left_finger"] = 2e-6
        initial = {
            k: dict.fromkeys(["root_pose", "root_velocity"], 0)
            for k in (*runner.ARMS, *roles)
        }
        for name in joints:
            initial[name].update(joint_position=0, joint_velocity=0)
        row = {
            "frame": 0, "success": True, "joint_position": joints,
            "root_pose": dict.fromkeys(roles, [0] * 6 + [1]),
        }
        dest.mkdir(parents=True)
        (dest / "episode_000000.jsonl").write_text(
            json.dumps({"initial_errors": initial}) + "\n" + json.dumps(row)
        )
        (dest / "replay.log").write_text(
            "[INFO] Episode 0 final task success: [True]\n"
        )

    monkeypatch.setattr(runner, "replay", simulate)
    setup = dict.fromkeys(runner.PROVENANCE, "fixture") | runner.SETTINGS
    setup["revision"] = "a" * 40
    monkeypatch.setattr(runner, "provenance", lambda: setup)
    args = ["check", "yam", str(tmp_path), "--capture"]
    monkeypatch.setattr(sys, "argv", args)
    if drift:
        with pytest.raises(SystemExit, match=r"step 0.*left finger"):
            runner.main()
        assert list((tmp_path / "output").glob("*/inconclusive.txt"))
        return
    runner.main()
    assert order == [
        (t, d) for t in runner.TASKS
        for d in ("cpu", "cuda:0") for _ in range(6)
    ]
    baseline = tmp_path / "baseline"
    next((tmp_path / "output").iterdir()).rename(baseline)
    result = audit(tmp_path)
    assert result.returncode == 0, result.stderr
    (tmp_path / "assets/extra.usd").write_bytes(b"changed")
    assert "hashes differ" in audit(tmp_path).stderr
    path = baseline / "HangMugOnTree-v0/cuda:0/6/episode_000000.jsonl"
    path.write_text(path.read_text().splitlines()[0])
    assert "expected 1 frames, got 0" in audit(tmp_path).stderr
    assert len(list((tmp_path / "output").iterdir())) == 3
