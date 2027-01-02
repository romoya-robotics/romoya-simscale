import json
import subprocess
import sys
from importlib import import_module
from itertools import pairwise
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

h5 = import_module("h5py")


def audit(case: Path, error: str = "") -> None:
    cmd = [sys.executable, "scripts/check_openarm.py", "yam", case]
    result = subprocess.run(cmd, text=True, capture_output=True, check=False)
    assert bool(result.returncode) == bool(error), result.stderr
    assert error in result.stderr.replace(str(case), "$CASE")
    assert "Traceback" not in result.stderr


def capture(root: Path, mp: pytest.MonkeyPatch, fault: str = "") -> None:
    mp.setattr(sys, "path", ["scripts", *sys.path])
    runner = import_module("check_openarm")
    order: list[tuple[str, str]] = []
    arms = ("left_arm", "right_arm")
    tasks = {"PutPotOnCooktop-v0": ("pot", "cooktop"),
             "HangMugOnTree-v0": ("mug", "mug_tree"),
             "PutChargerInDrawer-v0": ("charger", "cabinet")}
    keys = [f"joint{i}" for i in range(1, 7)] + ["left_finger", "right_finger"]
    fields = ("root_pose", "root_velocity", "joint_position", "joint_velocity")
    cabinet = json.dumps({"cabinet": "Cabinet/two_drawer_cabinet_000000"})
    for task in tasks:
        folder = root / "fixtures" / task
        folder.mkdir(parents=True)
        (root / "assets" / task).mkdir(parents=True)
        (root / "assets" / task / "model.usd").touch()
        for device in ("cpu", "cuda:0"):
            with h5.File(folder / f"{device}.hdf5", "w") as demo:
                demo["data/demo_0/actions"] = np.zeros((1, 14))
                demo["data/demo_0"].attrs.update(device=device, success=True)
                if "cabinet" in tasks[task]:
                    demo["data"].attrs["ASSETS_INSTANCE_PATHS"] = cabinet

    def simulate(args: list[str | Path], **kwargs: object) -> None:
        opts = dict(pairwise(map(str, args)))
        task, mode = opts["--task"], opts["--device"]
        dest = Path(opts["--diagnostics_dir"])
        assert Path(args[1]).is_absolute() and kwargs["cwd"] == dest
        assert kwargs["check"] is True and opts["--replay_mode"] == "action"
        assert opts["--seed"] == opts["--episode_ids"] == "0"
        assert opts["--batch_size"] == "1" and "--enable_gripper_clamp" in args
        assert Path(opts["--assets_root_path"]) == root / "assets" / task
        assert opts["--dataset_file"] == f"{root}/fixtures/{task}/{mode}.hdf5"
        order.append((task, mode))
        if fault == "changed":
            (root / "assets/new.usd").touch()
            (dest.parents[2] / "setup.json").write_text("{}")
        control, roles = dest.name == "6", tasks[task]
        assert (dest.parent / "tolerances.npy").exists() == control
        joints = {a: dict.fromkeys(keys, 0.) for a in arms}
        if "cabinet" in roles:
            joints["cabinet"] = dict.fromkeys(runner.DRAWERS, 0.)
        failed = control and fault == "drift"
        joints["left_arm"]["left_finger"] = 2e-6 if failed else 0.
        initial = {k: dict.fromkeys(fields, 0) for k in (*arms, *roles)}
        row = {"frame": 0, "success": True, "joint_position": joints,
               "root_pose": dict.fromkeys(roles, [0] * 6 + [1])}
        top = json.dumps({"initial_errors": initial})
        (dest / "episode_000000.jsonl").write_text(f"{top}\n{json.dumps(row)}")
        end = f"[INFO] Episode 0 final task success: [{not failed}]\n"
        (dest / "replay.log").write_text(end)

    def provenance() -> dict[str, object]:
        if fault and order:
            raise ValueError("dirty checkout")
        return dict(runner.SETTINGS, revision="a" * 40, cpu="cpu", gpu="gpu",
                    gpu_uuid="uuid", driver="driver",
                    versions={"isaacsim": "6", "isaaclab": "3", "torch": "2"},
                    settings=runner.hashes(Path(), *runner.SOURCES))

    mp.setattr(runner, "provenance", provenance)
    mp.setattr(sys, "argv", ["check", "yam", str(root), "--capture"])
    with patch.object(subprocess, "run", simulate):
        runner.main()
    pairs = [(t, d) for t in tasks for d in ("cpu", "cuda:0")]
    assert order == [pair for pair in pairs for _ in range(6)]


def test_bad_capture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for path in (Path.cwd(), tmp_path):
        audit(path, "$CASE")
    assert not list(tmp_path.iterdir())
    deny = patch.object(Path, "iterdir", side_effect=PermissionError("denied"))
    with deny, pytest.raises(SystemExit, match="denied"):
        capture(tmp_path / "unreadable", monkeypatch)
    with pytest.raises(SystemExit, match=r"(?s)new\.usd.*dirty.*setup\.json"):
        capture(tmp_path / "changed", monkeypatch, "changed")
    with pytest.raises(SystemExit, match=r"step 0.*left finger"):
        capture(tmp_path, monkeypatch, "drift")
    [report] = (tmp_path / "output").glob("*/inconclusive.txt")
    assert "dirty checkout" in report.read_text()
    assert "left finger" in report.with_name("manifest.json").read_text()


def test_audit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    capture(tmp_path, monkeypatch)
    next((tmp_path / "output").iterdir()).rename(tmp_path / "baseline")
    audit(tmp_path)
    cpu = tmp_path / "baseline/PutChargerInDrawer-v0/cpu"
    trace = cpu / "6/episode_000000.jsonl"
    meta, limits = tmp_path / "baseline/setup.json", cpu / "tolerances.npy"

    def shift(key: bytes) -> bytes:
        return trace.read_bytes().replace(key + b"0", key + b"1")

    for file, body, reason in [
        (trace, shift(b'right_arm": {"joint1": '), "right joint 1"),
        (trace, shift(b'cabinet_to_upper_drawer": '), "drawer 2"),
        (trace, trace.read_bytes().replace(b"0.0", b"9" * 310), "step 0:"),
        (trace, shift(b'cabinet_to_lower_drawer": '), "drawer 1"),
        (trace, shift(b'cabinet": ['), "object 2"),
        (tmp_path / "assets/PutPotOnCooktop-v0/model.usd", b"x", "model.usd"),
        (trace, trace.read_bytes().splitlines()[0], "1 frames, got 0"),
        (trace, trace.read_bytes() + b"\n{", "cpu/6: step 1: Expecting"),
        (trace, trace.read_bytes() + b"\n{}", "cpu/6: step 1: 'frame'"),
        (trace, shift(b'root_pose": '), "initial left_arm"),
        (cpu / "5" / trace.name, shift(b'upper_drawer": '), "drawer 2"),
        (cpu / "5/replay.log", b"task success: [False]", "episode end"),
        (cpu / "6/replay.log", b"task success: [False]", "episode end"),
        (limits, b"", "tolerances"),
        (limits, limits.read_bytes().replace(b"<f8", b",f8"), "tolerances"),
        (meta, b"[]", "setup"), (meta, b"{}", "setup"),
        (meta, meta.read_bytes().replace(b'"uuid"', b'"x"'), "results: setup"),
    ]:
        original = file.read_bytes()
        file.write_bytes(body)
        audit(tmp_path, reason)
        file.write_bytes(original)
    assert len(list((tmp_path / "output").iterdir())) == 19
    path = tmp_path / "fixtures/PutChargerInDrawer-v0/cpu.hdf5"
    original = path.read_bytes()
    for kind in ("cabinet", "success", "actions", "episode", "device",
                 "_in_progress", "link", "vds", "raw"):
        with h5.File(path, "r+") as f:
            data = f["data"]
            if kind == "cabinet":
                data.attrs["ASSETS_INSTANCE_PATHS"] = '{"cabinet":"Cabinet/x"}'
            elif kind == "success":
                data["demo_0"].attrs["success"] = 1.
            elif kind in ("device", "_in_progress"):
                data["demo_0"].attrs[kind] = "cuda:0"
                kind = "finished cpu"
            elif kind == "actions":
                del data["demo_0/actions"]
                data.create_group("demo_0/actions")
            elif kind == "episode":
                data.create_group("alternate")
            elif kind == "link":
                f["extra"] = h5.ExternalLink("outside.hdf5", "/actions")
            elif kind == "vds":
                f.create_virtual_dataset("extra", h5.VirtualLayout((1,), "f4"))
            else:
                f.create_dataset("extra", (1,), "f4", external=[("out", 0, 4)])
        audit(tmp_path, "external" if kind in ("link", "vds", "raw") else kind)
        path.write_bytes(original)
    with h5.File(tmp_path / "fixtures/HangMugOnTree-v0/cpu.hdf5", "w") as f:
        f["data"] = 0
    (tmp_path / "baseline/manifest.json").unlink()
    audit(tmp_path, "/data must be a group")
