"""Capture or audit the YAM action replay baseline for OpenArm R14."""

import argparse
import hashlib
import json
import re
import subprocess
import sys
from importlib import import_module
from importlib.metadata import version
from pathlib import Path
from uuid import uuid4

import numpy as np
from yam_controls import Trace, check_control, freeze

ARMS = ("left_arm", "right_arm")
JOINTS = (*(f"joint{i}" for i in range(1, 7)), "left_finger", "right_finger")
DRAWERS = ("cabinet_to_lower_drawer", "cabinet_to_upper_drawer")
SETTINGS = {"seed": 0, "episode": 0, "num_envs": 1, "gripper_clamp": True}
PROVENANCE = ("cpu", "gpu", "gpu_uuid", "driver", "versions", "settings")
TASKS = {
    "PutPotOnCooktop-v0": ("pot", "cooktop"),
    "HangMugOnTree-v0": ("mug", "mug_tree"),
    "PutChargerInDrawer-v0": ("charger", "cabinet"),
}


def hashes(root: Path, *folders: str) -> dict[str, str]:
    result: dict[str, str] = {}
    for folder in folders:
        base = root / folder
        for path in (base, *sorted(base.rglob("*"))):
            if path.is_symlink():
                raise ValueError(f"replace symlink {path} with a local copy")
            if path.is_file() and path.suffix != ".pyc":
                with path.open("rb") as stream:
                    digest = hashlib.file_digest(stream, "sha256").hexdigest()
                result[str(path.relative_to(root))] = digest
    return result


def provenance() -> dict[str, object]:
    gpu = import_module("torch").cuda.get_device_properties(0)
    cpu = Path("/proc/cpuinfo").read_text().split("\n\n")[0]
    if subprocess.check_output(["git", "status", "--porcelain"]):
        raise ValueError("use a clean checkout to capture a baseline")
    return {
        "revision": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        "cpu": cpu.partition("model name")[2].split("\n")[0].strip(": \t"),
        **SETTINGS,
        "gpu": gpu.name,
        "gpu_uuid": str(gpu.uuid),
        "driver": Path("/proc/driver/nvidia/version").read_text(),
        "versions": {p: version(p) for p in ("isaacsim", "isaaclab", "torch")},
        "settings": hashes(Path(), "simscale/configs", "simscale/robot",
                           "scripts/replay_data.py", "uv.lock"),
    }


def replay(
    case: Path, task: str, device: str, demo: Path, dest: Path
) -> None:
    dest.mkdir(parents=True)
    command = [
        sys.executable, "scripts/replay_data.py", "--task", task,
        "--dataset_file", str(demo),
        "--assets_root_path", str(case / "assets" / task),
        "--episode_ids", "0", "--replay_mode", "action",
        "--diagnostics_only", "--diagnostics_dir", str(dest),
        "--enable_gripper_clamp", "--headless", "--seed", "0",
        "--device", device,
    ]
    log = dest / "replay.log"
    with log.open("x") as stream:
        result = subprocess.run(
            command, stdout=stream, stderr=subprocess.STDOUT, check=False
        )
    if result.returncode:
        raise ValueError(f"replay exited {result.returncode}, see {log}")


def trace(folder: Path, task: str, steps: int) -> Trace:
    log = (folder / "replay.log").read_text()
    roles = TASKS[task]
    layout: dict[str, tuple[str, ...]] = dict.fromkeys(ARMS, JOINTS)
    if "cabinet" in roles:
        layout["cabinet"] = DRAWERS
    rows: list[list[float]] = []
    with (folder / "episode_000000.jsonl").open() as stream:
        errors = json.loads(stream.readline())["initial_errors"]
        for name in (*ARMS, *roles):
            fields = ["root_pose", "root_velocity"]
            if name in layout:
                fields.extend(["joint_position", "joint_velocity"])
            if any(errors[name][key] != 0 for key in fields):
                raise ValueError(f"{folder}: initial {name}: {errors[name]}")
        for step, line in enumerate(stream):
            row = json.loads(line)
            if row["frame"] != step or not isinstance(row["success"], bool):
                raise ValueError(f"{folder}: invalid frame {step} or success")
            joints = row["joint_position"]
            poses = row["root_pose"]
            if any(set(joints[k]) != set(v) for k, v in layout.items()):
                raise ValueError(f"{folder}: wrong joints at {step}: {joints}")
            if any(len(poses[role]) != 7 for role in roles):
                raise ValueError(f"{folder}: expected XYZ and XYZW at {step}")
            values = [joints[arm][j] for arm in ARMS for j in JOINTS]
            values.extend(v for role in roles for v in poses[role])
            if "cabinet" in layout:
                values.extend(joints["cabinet"][j] for j in DRAWERS)
            if any(type(v) not in (float, int) for v in values):
                raise ValueError(f"{folder}: invalid state at step {step}")
            rows.append([*values, row["success"]])
    if len(rows) != steps:
        raise ValueError(f"{folder}: expected {steps} frames, got {len(rows)}")
    if "[INFO] Episode 0 final task success: [True]" not in log.splitlines():
        rows[-1][-1] = 0
    return np.asarray(rows, dtype=np.float64)


def check(case: Path, output: Path, capture: bool) -> None:
    baseline = output if capture else case / "baseline"
    inputs = hashes(case, "fixtures", "assets")
    setup = baseline / "setup.json"
    if capture:
        setup.write_text(json.dumps(provenance(), indent=2))
    saved = json.loads(setup.read_text())
    if any(saved.get(k) != v for k, v in SETTINGS.items()):
        raise ValueError(f"expected {SETTINGS} in {setup}")
    if not all(saved.get(k) for k in PROVENANCE) or not re.fullmatch(
        r"[0-9a-f]{40}", saved["revision"]
    ):
        raise ValueError(f"incomplete baseline setup: {setup}")
    failures: list[str] = []
    for task in TASKS:
        for device in ("cpu", "cuda:0"):
            folder = baseline / task / device
            demo = case / "fixtures" / task / f"{device}.hdf5"
            try:
                if not (case / "assets" / task).is_dir():
                    raise ValueError(f"missing assets for {task}")
                with import_module("h5py").File(demo, "r") as recording:
                    episode = recording["data/demo_0"]
                    attrs = episode.attrs
                    mode = attrs.get("device")
                    if "_in_progress" in attrs or mode != device:
                        raise ValueError(f"need finished {device}, got {mode}")
                    if attrs.get("success") != 1:
                        raise ValueError(f"need successful episode 0: {demo}")
                    steps, width = episode["actions"].shape
                if not steps or width != 14:
                    raise ValueError(f"need YAM actions, got {steps}x{width}")
                if capture:
                    for i in range(1, 6):
                        replay(case, task, device, demo, folder / str(i))
                runs = [
                    trace(folder / str(i), task, steps) for i in range(1, 6)
                ]
                limits = freeze(runs)
                path = folder / "tolerances.npy"
                if capture:
                    np.save(path, limits)
                    replay(case, task, device, demo, folder / "6")
                elif not np.array_equal(limits, np.load(path)):
                    raise ValueError(f"{path}: tolerances differ")
                control = trace(folder / "6", task, steps)
                check_control(runs[0], control, limits)
            except (OSError, ValueError, KeyError, TypeError) as error:
                failures.append(f"{task} {device}: {error}")
    if capture and (
        inputs != hashes(case, "fixtures", "assets") or saved != provenance()
    ):
        failures.append("inputs or setup changed during replay")
    evidence = hashes(baseline, "setup.json", *TASKS)
    manifest = baseline / "manifest.json"
    record = {"inputs": inputs, "results": evidence, "failures": failures}
    if capture:
        manifest.write_text(json.dumps(record, indent=2))
    elif json.loads(manifest.read_bytes()) != record:
        failures.append(f"hashes differ or capture failed: {manifest}")
    if failures:
        raise ValueError("\n".join(failures))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=["yam"])
    parser.add_argument("case", type=Path)
    parser.add_argument("--capture", action="store_true")
    args = parser.parse_args()
    case = args.case.resolve()
    repo = Path(__file__).resolve().parents[1]
    if not case.is_dir() or case.is_relative_to(repo):
        parser.error(f"{case}: supply an external case directory")
    output = case / "output" / uuid4().hex
    try:
        if any((case / name).is_symlink() for name in ("output", "baseline")):
            raise ValueError(f"{case}: replace directory links with copies")
        if not (case / "fixtures").is_dir():
            raise ValueError(f"{case}: supply local fixtures and output paths")
        output.mkdir(parents=True)
        sys.stdout.write(f"{output}\n")
        check(case, output, args.capture)
        (output / "passed.txt").write_text("YAM action replay baseline\n")
    except (OSError, ValueError, TypeError, KeyError, RuntimeError,
            subprocess.CalledProcessError) as error:
        if output.is_dir():
            (output / "inconclusive.txt").write_text(f"{error}\n")
        sys.exit(f"inconclusive: {error}")
    sys.stdout.write("YAM action replay baseline passed\n")


if __name__ == "__main__":
    main()
