"""Verify an OpenArm release or the YAM action replay baseline."""

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from importlib import import_module
from importlib.metadata import version
from io import BytesIO
from pathlib import Path, PureWindowsPath
from typing import TypeGuard
from uuid import uuid4

import numpy as np
from yam_controls import Trace, check_control, freeze

h5 = import_module("h5py")
ARMS = ("left_arm", "right_arm")
JOINTS = (*(f"joint{i}" for i in range(1, 7)), "left_finger", "right_finger")
CABINET = "two_drawer_cabinet_000000"
DRAWERS = ("cabinet_to_lower_drawer", "cabinet_to_upper_drawer")
SETTINGS = {"seed": 0, "episode": 0, "num_envs": 1, "gripper_clamp": True}
PROVENANCE = ("cpu", "gpu", "gpu_uuid", "driver")
PACKAGES = ("isaacsim", "isaaclab", "torch")
SOURCES = ("simscale/configs/", "simscale/robot/", "scripts/replay_data.py",
           "uv.lock")
CAPTURE_ERRORS = (OSError, ValueError, TypeError, KeyError, RuntimeError,
                  ImportError, subprocess.CalledProcessError)
TASKS = {"PutPotOnCooktop-v0": ("pot", "cooktop"),
         "HangMugOnTree-v0": ("mug", "mug_tree"),
         "PutChargerInDrawer-v0": ("charger", "cabinet")}


def hashes(root: Path, *folders: str) -> dict[str, str]:
    result: dict[str, str] = {}
    pending = [root / folder for folder in reversed(folders)]
    while pending:
        path = pending.pop()
        if path.is_symlink():
            raise ValueError(f"replace symlink {path} with a local copy")
        if path.is_dir():
            pending.extend(sorted(path.iterdir(), reverse=True))
        elif path.is_file() and path.suffix != ".pyc":
            with path.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            result[str(path.relative_to(root))] = digest
    return result


def provenance() -> dict[str, object]:
    gpu = import_module("torch").cuda.get_device_properties(0)
    cpu = Path("/proc/cpuinfo").read_text().split("\n\n")[0]
    if subprocess.check_output(["git", "status", "--porcelain"]):
        raise ValueError("use a clean checkout to capture a baseline")
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True)
    return {"revision": revision.strip(),
            "cpu": cpu.partition("model name")[2].split("\n")[0].strip(": \t"),
            **SETTINGS, "gpu": gpu.name, "gpu_uuid": str(gpu.uuid),
            "driver": Path("/proc/driver/nvidia/version").read_text(),
            "versions": {p: version(p) for p in PACKAGES},
            "settings": hashes(Path(), *SOURCES)}


def replay(case: Path, task: str, device: str, demo: Path, dest: Path) -> None:
    dest.mkdir(parents=True)
    script = Path(__file__).resolve().with_name("replay_data.py")
    command = [
        sys.executable, script, "--task", task, "--dataset_file", demo,
        "--assets_root_path", case / "assets" / task,
        "--episode_ids", str(SETTINGS["episode"]), "--replay_mode", "action",
        "--batch_size", str(SETTINGS["num_envs"]), "--device", device,
        "--diagnostics_only", "--diagnostics_dir", str(dest), "--headless",
        "--enable_gripper_clamp", "--seed", str(SETTINGS["seed"]),
    ]
    with (dest / "replay.log").open("x") as log:
        subprocess.run(command, cwd=dest, stdout=log, stderr=subprocess.STDOUT,
                       check=True)


def trace(folder: Path, task: str, steps: int) -> Trace:
    roles = TASKS[task]
    layout: dict[str, tuple[str, ...]] = dict.fromkeys(ARMS, JOINTS)
    if "cabinet" in roles:
        layout["cabinet"] = DRAWERS
    rows: list[list[float]] = []
    with (folder / "episode_000000.jsonl").open("rb") as stream:
        errors = json.loads(stream.readline())["initial_errors"]
        for name in (*ARMS, *roles):
            fields = ["root_pose", "root_velocity"]
            if name in layout:
                fields.extend(["joint_position", "joint_velocity"])
            if any(errors[name][key] != 0 for key in fields):
                raise ValueError(f"{folder}: initial {name}: {errors[name]}")
        for step, line in enumerate(stream):
            try:
                row = json.loads(line)
                if row["frame"] != step or type(row["success"]) is not bool:
                    raise ValueError("invalid frame or success")
                joints, poses = row["joint_position"], row["root_pose"]
                if any(set(joints[k]) != set(v) for k, v in layout.items()):
                    raise ValueError(f"wrong joints: {joints}")
                if any(len(poses[role]) != 7 for role in roles):
                    raise ValueError("expected XYZ and XYZW")
                values = [joints[arm][j] for arm in ARMS for j in JOINTS]
                values.extend(v for role in roles for v in poses[role])
                if "cabinet" in layout:
                    values.extend(joints["cabinet"][j] for j in DRAWERS)
                if any(type(v) not in (float, int) for v in values):
                    raise ValueError("invalid state")
                rows.append([*map(float, values), row["success"]])
            except (KeyError, TypeError, ValueError, OverflowError) as exc:
                raise ValueError(f"{folder}: step {step}: {exc}") from exc
    if len(rows) != steps:
        raise ValueError(f"{folder}: expected {steps} frames, got {len(rows)}")
    return np.asarray(rows, dtype=np.float64)


def check_end(folder: Path) -> None:
    log = (folder / "replay.log").read_text()
    if "[INFO] Episode 0 final task success: [True]" not in log.splitlines():
        raise ValueError(f"{folder}: success unconfirmed at episode end")


def _mapping(value: object) -> TypeGuard[dict[str, object]]:
    return isinstance(value, dict)


def difference(a: object, b: object) -> str:
    if _mapping(a) and _mapping(b):
        for k in sorted(a.keys() | b.keys()):
            if k not in a or k not in b or a[k] != b[k]:
                return f"{k}: {difference(a.get(k), b.get(k))}"
    return f"{a!r} != {b!r}"


def _external(name: str, item: object) -> str | None:
    if isinstance(item, h5.ExternalLink) or getattr(item, "is_virtual", False):
        return name
    return name if getattr(item, "external", None) else None


def check(case: Path, output: Path, capture: bool) -> None:
    baseline = output if capture else case / "baseline"
    inputs = hashes(case, "fixtures", "assets")
    setup = baseline / "setup.json"
    if capture:
        setup.write_text(json.dumps(provenance(), indent=2))
    saved = json.loads(raw := setup.read_bytes())
    if not _mapping(saved):
        raise ValueError(f"expected object in {setup}")
    versions, settings = saved.get("versions"), saved.get("settings")
    for k, expected in SETTINGS.items():
        if type(saved.get(k)) is not type(expected) or saved[k] != expected:
            raise ValueError(f"{setup}: invalid {k}: {saved.get(k)}")
    rev = saved.get("revision")
    if not isinstance(rev, str) or not re.fullmatch("[a-f0-9]{40}", rev):
        raise ValueError(f"{setup}: invalid revision {rev}")
    if not _mapping(versions) or not _mapping(settings):
        raise ValueError(f"{setup}: expected versions and settings")
    for source, keys in ((saved, PROVENANCE), (versions, PACKAGES)):
        for k in keys:
            if not isinstance(v := source.get(k), str) or not v.strip():
                raise ValueError(f"{setup}: invalid {k}: {v}")
    for src in SOURCES:
        if not any(k.startswith(src) if src.endswith("/") else k == src
                   for k in settings):
            raise ValueError(f"{setup}: missing {src}")
    for k, v in settings.items():
        if not isinstance(v, str) or not re.fullmatch("[a-f0-9]{64}", v):
            raise ValueError(f"{setup}: invalid hash for {k}: {v}")
    failures: list[str] = []
    for task in TASKS:
        for device in ("cpu", "cuda:0"):
            folder = baseline / task / device
            demo = case / "fixtures" / task / f"{device}.hdf5"
            try:
                if not (case / "assets" / task).is_dir():
                    raise ValueError(f"missing assets for {task}")
                with h5.File(demo, "r") as recording:
                    link = recording.visititems_links(_external)
                    if ref := link or recording.visititems(_external):
                        raise ValueError(f"external HDF5 reference: {ref}")
                    data = recording["data"]
                    if not isinstance(data, h5.Group):
                        raise ValueError("/data must be a group")
                    if "cabinet" in TASKS[task]:
                        paths = json.loads(data.attrs["ASSETS_INSTANCE_PATHS"])
                        cabinet = PureWindowsPath(paths["cabinet"])
                        if cabinet.parts[-2:] != ("Cabinet", CABINET):
                            raise ValueError(f"expected cabinet {CABINET}")
                    if (first := next(iter(data), None)) != "demo_0":
                        raise ValueError(f"episode 0 must be demo_0: {first}")
                    episode = data[first]
                    attrs = episode.attrs
                    mode, busy = attrs.get("device"), "_in_progress" in attrs
                    if busy or type(mode) is not str or mode != device:
                        raise ValueError(f"need finished {device}, got {mode}")
                    if attrs.get("success") is not np.True_:
                        raise ValueError(f"need successful episode 0: {demo}")
                    shape = getattr(episode["actions"], "shape", None)
                if not shape or not shape[0] or shape[1:] != (14,):
                    raise ValueError(f"need YAM actions, got {shape}")
                paths = [folder / str(i) for i in range(1, 6)]
                if capture:
                    for dest in paths:
                        replay(case, task, device, demo, dest)
                runs = [trace(dest, task, shape[0]) for dest in paths]
                limits = freeze(runs)
                for dest in paths:
                    check_end(dest)
                path = folder / "tolerances.npy"
                buffer = BytesIO()
                np.save(buffer, limits)
                if capture:
                    path.write_bytes(buffer.getvalue())
                    replay(case, task, device, demo, folder / "6")
                elif path.read_bytes() != buffer.getvalue():
                    raise ValueError(f"{path}: tolerances differ")
                control = trace(folder / "6", task, shape[0])
                check_control(runs[0], control, limits)
                check_end(folder / "6")
            except CAPTURE_ERRORS as error:
                failures.append(f"{task} {device}: {error}")
    if capture:
        try:
            if inputs != (now := hashes(case, "fixtures", "assets")):
                failures.append(f"changed: {difference(inputs, now)}")
            if saved != (live := provenance()):
                failures.append(f"changed: {difference(saved, live)}")
        except CAPTURE_ERRORS as error:
            failures.append(f"after replay: {error}")
    manifest = baseline / "manifest.json"
    try:
        evidence = hashes(baseline, setup.name, *TASKS)
        if evidence.get(setup.name) != hashlib.sha256(raw).hexdigest():
            failures.append(f"changed: {setup}")
        record = {"inputs": inputs, "results": evidence, "failures": failures}
        if capture:
            manifest.write_text(json.dumps(record, indent=2))
        elif (stored := json.loads(manifest.read_bytes())) != record:
            failures.append(f"{manifest}: {difference(stored, record)}")
    except CAPTURE_ERRORS as error:
        failures.append(f"{manifest}: {error}")
    if failures:
        raise ValueError("\n".join(failures))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=["yam", "release"])
    parser.add_argument("case", type=Path)
    parser.add_argument("--capture", action="store_true")
    args = parser.parse_args()
    if args.suite == "release" and args.capture:
        parser.error("--capture requires the yam suite")
    repo = Path(__file__).resolve().parents[1]
    try:
        case = args.case.resolve()
        external = case.is_dir() and not case.is_relative_to(repo)
    except (OSError, RuntimeError) as error:
        parser.error(f"{error}: supply an accessible external case directory")
    if not external:
        parser.error(f"{case}: supply an external case directory")
    status = "failed" if args.suite == "release" else "inconclusive"
    output = case / "output" / uuid4().hex
    try:
        paths = ("output", "baseline") if args.suite == "yam" else ("output",)
        for name in paths:
            if (case / name).is_symlink():
                raise ValueError(f"{case / name}: replace symlink with a copy")
        fixtures = case / "fixtures"
        if not fixtures.is_dir():
            raise ValueError(f"{fixtures}: supply a local fixtures directory")
        output.mkdir(parents=True)
    except ValueError as error:
        sys.exit(f"{status}: {error}")
    except OSError as error:
        sys.exit(f"{status}: {error}. Check fixtures and writable output")
    try:
        sys.stdout.buffer.write(os.fsencode(output) + b"\n")
        sys.stdout.flush()
        if args.suite == "release":
            api = import_module("simscale.robot.openarm_release")
            api.check_release(fixtures / "release.toml", fixtures / "openarm")
            label = "OpenArm release"
        else:
            check(case, output, args.capture)
            label = "YAM action replay baseline"
        report = output / "passed.tmp"
        report.write_text(f"{label}\n")
        report.rename(output / "passed.txt")
    except CAPTURE_ERRORS as error:
        try:
            (output / f"{status}.txt").write_text(
                f"{error}\n", encoding="utf-8", errors="backslashreplace",
            )
        except OSError as report_error:
            sys.exit(f"{status}: {error}\nCannot save report: {report_error}")
        sys.exit(f"{status}: {error}")
    if args.suite == "yam":
        sys.stdout.write(f"{label} passed\n")


if __name__ == "__main__":
    main()
