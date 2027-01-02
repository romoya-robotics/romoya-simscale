"""Check pipeline task scenes or standalone evaluation previews."""

import argparse
import json
import re
import shlex
import subprocess
import sys
import traceback
from dataclasses import dataclass
from importlib import import_module
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Never

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from simscale.configs.pipeline_task import TaskSpec, load_task
from simscale.envs.conditions import TaskProgress

type Json = list[object] | dict[str, object] | str | int | float | None


@dataclass(frozen=True)
class Case:
    name: str
    seed: int
    asset_root: str
    task: TaskSpec | None

    def __post_init__(self) -> None:
        if not self.name.strip() or not self.name.isprintable():
            raise ValueError(f"need a nonblank printable name: {self.name!r}")
        if isinstance(self.seed, bool) or not 0 <= self.seed < 2**31:
            raise ValueError(f"need 0 <= recording.seed < 2**31: {self.seed}")
        if not Path(self.asset_root).is_absolute() or re.search(
            r"[\0\ud800-\udfff]", self.asset_root
        ):
            raise ValueError(
                f"need an absolute UTF-8 job.asset_root: {self.asset_root!r}"
            )


def reject_constant(value: str) -> Never:
    raise ValueError(f"invalid JSON number: {value}")


def unique_fields(pairs: list[tuple[str, object]]) -> dict[str, object]:
    fields: dict[str, object] = {}
    for key, value in pairs:
        if key in fields:
            raise ValueError(f"duplicate JSON key: {key!r}")
        fields[key] = value
    return fields


def parse_case(entry: object, suite: str) -> Case:
    task = None
    if suite == "task":
        match entry:
            case {"recording": {"task": str() as path}}:
                if not Path(path).is_absolute():
                    raise ValueError(f"need absolute recording.task: {path!r}")
                task = load_task(Path(path))
            case _:
                raise ValueError(f"need string recording.task in {entry!r}")
    match entry:
        case {
            "name": str() as name,
            "recording": {"seed": int() as seed},
            "job": {"asset_root": str() as root},
        }:
            return Case(name, seed, root, task)
        case _:
            raise ValueError(
                "expected string name, integer recording.seed and string "
                f"job.asset_root, got {entry!r}"
            )


def read_cases(path: Path, suite: str) -> list[Case]:
    if not path.is_absolute():
        raise ValueError("expected an absolute case file path")
    data: Json = json.loads(
        path.read_text(encoding="utf-8"),
        parse_constant=reject_constant,
        object_pairs_hook=unique_fields,
    )
    if not isinstance(data, list) or not data:
        raise ValueError("expected a nonempty JSON array")
    cases: dict[str, Case] = {}
    for index, entry in enumerate(data, 1):
        try:
            case = parse_case(entry, suite)
        except ValueError as error:
            raise ValueError(f"case {index}: {error}") from error
        if case.name in cases:
            raise ValueError(f"case {index}: duplicate name {case.name!r}")
        cases[case.name] = case
    return list(cases.values())


def check_preview(case: Case, device: str) -> None:
    with TemporaryDirectory() as output:
        result = subprocess.run(
            [
                sys.executable, "scripts/eval/evaluate.py", "--dry-run",
                "--task", "PutPotOnCooktop-v0",
                "--assets-root", case.asset_root,
                "--asset-category", "pot=Pot_eval",
                "--asset-category", "cooktop=Cooktop_eval",
                "--policy",
                "simscale.evaluation.programs.scripted_policy:create_policy",
                "--task-description", "put the pot on the cooktop",
                "--output-root", output,
                "--devices", device,
                "--seed", str(case.seed),
            ],
            stdout=subprocess.PIPE,
            check=False,
        )
    if result.returncode:
        raise ValueError(f"evaluate.py exited with {result.returncode}")
    root = Path(case.asset_root).resolve()
    if (root / "objects").is_dir():
        root /= "objects"
    preview = StringIO(result.stdout.decode(sys.stdout.encoding))
    commands = shlex.shlex(preview, posix=True)
    commands.whitespace = "\n"
    commands.whitespace_split = True
    commands.commenters = ""
    for pair in ("000000", "000003", "000004"):
        assets = {
            "pot": str(root / f"Pot_eval/cooking_pot_{pair}"),
            "cooktop": str(root / f"Cooktop_eval/induction_cooktop_{pair}"),
        }
        expected = (
            f"{pair}: device={device} assets={assets} "
            f"output={output}/{pair}/eval_metadata.json\n"
        )
        observed = preview.read(len(expected))
        if observed != expected:
            raise ValueError(
                f"expected {pair} assignment: {expected!r}, got {observed!r}"
            )
        if not commands.get_token():
            raise ValueError(f"missing worker command for {pair}")
    if extra := preview.read():
        raise ValueError(f"unexpected preview output: {extra!r}")


def check_tasks(cases: list[Case]) -> None:
    launch = import_module("simscale.envs.launcher")
    parser = argparse.ArgumentParser()
    launch.add_simulation_args(parser)
    app = launch.launch_app(parser.parse_args(["--headless", "--device=cpu"]))
    label = "task setup"
    try:
        scene = import_module("simscale.envs.tasks.pipeline_scene")
        evaluate = import_module("simscale.envs.task_terms").evaluate_task
        gf, usd, geo = map(import_module, ("pxr.Gf", "pxr.Usd", "pxr.UsdGeom"))
        for case in cases:
            label = case.name
            task = case.task
            assert task is not None
            source = usd.Stage.Open(str(task.scene_path))
            stage = scene.load_scene(task, case.seed)
            root = stage.GetDefaultPrim()
            baseline = source.GetDefaultPrim()
            cache = geo.XformCache(stage.GetStartTimeCode())
            edits = stage.GetSessionLayer().GetPrimAtPath(root.GetPath())
            changed = set(edits.nameChildren.keys()) if edits else set[str]()
            expected = {p.object_name for p in task.start_poses}
            if source.GetRootLayer().dirty or changed != expected:
                raise ValueError(f"unexpected scene edits: {changed}")
            positions: dict[str, tuple[float, ...]] = {}
            for name in task.objects:
                pose = cache.GetLocalToWorldTransform(root.GetChild(name))
                if name not in expected:
                    child = baseline.GetChild(name)
                    before = cache.GetLocalToWorldTransform(child)
                    if not gf.IsClose(pose, before, 1e-9):
                        raise ValueError(f"unexpected pose change: {name}")
                positions[name] = tuple(pose.ExtractTranslation())
            for p in task.start_poses:
                xyz = positions[p.object_name]
                bounds = zip(xyz, p.min_position_m, p.max_position_m,
                             strict=True)
                if any(not a - 1e-9 <= v <= b + 1e-9 for v, a, b in bounds):
                    raise ValueError(f"out of range: {p.object_name} {xyz}")
            success, signals = evaluate(TaskProgress(task), 0, 0, positions)
            sys.stdout.write(f"{case.name}: {success=} {signals=}\n")
        sys.stdout.flush()
    except BaseException:
        sys.stderr.write(f"{label} failed\n")
        traceback.print_exc()
        sys.stderr.flush()
        app.close(exit_code=1)
        raise
    app.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=["standalone", "task"])
    parser.add_argument("case", type=Path, help="absolute JSON case file path")
    args = parser.parse_args()
    try:
        cases = read_cases(args.case, args.suite)
    except (OSError, ValueError, RecursionError) as error:
        parser.error(f"{args.case}: {error}")
    if args.suite == "task":
        check_tasks(cases)
        return
    for case in cases:
        for device in ("cpu", "0"):
            try:
                check_preview(case, device)
            except (OSError, ValueError) as error:
                sys.exit(f"{args.case}: {case.name}, device={device}: {error}")
            sys.stdout.write(
                f"{case.name}: evaluation preview passed on device={device}\n"
            )


if __name__ == "__main__":
    main()
