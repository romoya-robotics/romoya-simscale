"""Evaluate a policy across task object selections in GPU batches.

Each GPU runs one worker process at a time. Every worker evaluates 50 (or the
requested number of) simulator environments together; no per-episode process
or per-episode model call is launched.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import ExitStack
from datetime import datetime, timezone
from hashlib import file_digest, sha256
from importlib.machinery import PathFinder
from itertools import pairwise
import json
import math
from operator import attrgetter
import os
from pathlib import Path
import re
import select
import shlex
from shutil import copyfileobj
from stat import S_ISREG
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Lock
from typing import Any

from inotify_simple import INotify, flags

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from simscale.configs import get_task_config
from simscale.configs import loader
from simscale.evaluation.arguments import parse_rollout_args
from simscale.evaluation.assets import discover_asset_selections, task_roles
from simscale.evaluation.files import check_file, read_text, regular_opener, write_text
from simscale.evaluation.protocol import action_steps, episode_targets, result_checksum, summarize_results
from simscale.evaluation.video import validate_episode_videos, validate_video_dimensions
from simscale.robot.spec import RobotSpec, get_robot

type WorkerImports = tuple[tuple[str, ...], tuple[str, ...]]
type Versions = dict[Path, tuple[int, ...]]
type InputFiles = dict[Path, list[tuple[str, str]]]
_file_version = attrgetter("st_dev", "st_ino", "st_size", "st_mtime_ns", "st_ctime_ns")


def _asset_category(value: str) -> tuple[str, str]:
    role, separator, category = value.partition("=")
    if not separator or not role or not category:
        raise argparse.ArgumentTypeError("Use TASK_OBJECT=CATEGORY")
    return role, category


def _raise_scan_error(error: OSError) -> None:
    raise error


def _scan_tree(root: Path) -> tuple[Versions, Versions]:
    files: Versions = {}
    directories: Versions = {}
    for directory, _, names in root.walk(on_error=_raise_scan_error):
        directories[directory] = _file_version(directory.stat())
        for name in names:
            path = directory / name
            info = path.stat()
            if not S_ISREG(info.st_mode):
                raise ValueError(f"Expected a regular evaluation input file: {path}")
            files[path] = _file_version(info)
    return files, directories


def _worker_option(flag: str, value: str | Path | int) -> list[str]:
    """Bind option-like text while keeping staged paths replaceable by flag."""
    text = str(value)
    if not text.startswith("-"):
        return [flag, text]
    if isinstance(value, Path):
        return [flag, str(value.absolute())]
    return [f"{flag}={text}"]


def _prepare_worker(command: list[str], device: str, directory: str, snapshots: dict[str, str]) -> tuple[list[str], dict[str, str]]:
    command = command.copy()
    for flag, contents in snapshots.items():
        snapshot = Path(directory) / f"{flag[2:]}.json"
        snapshot.write_text(contents)
        command[command.index(flag) + 1] = str(snapshot)
    environment = dict(os.environ, PYTHONPYCACHEPREFIX=directory, PYTHONDONTWRITEBYTECODE="1")
    if device != "cpu":
        environment["CUDA_VISIBLE_DEVICES"] = device
    return command, environment


def _worker_imports(command: list[str], device: str, modules: list[str], snapshots: dict[str, str]) -> WorkerImports:
    with TemporaryDirectory() as directory:
        output = Path(directory) / "paths.json"
        command, environment = _prepare_worker(command, device, directory, snapshots)
        subprocess.check_call(
            [command[0], "-X", f"simscale_report_path={output}", "-X", f"simscale_modules={json.dumps(modules)}", *command[1:]],
            env=environment,
            stdout=subprocess.DEVNULL,
        )
        paths, origins = json.loads(output.read_bytes())
    if not isinstance(paths, list) or not paths or not all(isinstance(path, str) for path in paths):
        raise ValueError(f"Invalid worker search path: {paths!r}")
    for name, origin in zip(modules, origins, strict=True):
        if not origin:
            raise ValueError(f"Cannot resolve module {name!r} for --devices entry {device}")
    return tuple(paths), tuple(origins)


def _input_files(
    args: argparse.Namespace, config: dict[str, Any], imports: WorkerImports, checkpoints: set[Path],
) -> tuple[InputFiles, Versions]:
    roots, origins = imports
    paths: InputFiles = {}
    versions: Versions = {}
    for root in checkpoints:
        if root.is_dir():
            for directory, _, names in root.walk(on_error=_raise_scan_error):
                versions[directory] = _file_version(directory.stat())
                paths.update((directory / name, []) for name in names)
        elif root.exists():
            paths[root] = []
    for module in (m for m in (args.policy, config.get("model")) if isinstance(m, str) and m):
        search = list(dict.fromkeys(roots))
        for part in module.partition(":")[0].split("."):
            specs = [spec for entry in search if (spec := PathFinder.find_spec(part, [entry]))]
            for rank, spec in enumerate(specs):
                if spec.origin:
                    if (data := Path(spec.origin).absolute().parent / "data").is_dir():
                        versions[data] = _file_version(data.stat())
                        paths.update((p, []) for p in data.iterdir() if p.name.endswith(".npz") and p not in paths)
                    path = Path(getattr(spec.loader, "archive", spec.origin))
                    paths.setdefault(path.absolute(), []).append((f"{module}:{rank}" if rank else module, spec.origin))
            search = [loc for spec in specs for loc in spec.submodule_search_locations or ()]
    if missing := set(origins) - {origin for bindings in paths.values() for _, origin in bindings}:
        raise ValueError(f"Worker modules outside tracked search path: {missing}")
    for path in paths:
        info = path.stat()
        if not S_ISREG(info.st_mode):
            raise ValueError(f"Expected a regular evaluation input file: {path}")
        versions[path] = _file_version(info)
    return paths, versions


def _check_rendering(
    args: argparse.Namespace, modalities: list[str], rendering: dict[str, Any], robot: RobotSpec,
) -> None:
    def positive_int(key: str, override: int | None) -> int:
        value = rendering[key] if override is None else override
        if type(value) is not int or value <= 0:
            raise ValueError(f"rendering.{key} must be a positive integer, got {value!r}")
        return value

    width = positive_int("render_width", args.camera_width)
    height = positive_int("render_height", args.camera_height)
    factor = positive_int("image_downsample_factor", args.image_downsample_factor)
    if "rgb" in modalities and (width % factor or height % factor):
        raise ValueError(f"RGB dimensions {width}x{height} must be divisible by the downsample factor {factor}")
    if args.record_video:
        cameras = [f"{name}_camera_rgb" for name in robot.camera_names]
        if args.video_camera not in cameras:
            raise ValueError(f"Invalid --video-camera {args.video_camera!r}. Choose from {cameras}")
        validate_video_dimensions(width // factor, height // factor)


def _settings_digest(
    args: argparse.Namespace, files: InputFiles, versions: Versions, policy_config: dict,
    task_overrides: dict, task_config: dict, robot: RobotSpec,
) -> str:
    excluded = {
        "asset_category", "assets_root", "devices", "dry_run", "output_root",
        "pairing", "policy_config", "resume", "task_overrides",
    }
    settings = {key: value for key, value in vars(args).items() if key not in excluded}
    settings["policy_config_contents"] = policy_config
    settings["task_overrides_contents"] = task_overrides
    settings["task_config"] = task_config
    settings["robot_config"] = robot.raw
    directories = sorted(str(path) for path in versions.keys() - files.keys())
    settings.update(signature_version=25, directories=directories, files={})
    for path, bindings in sorted(files.items()):
        with open(path, "rb", opener=regular_opener) as stream:
            settings["files"][str(path)] = file_digest(stream, "sha256").hexdigest(), bindings
    encoded = json.dumps(settings, separators=(",", ":"), default=str)
    return sha256(encoded.encode()).hexdigest()


def _read_result(output: Path) -> dict[str, Any]:
    try:
        result = json.loads(read_text(output))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid result in {output}: {exc}") from exc
    if not isinstance(result, dict):
        raise ValueError(f"Expected an evaluation result object in {output}")
    if missing := {"assets_instance_paths", "model_path", "success_rate", "q_score"} - result.keys():
        raise ValueError(f"Missing {sorted(missing)} in {output}")
    for key in ("n_episodes", "n_action_steps", "timeout_steps"):
        if type(value := result.get(key)) is not int or value <= 0:
            raise ValueError(f"Invalid {key} in {output}: {value!r}")
    if type(rate := result["success_rate"]) not in (int, float) or not 0 <= rate <= 1:
        raise ValueError(f"Invalid success_rate in {output}: {rate!r}")
    if (score := result["q_score"]) is not None and (type(score) not in (int, float) or not math.isfinite(score)):
        raise ValueError(f"Invalid q_score in {output}: {score!r}")
    if result.get("result_sha256") != result_checksum(result):
        raise ValueError(f"Invalid result checksum in {output}")
    return result


def _prepare_video_directory(directory: Path, *, resume: bool) -> None:
    """Keep recordings from an incomplete pair when starting its evaluation again."""
    if not directory.is_dir() or not any(directory.iterdir()):
        return
    if not resume:
        raise FileExistsError(
            f"Recordings already exist in {directory}; pass --resume or choose a new output root"
        )
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    archive = directory.with_name(f"videos_interrupted_{timestamp}")
    suffix = 1
    while archive.exists():
        archive = directory.with_name(f"videos_interrupted_{timestamp}_{suffix}")
        suffix += 1
    directory.rename(archive)
    print(f"Saved incomplete recordings in {archive}")


def main() -> int:
    """Distribute asset selections across devices and write the rollout summary."""
    with ExitStack() as resources:
        return _evaluate(resources)


def _evaluate(resources: ExitStack) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True)
    parser.add_argument("--assets-root", type=Path,
                        help="Objects root (default: ./objects)")
    parser.add_argument("--asset-category", action="append", type=_asset_category,
                        metavar="TASK_OBJECT=CATEGORY",
                        help="Category folder for a task object; repeat for every object to override task YAML categories")
    parser.add_argument("--pairing", choices=["by-index", "cartesian"], default="by-index")
    parser.add_argument("--policy", required=True, help="Python MODULE:FACTORY")
    parser.add_argument("--policy-config", type=Path)
    parser.add_argument("--task-description", help="Text instruction passed to every policy observation")
    parser.add_argument("--task-overrides", type=Path)
    parser.add_argument("--output-root", type=Path,
                        help="Generated output (default: ./results/<task>)")
    parser.add_argument("--devices", default="0", help="Comma-separated GPU IDs, e.g. 0,1,2; or cpu")
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--num-envs", type=int, default=50)
    parser.add_argument("--timeout-steps", type=int, default=540)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--observations", default="rgb,proprioception")
    parser.add_argument("--camera-width", type=int)
    parser.add_argument("--camera-height", type=int)
    parser.add_argument("--image-downsample-factor", type=int)
    parser.add_argument("--enable-domain-randomization", action="store_true")
    parser.add_argument("--hdris-path")
    parser.add_argument("--materials-path")
    parser.add_argument("--use-unseen-materials", action="store_true")
    parser.add_argument("--record-video", action="store_true",
                        help="Record every completed episode in every parallel environment")
    parser.add_argument("--headless", action="store_true",
                        help="Run without a visible Kit viewport; faster for unattended evaluation")
    parser.add_argument("--video-camera", default="top_camera_rgb",
                        help="RGB observation key to record")
    parser.add_argument("--resume", action="store_true",
                        help="Skip matching complete results; restart interrupted pairs and keep their videos")
    parser.add_argument("--dry-run", action="store_true")
    args, modalities = parse_rollout_args(parser)
    task_name = args.task.rsplit("-v", 1)[0]
    args.assets_root = args.assets_root or Path("objects")
    args.output_root = args.output_root or Path("results") / task_name

    def config_paths(root: Path = Path(loader.__file__).parent) -> set[Path]:
        paths: set[Path] = set()
        for directory, _, names in root.walk(on_error=_raise_scan_error):
            paths.add(directory)
            paths.update(directory / name for name in names if name.endswith(".yaml"))
        return paths

    configs = {p: _file_version(p.stat()) for p in config_paths()}
    roles = dict(args.asset_category) if args.asset_category else task_roles(args.task)
    if args.asset_category and len(roles) != len(args.asset_category):
        parser.error("Pass each task object once")
    devices = [item.strip() for item in args.devices.split(",")]
    if not devices or any(not item for item in devices) or ("cpu" in devices and len(devices) != 1):
        parser.error("--devices must be comma-separated GPU IDs or cpu")
    duplicate = False
    if all(re.fullmatch("[0-9]{1,10}", d) and int(d) < 2**31 for d in devices):
        devices = [str(int(d)) for d in devices]
        duplicate = len(set(devices)) != len(devices)
    elif devices != ["cpu"]:
        uuid = "00000000-0000-0000-0000-000000000000"
        if devices[0].startswith("MIG-GPU-"):
            full = uuid.replace("0", "[0-9a-fA-F]")
            index = "(?:0|[1-9][0-9]*)"
            valid = all(re.fullmatch(f"MIG-GPU-{full}/{index}/{index}", d) for d in devices)
            duplicate = len({d.lower() for d in devices}) != len(devices)
        else:
            shapes = [re.sub("[0-9a-fA-F]", "0", d) for d in devices]
            valid = any(all(len(s) > len(prefix) and (prefix + uuid).startswith(s) for s in shapes)
                        for prefix in ("GPU-", "MIG-"))
            duplicate = any(b.startswith(a) for a, b in pairwise(sorted(d.lower() for d in devices)))
        if not valid:
            parser.error(f"Invalid --devices list. Use GPU indices, GPU UUIDs or MIG IDs in one format: {args.devices}")
    if duplicate:
        parser.error(f"Duplicate GPU IDs in --devices: {args.devices}")
    if args.record_video and "rgb" not in modalities:
        parser.error("--record-video requires rgb observations")
    pairs = discover_asset_selections(args.assets_root, roles, pairing=args.pairing)
    if not pairs:
        parser.error("No asset selections found")
    worker = Path(__file__).resolve().parents[2] / "simscale/evaluation/worker.py"
    records = []
    for pair in pairs:
        output = args.output_root / pair.name / "eval_metadata.json"
        command = [sys.executable, str(worker), *_worker_option("--task", args.task),
                   *_worker_option("--policy", args.policy), *_worker_option("--output", output),
                   "--episodes", str(args.episodes), "--num-envs", str(args.num_envs),
                   "--timeout-steps", str(args.timeout_steps), "--seed", str(args.seed),
                   "--observations", args.observations]
        if args.headless:
            command.append("--headless")
        if args.dry_run:
            for role, path in pair.assets.items():
                command += _worker_option("--asset", f"{role}={path}")
        for flag, value in [
            ("--policy-config", args.policy_config),
            ("--task-description", args.task_description),
            ("--task-overrides", args.task_overrides),
            ("--hdris-path", args.hdris_path),
            ("--materials-path", args.materials_path),
            ("--camera_width", args.camera_width),
            ("--camera_height", args.camera_height),
            ("--image_downsample_factor", args.image_downsample_factor),
        ]:
            if value is not None:
                command += _worker_option(flag, value)
        if args.enable_domain_randomization:
            command.append("--enable-domain-randomization")
        if args.use_unseen_materials:
            command.append("--use-unseen-materials")
        if args.record_video:
            command += _worker_option("--record-video-dir", output.parent / "videos")
            command += _worker_option("--video-camera", args.video_camera)
        records.append((pair, output, command))

    if args.dry_run:
        for index, (pair, output, command) in enumerate(records):
            device = "pending resume checks" if args.resume else devices[index % len(devices)]
            print(f"{pair.name}: device={device} "
                  f"assets={pair.assets} output={output}")
            print(shlex.join(command))
        return 0

    destination = args.output_root / "evaluation_summary.json"
    check_file(destination)
    for _, output, _ in records:
        check_file(output)
        check_file(output.parent / ".eval_run_signature")
        check_file(output.parent / "worker.log")
    parent_watch = resources.enter_context(INotify())
    watched: set[Path] = set()

    def watch_parents(paths: Iterable[Path]) -> None:
        mask = flags.MOVE_SELF | flags.DELETE_SELF | flags.ONLYDIR
        for path in paths:
            for parent in path.absolute().parents:
                if parent in watched:
                    break
                try:
                    parent_watch.add_watch(parent, mask)
                except OSError as error:
                    raise OSError(error.errno, error.strerror, parent) from error
                watched.add(parent)

    configs.update((p, _file_version(p.stat())) for p in (args.policy_config, args.task_overrides) if p)
    watch_parents(configs)
    policy_config = json.loads(read_text(args.policy_config)) if args.policy_config else {}
    task_overrides = json.loads(read_text(args.task_overrides)) if args.task_overrides else {}
    if not isinstance(policy_config, dict):
        parser.error("--policy-config must contain a JSON object")
    if not isinstance(task_overrides, dict):
        parser.error("--task-overrides must contain a JSON object")
    task_config = get_task_config(args.task, "evaluation", task_overrides)
    robot = get_robot("yam", overrides=task_config.get("robot"))
    _check_rendering(args, modalities, task_config["rendering"], robot)
    import_spec = re.compile(r"[^:\s]+:[^:\s]+")
    if not import_spec.fullmatch(args.policy):
        raise ValueError(f"--policy must be MODULE:FACTORY, got {args.policy!r}")
    modules = [args.policy.partition(":")[0]]
    if args.policy == "simscale.evaluation.yam_policy_wrapper:create_policy":
        model = policy_config.get("model")
        if not isinstance(model, str) or not import_spec.fullmatch(model):
            raise ValueError(f"Policy config needs model=MODULE:CLASS, got {model!r}")
        modules.append(model.partition(":")[0])
    checkpoints: set[Path] = set()
    for key in ("model_path", "checkpoint"):
        value = policy_config.get(key)
        if value is not None and not isinstance(value, str):
            raise ValueError(f"{key} must be a string, got {value!r}")
        if value:
            checkpoints.add(Path(value).expanduser().absolute())
    watch_parents(root for root in checkpoints if root.exists())
    expected_model_path = policy_config.get("model_path", policy_config.get("checkpoint"))
    expected_steps = action_steps(policy_config["n_action_steps"]) if "n_action_steps" in policy_config else None

    paths = {path for pair in pairs for path in pair.assets.values()}
    resolved = {path: Path(path).expanduser().resolve(strict=True) for path in paths}
    roots = set(resolved.values())
    dataset = args.assets_root.expanduser().resolve()
    parents = {p for root in roots for p in root.parents if p.is_relative_to(dataset)}
    output_root = args.output_root.resolve()
    if output_root in parents or any(output_root.is_relative_to(root) for root in roots):
        raise ValueError(f"Choose an output directory separate from asset directories: {output_root}")
    watch_parents(roots)
    versions_by_root = {root: _scan_tree(root) for root in roots}
    staging = Path(resources.enter_context(TemporaryDirectory())).resolve()
    copies = {root: staging / str(i) / root.parent.name / root.name for i, root in enumerate(roots)}
    digests = {}
    for root, (members, directories) in versions_by_root.items():
        contents: dict[str, str | None] = {str(path.relative_to(root)): None for path in directories}
        for directory in contents:
            (copies[root] / directory).mkdir(parents=True, exist_ok=True)
        for member in members:
            relative = member.relative_to(root)
            with open(member, "rb", opener=regular_opener) as source, (copies[root] / relative).open("x+b") as copy:
                copyfileobj(source, copy)
                os.fchmod(copy.fileno(), 0o400)
                copy.seek(0)
                contents[str(relative)] = file_digest(copy, "sha256").hexdigest()
        digests[root] = sha256(json.dumps(contents, sort_keys=True).encode()).hexdigest()

    snapshots = {
        flag: json.dumps(settings)
        for flag, source, settings in (("--policy-config", args.policy_config, policy_config),
                                       ("--task-overrides", args.task_overrides, task_overrides))
        if source is not None
    }
    imports: dict[WorkerImports, str] = {}
    for pair, _, command in records:
        for role, path in pair.assets.items():
            command += _worker_option("--asset", f"{role}={copies[resolved[path]]}")
        command += ["--device", "cpu" if devices == ["cpu"] else "cuda:0"]
        for device in devices:
            imports[_worker_imports(command, device, modules, snapshots)] = f"{device} (pair {pair.name})"
    first, *others = imports

    def worker_inputs() -> tuple[InputFiles, Versions]:
        inputs = _input_files(args, policy_config, first, checkpoints)
        for other in others:
            if other[1] != first[1] or _input_files(args, policy_config, other, checkpoints) != inputs:
                raise ValueError(f"Evaluation inputs differ on devices {imports[first]} and {imports[other]}")
        return inputs

    files, versions = worker_inputs()
    watch_parents(versions)
    settings_digest = _settings_digest(args, files, versions, policy_config, task_overrides, task_config, robot)

    def check_inputs(roots: Iterable[Path]) -> None:
        poller = select.poll()
        poller.register(parent_watch, select.POLLIN)
        if poller.poll(0):
            raise ValueError("An input or asset changed during this run. A parent directory moved or was deleted.")
        for root in roots:
            if _scan_tree(root) != versions_by_root[root]:
                raise ValueError(f"Evaluation asset changed during this run: {root}")
        current, current_versions = worker_inputs()
        for path in current_versions.keys() | versions.keys():
            if current.get(path) != files.get(path) or current_versions.get(path) != versions.get(path):
                raise ValueError(f"Evaluation inputs changed during this run: {path}")
        for path in configs.keys() | config_paths():
            if _file_version(path.stat()) != configs.get(path):
                raise ValueError(f"Evaluation inputs changed during this run: {path}")

    targets = episode_targets(args.episodes, args.num_envs) if args.record_video else ()

    def read_pair(output: Path, assets: dict[str, str], signature: str, staged: Path | None = None) -> dict[str, Any]:
        path = staged or output
        result = _read_result(path)
        expected = {
            "n_episodes": args.episodes,
            "assets_instance_paths": assets,
            "model_path": expected_model_path,
            "timeout_steps": args.timeout_steps,
        }
        if staged is None or "run_signature" in result:
            expected["run_signature"] = signature
        for field, value in expected.items():
            if result.get(field) != value:
                raise ValueError(f"Evaluation result {field}={result.get(field)!r} does not match {value!r} in {path}")
        rate = result["success_rate"]
        if round(rate * args.episodes) / args.episodes != rate:
            raise ValueError(f"Invalid success_rate={rate} for n_episodes={args.episodes} in {path}")
        if targets:
            validate_episode_videos(output.parent / "videos", targets, rate)
        return result

    def check_steps(steps: int, path: Path) -> None:
        if expected_steps is not None and steps != expected_steps:
            raise ValueError(f"n_action_steps {steps} does not match {expected_steps} in {path}")

    type Job = tuple[Path, list[str], dict[str, str], str]
    queues: list[list[Job]] = [[] for _ in devices]
    asset_sources: dict[Path, dict[str, Path]] = {}
    completed: dict[Path, tuple[dict[str, Any], float]] = {}
    publication_lock = Lock()
    next_queue: int | None = None
    physics_mode = "cpu" if devices == ["cpu"] else "gpu"
    for index, (pair, output, command) in enumerate(records):
        if output in asset_sources:
            raise ValueError(f"Duplicate evaluation output: {output}")
        instances = {role: resolved[path] for role, path in pair.assets.items()}
        asset_sources[output] = instances
        assets = {role: str(root) for role, root in instances.items()}
        content = {role: digests[root] for role, root in instances.items()}
        encoded = json.dumps([settings_digest, first[1], assets, content])
        signature = f"{physics_mode}:{sha256(encoded.encode()).hexdigest()}"
        signature_file = output.parent / ".eval_run_signature"
        if output.parent.exists() and any(output.parent.iterdir()):
            if not args.resume:
                raise FileExistsError(f"Evaluation exists in {output.parent}. Pass --resume or choose a new output root.")
            stored = read_text(signature_file).strip() if signature_file.is_file() else ""
            if (previous := stored.rpartition(":")[0] or "unknown") != physics_mode:
                raise ValueError(f"{output.parent}: saved physics mode is {previous}, requested {physics_mode}. Use a new output root.")
            if stored != signature:
                raise ValueError(f"Evaluation has different run settings or inputs: {output.parent}. Choose a new output root.")
            if output.exists():
                saved = read_pair(output, assets, signature)
                check_steps(saved["n_action_steps"], output)
                completed[output] = saved, output.stat().st_mtime
                expected_steps = saved["n_action_steps"]
                continue
        if next_queue is None:
            next_queue = index % len(devices)
        queues[next_queue].append((output, command, assets, signature))
        next_queue = (next_queue + 1) % len(devices)

    def run_queue(device: str, jobs: list[Job]) -> None:
        nonlocal expected_steps
        for output, command, assets, signature in jobs:
            sources = asset_sources[output]
            check_inputs(sources.values())
            staged_assets = {role: str(copies[root]) for role, root in sources.items()}
            signature_file = output.parent / ".eval_run_signature"
            output.parent.mkdir(parents=True, exist_ok=True)
            if any(output.parent.iterdir()) and (not signature_file.is_file() or output.exists()):
                raise FileExistsError(f"Evaluation directory changed after preflight: {output.parent}")
            if signature_file.exists():
                if not args.resume:
                    raise FileExistsError(
                        f"An interrupted evaluation exists in {output.parent}; pass --resume or choose a new output root"
                    )
                if read_text(signature_file).strip() != signature:
                    raise ValueError(
                        f"Interrupted evaluation has different run settings: {output.parent}. "
                        "Choose a new output root."
                    )
            else:
                with TemporaryDirectory(dir=args.output_root) as directory:
                    pending = Path(directory) / signature_file.name
                    pending.write_text(signature + "\n")
                    pending.rename(signature_file)
            _prepare_video_directory(output.parent / "videos", resume=args.resume)
            with TemporaryDirectory(dir=output.parent) as directory, open(output.parent / "worker.log", "w", opener=regular_opener) as log:
                command, environment = _prepare_worker(command, device, directory, snapshots)
                staged = Path(directory) / output.name
                command[command.index("--output") + 1] = str(staged)
                execution = subprocess.run(command, env=environment, stdout=log,
                                           stderr=subprocess.STDOUT, check=False)
                if execution.returncode:
                    raise RuntimeError(f"{output.parent.name} failed on {device}. See {log.name}")
                if not staged.is_file():
                    raise RuntimeError(f"{output.parent.name} exited without writing {output}")
                saved = read_pair(output, staged_assets, signature, staged)
                check_inputs(sources.values())
                with publication_lock:
                    check_steps(saved["n_action_steps"], staged)
                    saved["assets_instance_paths"] = assets
                    saved["run_signature"] = signature
                    saved["result_sha256"] = result_checksum(saved)
                    write_text(staged, json.dumps(saved, indent=2) + "\n")
                    modified = staged.stat().st_mtime
                    staged.replace(output)
                    expected_steps = saved["n_action_steps"]
                    completed[output] = saved, modified
                print(f"[evaluation] Published {output}", file=log)

    check_inputs(roots)
    with ThreadPoolExecutor(max_workers=len(devices)) as pool:
        futures = [pool.submit(run_queue, device, jobs) for device, jobs in zip(devices, queues, strict=True) if jobs]
        for future in as_completed(futures):
            future.result()
    per_asset = []
    for output in sorted(completed):
        saved, modified = completed[output]
        per_asset.append({
            **saved,
            "timestamp": datetime.fromtimestamp(modified, timezone.utc)
            .isoformat(timespec="seconds").replace("+00:00", "Z"),
        })
    summary = summarize_results(per_asset)
    with TemporaryDirectory(dir=args.output_root) as directory:
        pending = Path(directory) / destination.name
        pending.write_text(json.dumps(summary, indent=2) + "\n")
        check_file(destination)
        if destination.exists():
            pending.chmod(destination.stat().st_mode & 0o777)
        pending.replace(destination)
    print(f"{len(completed)} asset selections; global success="
          f"{summary['global_success_rate']:.3f}; {destination}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
