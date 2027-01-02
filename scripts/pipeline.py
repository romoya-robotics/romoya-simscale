"""Validate integrated recording and generation requests before launch."""

import ctypes
import fcntl
import json
import os
import subprocess
import sys
from dataclasses import replace
from enum import StrEnum
from hashlib import file_digest
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from time import monotonic
from typing import Annotated
from uuid import uuid4

import pydantic as pd
import yaml
from check_pipeline import reject_constant, unique_fields
from pydantic import AfterValidator, BeforeValidator, Field, TypeAdapter
from pydantic.dataclasses import dataclass

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from simscale.datasets.metadata import read_asset_paths
from simscale.evaluation.files import read_text, regular_opener

MAX_HOURS = sys.float_info.max / 3600
CONFIG = pd.ConfigDict(extra="forbid", allow_inf_nan=False)
type Name = Annotated[str, Field(pattern=r"\S")]
type Commit = Annotated[str, Field(pattern=r"^[a-fA-F0-9]{40}$")]
type Seed = Annotated[pd.StrictInt, Field(ge=0, lt=2**31)]
type Count = Annotated[pd.StrictInt, Field(gt=0)]
type Number = pd.StrictInt | pd.StrictFloat
type Marker = dict[str, str | int]
type Parameter = Range | Choices


def absolute(value: object, handler: pd.ValidatorFunctionWrapHandler) -> Path:
    try:
        path: Path = handler(value)
        if not path.is_absolute() or "\0" in str(path):
            raise ValueError(f"expected an absolute path: {path!r}")
        return path.resolve()
    except (OSError, RuntimeError) as error:
        raise ValueError(str(error)) from error


def checkout(commit: str) -> str:
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True)
    if commit.lower() != head.strip():
        raise ValueError(f"expected checkout {head.strip()}, got {commit}")
    return commit


type Destination = Annotated[Path, pd.WrapValidator(absolute)]
type Folder = Annotated[pd.DirectoryPath, pd.WrapValidator(absolute)]
type Source = Annotated[pd.FilePath, pd.WrapValidator(absolute)]


def task_files(value: object) -> tuple[Path, Path]:
    task = TypeAdapter(Source).validate_python(value)
    try:
        data = yaml.safe_load(task.read_text(encoding="utf-8"))
        return task, TypeAdapter(Source).validate_python(data["scene_path"])
    except (yaml.YAMLError, OSError, ValueError, KeyError, TypeError) as error:
        raise ValueError(f"{task} scene_path: {error}") from error


type TaskFiles = Annotated[tuple[Path, Path], BeforeValidator(task_files)]


class ComputeMode(StrEnum):
    HYBRID = "hybrid"
    GPU = "gpu"


@dataclass(frozen=True, config=CONFIG)
class Recording:
    asset_root: Folder
    task: TaskFiles
    robot: Name
    controller: Name
    view: Name
    seed: Seed
    output_path: Destination


@dataclass(frozen=True, config=CONFIG)
class Demonstration:
    hdf5: Source
    lerobot: Folder | None = None


@dataclass(frozen=True, config=CONFIG)
class Range:
    min: Number
    max: Number

    def __post_init__(self) -> None:
        if self.min > self.max:
            raise ValueError(f"reversed range: {self}")


@dataclass(frozen=True, config=CONFIG)
class Choices:
    values: Annotated[tuple[Number | Name, ...], Field(min_length=1)]


def variable(value: Parameter, info: pd.ValidationInfo) -> Parameter:
    fixed = (value.min == value.max if isinstance(value, Range)
             else len(set(value.values)) == 1)
    if fixed and info.data.get("target", 1) > 1:
        raise ValueError(f"fixed parameter: {value}")
    return value


def marker(args: tuple[str, str], info: pd.ValidationInfo) -> Marker:
    phase, arg = args
    match phase, arg, info.context:
        case "prepare", "reset" | "annotate", _:
            return {"phase": phase, "operation": arg}
        case "trials", "10", {"target": int() as n} if n > 10:
            return {"phase": phase, "phase_target": 10}
        case "production", _, {"target": int() as n} if arg == str(n):
            return {"phase": phase, "phase_target": n}
        case _:
            raise ValueError(f"invalid request: {phase} {arg}")


def separate(output: Path, info: pd.ValidationInfo) -> Path:
    job = info.data.get("job_path")
    if job and (output.is_relative_to(job) or job.is_relative_to(output)):
        raise ValueError(f"job_path {job} overlaps output_path {output}")
    return output


type Sampling = Annotated[Parameter, AfterValidator(variable)]
type Step = Annotated[Marker, BeforeValidator(marker)]


@dataclass(frozen=True, config=CONFIG)
class Settings:
    task: TaskFiles
    robot: Name
    demonstrations: Annotated[tuple[Demonstration, ...], Field(min_length=1)]
    target: Count
    compute_mode: ComputeMode
    gpus: tuple[tuple[Name, Annotated[pd.StrictInt, Field(ge=0)]]]
    generators_per_gpu: Annotated[Count, Field(le=1)]
    envs_per_generator: Count
    seed: Seed
    time_limit_h: Annotated[pd.StrictFloat, Field(gt=0, le=MAX_HOURS)]
    randomization: dict[Name, Sampling] = Field(default_factory=dict)


@dataclass(frozen=True, config=CONFIG)
class Job:
    job_id: Name
    job_path: Destination
    output_path: Annotated[Destination, AfterValidator(separate)]
    asset_root: Folder
    caller_commit: Commit
    simscale_commit: Annotated[Commit, AfterValidator(checkout)]
    settings: Settings


@dataclass(frozen=True, config=CONFIG)
class Command:
    argv: tuple[str, ...]
    service_invocation_id: Name
    log_path: Destination


@dataclass(frozen=True, config=CONFIG)
class Journal:
    owner_id: Name
    job: dict[str, object]
    remaining_s: Annotated[pd.StrictFloat, Field(ge=0)]
    next_seed: Annotated[pd.StrictInt, Field(ge=0, le=2**31)]
    commands: tuple[Command, ...]
    starts: tuple[Marker, ...]
    decisions: tuple[dict[str, object], ...]
    input_hashes: dict[str, str]
    output_hashes: dict[str, str]

    def save(self, path: Path) -> None:
        with NamedTemporaryFile(dir=path.parent, delete_on_close=False) as tmp:
            tmp.write(TypeAdapter(Journal).dump_json(self))
            tmp.flush()
            os.fsync(tmp.fileno())
            Path(tmp.name).replace(path)
            sync(path.parent)


def sync(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def read_json(path: Path) -> dict[str, object]:
    data: object = json.loads(
        TypeAdapter(Source).validate_python(path).read_text("utf-8"),
        object_pairs_hook=unique_fields, parse_constant=reject_constant,
    )
    return TypeAdapter(dict[str, object]).validate_python(data)


def claim(output: Path, journal: Journal) -> None:
    if not journal.commands and not output.exists():
        output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=output.parent) as new:
            identity = Path(new) / "owner_id"
            identity.write_text(journal.owner_id)
            sync(identity)
            sync(Path(new))
            rename = ctypes.CDLL(None, use_errno=True).renameat2
            if rename(-100, os.fsencode(new), -100, os.fsencode(output), 1):
                code = ctypes.get_errno()
                raise OSError(code, os.strerror(code), str(output))
            sync(output.parent)
    if read_text(output / "owner_id") != journal.owner_id:
        raise ValueError(f"owner_id mismatch in {output}")


def fail_scan(error: OSError) -> None:
    raise error


def inputs(job: Job) -> set[Path]:
    settings = job.settings
    files = set(settings.task)
    folders: set[Path] = set()
    for demo in settings.demonstrations:
        files.add(demo.hdf5)
        if demo.lerobot:
            folders.add(demo.lerobot)
        assets = read_asset_paths(demo.hdf5, job.asset_root)
        folders.update(Path(path) for path in assets.values())
    for folder in folders:
        for dest in (job.job_path, job.output_path):
            if dest.is_relative_to(folder.resolve()):
                raise ValueError(f"{dest} overlaps input {folder}")
        for root, _, names in folder.walk(on_error=fail_scan):
            files.update(root / name for name in names)
    return files


def snapshot(files: set[Path]) -> dict[str, str]:
    hashes: dict[str, str] = {}
    for path in files:
        with open(path, "rb", opener=regular_opener) as stream:
            hashes[str(path)] = file_digest(stream, "sha256").hexdigest()
    return hashes


def coordinate(
    job: Job, original: dict[str, object], command: Command, step: Marker,
) -> None:
    path = job.job_path / "journal.json"
    fresh = not path.exists()
    initial = command.argv[1:4] == ("start", "prepare", "reset")
    if fresh and not initial:
        raise ValueError("need start prepare reset")
    owner = uuid4().hex if fresh else read_json(path)["owner_id"]
    files = inputs(job)
    job.job_path.mkdir(parents=True, exist_ok=True)
    if fresh:
        sync(job.job_path.parent)
    with (job.job_path / "job.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError(f"busy job lock: {lock.name}") from error
        if path.exists():
            journal = TypeAdapter(Journal).validate_python(read_json(path))
            if journal.owner_id != owner or original != journal.job:
                raise ValueError(f"owner_id or job mismatch: {path}")
        else:
            if not fresh or not isinstance(owner, str):
                raise ValueError(f"missing journal: {path}")
            journal = Journal(
                owner, original, job.settings.time_limit_h * 3600,
                job.settings.seed, (), (), (), {}, {},
            )
            journal.save(path)
        if not journal.input_hashes and not initial:
            raise ValueError("need start prepare reset to initialize inputs")
        if (step in journal.starts) != (command.argv[1] == "resume"):
            raise ValueError(f"start/resume mismatch for {step}")
        claim(job.output_path, journal)
        budget = journal.remaining_s
        if budget:
            journal = replace(
                journal, commands=(*journal.commands, command),
                remaining_s=max(0.0, budget - 10),
            )
            journal.save(path)
        started = monotonic()
        try:
            hashes = snapshot(files)
            changed = hashes.items() ^ journal.input_hashes.items()
            if journal.input_hashes and changed:
                raise ValueError(f"changed inputs: {sorted(dict(changed))}")
            journal = replace(journal, input_hashes=hashes)
        finally:
            remaining = max(0.0, budget - (monotonic() - started))
            if budget:
                replace(journal, remaining_s=remaining).save(path)
        if not remaining:
            raise ValueError(f"time budget exhausted: {path}")


def run(command: Command) -> None:
    if Path.cwd() != Path(__file__).resolve().parents[1]:
        raise ValueError(f"expected checkout root, got {Path.cwd()}")
    match command.argv:
        case [_, "record", source]:
            TypeAdapter(Recording).validate_python(read_json(Path(source)))
            raise ValueError("recording unavailable")
        case [_, "start" | "resume", phase, arg, source]:
            original = read_json(Path(source))
        case _:
            raise ValueError(f"invalid pipeline request: {command.argv}")
    job, step = TypeAdapter(tuple[Job, Step]).validate_python(
        (original, (phase, arg)), context=original.get("settings")
    )
    coordinate(job, original, command, step)
    raise ValueError(f"{phase} execution unavailable")


if __name__ == "__main__":
    with NamedTemporaryFile(mode="w", suffix=".log", delete=False) as log:
        try:
            run(Command(tuple(sys.argv), uuid4().hex, Path(log.name)))
        except (OSError, ValueError, KeyError, TypeError, RecursionError,
                subprocess.CalledProcessError) as error:
            log.write(f"{error}\n")
            sys.exit(f"{error}\nlog: {log.name}")
