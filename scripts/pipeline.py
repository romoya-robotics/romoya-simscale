import ctypes
import fcntl
import json
import os
import subprocess
import sys
from dataclasses import replace
from enum import StrEnum
from functools import partial
from hashlib import file_digest
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory, gettempdir
from time import monotonic
from typing import Annotated
from uuid import uuid4

import pydantic as pd
import yaml
from check_pipeline import reject_constant, unique_fields
from pydantic import AfterValidator, BeforeValidator, Field, TypeAdapter
from pydantic import ValidatorFunctionWrapHandler as Handler
from pydantic.dataclasses import dataclass

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from simscale.datasets.metadata import read_asset_paths
from simscale.evaluation.files import read_text, regular_opener

canonical = partial(json.dumps, sort_keys=True)
DEBIT_S = 10
MAX_HOURS = sys.float_info.max / 3600
CONFIG = pd.ConfigDict(extra="forbid", allow_inf_nan=False)
type Name = Annotated[str, Field(pattern=r"\S")]
type Commit = Annotated[str, Field(pattern=r"^[a-fA-F0-9]{40}$")]
type Seed = Annotated[pd.StrictInt, Field(ge=0, lt=2**31)]
ComputeMode = StrEnum("ComputeMode", {"HYBRID": "hybrid", "GPU": "gpu"})
type Count = Annotated[pd.StrictInt, Field(gt=0)]
type Number = pd.StrictInt | pd.StrictFloat
Phase = StrEnum("Phase", "PREPARE TRIALS PRODUCTION")
Op = StrEnum("Op", "RESET ANNOTATE")
type Parameter = dict[str, Number | tuple[Number | Name, ...]]

def absolute(raw: str | Path, check: Handler, info: pd.ValidationInfo) -> Path:
    errors: list[str] = []
    try:
        path = Path(raw)
        if not path.is_absolute() or "\0" in str(path) or any(
            p.name == ".." and not p.is_dir() for p in (path, *path.parents)):
            raise ValueError(f"expected an absolute path: {path!r}")
        path = check(path).resolve()
        if isinstance(info.context, Inputs):
            info.context.add(info.field_name, path, errors)
        return path
    except (OSError, RuntimeError, LookupError, TypeError, AttributeError,
            OverflowError, yaml.YAMLError) as e:
        raise ValueError("\n".join((*errors, f"{raw}: {e}"))) from e

def checkout(commit: str) -> str:
    status, head = subprocess.getstatusoutput("git rev-parse HEAD")
    if status or head != commit.lower():
        raise ValueError(head if status else f"expected checkout {head}")
    return commit

def variable(value: Parameter, info: pd.ValidationInfo) -> Parameter:
    match value:
        case {"min": a, "max": b} if len(value) == 2 and isinstance(
            a, int | float) and isinstance(b, int | float) and a <= b:
            fixed = a == b
        case {"values": tuple() as choices} if len(value) == 1 and choices:
            fixed = len(set(choices)) == 1
        case _:
            raise ValueError(f"invalid parameter: {value}")
    if fixed and info.data.get("target", 1) > 1:
        raise ValueError(f"fixed parameter: {value}")
    return value

@dataclass(frozen=True, config=CONFIG)
class Start:
    phase: Phase
    operation: Op | None = None
    phase_target: Count | None = None

type Absolute = Annotated[Path, pd.WrapValidator(absolute)]
type Source = Annotated[pd.FilePath, pd.WrapValidator(absolute)]
source = TypeAdapter(Source)
type Sampling = Annotated[Parameter, AfterValidator(variable)]

@dataclass(frozen=True, config=CONFIG)
class Command:
    argv: tuple[str, ...]
    service_invocation_id: Name
    log_path: Absolute

def directory(path: Path, *errors: str, create: bool = False) -> None:
    for p in (*reversed(path.parents), path):
        if create and not p.exists():
            p.mkdir(exist_ok=True)
            sync(p.parent)
        if p.exists() and (not p.is_dir() or (p / "owner_id").is_file()):
            raise ValueError("\n".join((*errors, f"invalid parent: {p}")))

class Inputs:
    def __init__(self) -> None:
        self.data: dict[str, object] = {}
        self.valid = {("prepare", str(o)): Start(Phase.PREPARE, o) for o in Op}
        self.paths: dict[str, Path] = {}
        self.files: dict[Path, int] = {}
        self.folders: dict[Path, int] = {}
        self.log = Path(gettempdir()).resolve() / f"{uuid4().hex}.log"

    def marker(self, a: tuple[str, ...]) -> Start:
        if len(a) == 3 and a[0] in {"start", "resume"} and a[1:] in self.valid:
            return self.valid[a[1:]]
        raise ValueError(f"cannot match {a} to job settings")

    def add(self, field: str | None, path: Path, errors: list[str]) -> None:
        if field in ("task", "hdf5"):
            self.collect(path)
            if field == "task":
                data = yaml.safe_load(read_text(path))
                self.collect(source.validate_python(data["scene_path"]))
            else:
                root = self.paths.get("asset_root")
                assets = read_asset_paths(path, root)
                if root:
                    folders = TypeAdapter(tuple[Absolute, ...])
                    folders.validate_python(assets.values(), context=self)
            return
        if self.log.is_relative_to(path) and os.access(path.parent, os.W_OK):
            self.log = path.parent / self.log.name
        if field in (None, "lerobot"):
            errors += [f"{k} overlaps input" for k, p in self.paths.items()
                      if k != "asset_root" and p.is_relative_to(path)]
            if not path.is_dir() or not any(path.iterdir()):
                errors.append(f"missing or empty input directory: {path}")
            else:
                self.collect(path)
        else:
            errors += [f"{k} overlaps {field}" for k, p in self.paths.items()
                      if path.is_relative_to(p) or p.is_relative_to(path)]
            self.paths[field] = path
            job = self.paths.get("job_path")
            if field == "output_path" and path.exists() and not (
                path.is_dir() and job and (job / "journal.json").exists()):
                errors.append(f"occupied output_path: {path}")
            directory(path.parent if field == "output_path" else path, *errors)
        if errors:
            raise ValueError("\n".join(errors))

    def collect(self, path: Path) -> None:
        if path.is_file():
            self.files.setdefault(path, path.stat().st_ctime_ns)
        elif path not in self.folders:
            self.folders[path] = path.stat().st_ctime_ns
            for child in path.iterdir():
                self.collect(child)

@dataclass(frozen=True, config=CONFIG)
class Recording:
    asset_root: Annotated[Absolute, pd.types.PathType("dir")]
    task: Source
    robot: Name
    controller: Name
    view: Name
    seed: Seed
    output_path: Absolute

@dataclass(frozen=True, config=CONFIG)
class Demonstration:
    hdf5: Source
    lerobot: Absolute | None = None

def target(n: int, info: pd.ValidationInfo) -> int:
    if isinstance(ctx := info.context, Inputs):
        ctx.valid["production", str(n)] = Start(Phase.PRODUCTION, None, n)
        if n > 10:
            ctx.valid["trials", "10"] = Start(Phase.TRIALS, None, 10)
    return n

type GPU = tuple[Name, Annotated[pd.StrictInt, Field(ge=0)]]
layout = TypeAdapter(tuple[tuple[GPU, ...], tuple[object]])

@dataclass(frozen=True, config=CONFIG)
class Settings:
    task: Source
    robot: Name
    demonstrations: Annotated[tuple[Demonstration, ...], Field(min_length=1)]
    target: Annotated[Count, AfterValidator(target)]
    compute_mode: ComputeMode
    gpus: Annotated[tuple[GPU, ...], pd.PlainValidator(
        lambda v: layout.validate_python((v, v))[0])]
    generators_per_gpu: Annotated[Count, Field(le=1)]
    envs_per_generator: Count
    seed: Seed
    time_limit_h: Annotated[pd.StrictFloat, Field(gt=0, le=MAX_HOURS)]
    randomization: dict[Name, Sampling] = Field(default_factory=dict)

@dataclass(frozen=True, config=CONFIG)
class Job:
    job_id: Name
    asset_root: Annotated[Absolute, pd.types.PathType("dir")]
    job_path: Absolute
    output_path: Absolute
    caller_commit: Commit
    simscale_commit: Annotated[Commit, AfterValidator(checkout)]
    settings: Settings

@dataclass(frozen=True, config=CONFIG)
class Journal:
    owner_id: Name
    job: dict[str, object]
    remaining_s: Annotated[pd.StrictFloat, Field(ge=0)]
    next_seed: Annotated[pd.StrictInt, Field(ge=0, le=2**31)]
    commands: tuple[Command, ...]
    starts: tuple[Start, ...]
    decisions: tuple[dict[str, object], ...]
    input_hashes: dict[Path, str]
    output_hashes: dict[Absolute, str]

    def save(self, path: Path) -> None:
        with NamedTemporaryFile(dir=path.parent, delete_on_close=False) as tmp:
            tmp.write(TypeAdapter(Journal).dump_json(self, exclude_none=True))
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

def read_json(path: Path, inputs: Inputs | None = None) -> dict[str, object]:
    try:
        raw = read_text(source.validate_python(path))
    except OSError as error:
        raise ValueError(str(error)) from error
    data = json.loads(raw, object_pairs_hook=unique_fields,
                      parse_constant=reject_constant)
    parsed = TypeAdapter(dict[str, object]).validate_python(data)
    if inputs:
        inputs.data = parsed
    return parsed

def claim(output: Path, journal: Journal) -> None:
    if not journal.commands and not output.exists():
        directory(output.parent, create=True)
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

def digest(path: Path) -> str:
    with open(path, "rb", opener=regular_opener) as stream:
        return file_digest(stream, "sha256").hexdigest()

def coordinate(job: Job, inputs: Inputs, cmd: Command, step: Start) -> None:
    path = job.job_path / "journal.json"
    initial = cmd.argv[1:4] == ("start", "prepare", "reset")
    if (fresh := not path.exists()) and not initial:
        raise ValueError("need start prepare reset")
    owner = uuid4().hex if fresh else read_json(path)["owner_id"]
    directory(job.job_path, create=True)
    with open(job.job_path / "job.lock", "a", opener=regular_opener) as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError(f"busy job lock: {lock.name}") from error
        spec = canonical(inputs.data)
        if canonical(read_json(Path(cmd.argv[-1]))) != spec:
            raise ValueError(f"changed job: {cmd.argv[-1]}")
        if path.exists():
            journal = TypeAdapter(Journal).validate_python(read_json(path))
            if owner != journal.owner_id or canonical(journal.job) != spec:
                raise ValueError(f"owner_id or job mismatch: {path}")
            if not set(journal.starts).issubset(inputs.valid.values()):
                raise ValueError(f"invalid starts: {journal.starts}")
        else:
            if not fresh or not isinstance(owner, str):
                raise ValueError(f"missing journal: {path}")
            journal = Journal(owner, inputs.data, job.settings.time_limit_h
                              * 3600, job.settings.seed, (), (), (), {}, {})
            journal.save(path)
        if not (old := journal.input_hashes) and not initial:
            raise ValueError("need start prepare reset to initialize inputs")
        if (step in journal.starts) != (cmd.argv[1] == "resume"):
            raise ValueError(f"start/resume mismatch for {step}")
        claim(job.output_path, journal)
        if left_s := journal.remaining_s:
            journal = replace(journal, commands=(*journal.commands, cmd),
                              remaining_s=max(0.0, left_s - DEBIT_S))
            journal.save(path)
        started_s = monotonic()
        try:
            if old and (delta := inputs.files.keys() ^ old.keys()):
                raise ValueError(f"changed input paths: {sorted(delta)}")
            hashes = {p: digest(p) for p in (inputs.files if left_s else old)}
            if old and (changed := hashes.items() ^ old.items()):
                raise ValueError(f"changed inputs: {sorted(dict(changed))}")
            outputs = {p: p.stat().st_ctime_ns for p in journal.output_hashes}
            for p, expected in journal.output_hashes.items():
                if digest(p) != expected:
                    raise ValueError(f"changed output: {p}")
            for p, ns in (outputs | inputs.files | inputs.folders).items():
                if p.stat().st_ctime_ns != ns:
                    raise ValueError(f"changed during snapshot: {p}")
            journal = replace(journal, input_hashes=hashes)
        finally:
            remaining_s = max(0.0, left_s - (monotonic() - started_s))
            if left_s:
                replace(journal, remaining_s=remaining_s).save(path)
        if not remaining_s:
            raise ValueError(f"time budget exhausted: {path}")

def run(inputs: Inputs, argv: tuple[str, ...]) -> None:
    if Path.cwd() != Path(__file__).resolve().parents[1]:
        raise ValueError(f"expected checkout root, got {Path.cwd()}")
    cli, src = argv[1:-1], Path(argv[-1])
    load = BeforeValidator(lambda p: read_json(p, inputs))
    if cli and cli[0] == "record":
        record = TypeAdapter(tuple[Annotated[Recording, load], tuple[()]])
        record.validate_python((src, cli[1:]), context=inputs)
        raise ValueError("recording unavailable")
    parse = BeforeValidator(inputs.marker)
    schema = TypeAdapter(tuple[Annotated[Job, load], Annotated[Start, parse]])
    job, step = schema.validate_python((src, cli), context=inputs)
    inputs.log.touch(mode=0o600, exist_ok=False)
    coordinate(job, inputs, Command(argv, uuid4().hex, inputs.log), step)
    raise ValueError(f"{step.phase} execution unavailable")

if __name__ == "__main__":
    inputs = Inputs()
    try:
        run(inputs, tuple(sys.argv))
    except (OSError, ValueError, KeyError, TypeError, RecursionError) as error:
        inputs.log.write_text(f"{error}\n")
        sys.exit(f"{error}\nlog: {inputs.log}")
