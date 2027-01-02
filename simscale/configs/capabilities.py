"""Versioned records for offline startup checks."""

import json
from dataclasses import dataclass, field, fields, is_dataclass
from enum import StrEnum
from types import EllipsisType

FORMAT_VERSION = 1


class Stage(StrEnum):
    TELEOPERATION = "teleoperation"
    REPLAY = "replay"
    ANNOTATION = "annotation"
    GENERATION = "generation"
    EVALUATION = "evaluation"


class ComputeMode(StrEnum):
    HYBRID = "hybrid"
    GPU = "gpu"


class Source(StrEnum):
    DEFAULT = "default"
    YAML = "yaml"
    RECORDING = "recording"
    CLI = "cli"
    PROFILE = "profile"
    OVERRIDE = "override"


class Repeat(StrEnum):
    LAST = "last"
    APPEND = "append"


class Merge(StrEnum):
    REPLACE = "replace"
    RECURSIVE = "recursive"


class Operator(StrEnum):
    EQ = "="
    NE = "!="
    LT = "<"
    LE = "<="
    GT = ">"
    GE = ">="
    IN = "in"
    CONTAINS = "contains"
    PRESENT = "present"


type Json = str | int | float | bool | list[Json] | dict[str, Json] | None
type Test = tuple[str, Operator, Json]
type Names = tuple[str, ...]


@dataclass(frozen=True)
class Input:
    """Sources run from lowest to highest priority. Omit an unset default."""

    type: str
    sources: tuple[Source, ...]
    aliases: Names = ()
    default: Json | EllipsisType = ...
    repeat: Repeat = Repeat.LAST
    merge: Merge = Merge.REPLACE
    choices: tuple[Json, ...] | None = None
    task_defaults: dict[str, Json] | None = None
    robot_defaults: dict[str, Json] | None = None
    valid_names: dict[str, Names] | None = None
    required_roles: dict[str, Names] | None = None
    devices: dict[str, ComputeMode] | None = None
    consumers: Names | None = None


@dataclass(frozen=True)
class Command:
    script: str
    yaml_mode: str
    inputs: dict[str, Input]


@dataclass(frozen=True)
class Combination:
    stage: Stage
    task: str
    robot: str
    compute_mode: ComputeMode
    controller: str | None = None
    reason: str | None = None

    def __post_init__(self) -> None:
        if self.stage == Stage.TELEOPERATION:
            if not self.controller or not self.controller.strip():
                raise ValueError(f"Expected a controller: {self.controller!r}")
        elif self.controller is not None:
            raise ValueError(f"Unexpected controller: {self.controller!r}")
        if self.reason is not None and not self.reason.strip():
            raise ValueError(f"Expected a nonblank reason: {self.reason!r}")

    @property
    def supported(self) -> bool:
        return self.reason is None


@dataclass(frozen=True)
class Rule:
    when: tuple[Test, ...]
    require: tuple[Test, ...]


@dataclass(frozen=True)
class Property:
    unit: str
    targets: Names
    activation: Names
    limits: dict[str, Json]
    timing: str
    restoration: str
    sharing: str


@dataclass(frozen=True)
class Capabilities:
    tasks: dict[str, Names] = field(default_factory=dict[str, Names])
    robots: Names = ()
    controllers: Names = ()
    commands: dict[Stage, Command] = field(
        default_factory=dict[Stage, Command]
    )
    combinations: tuple[Combination, ...] = ()
    rules: dict[str, Rule] = field(default_factory=dict[str, Rule])
    properties: dict[str, Property] = field(
        default_factory=dict[str, Property]
    )
    format_version: int = field(init=False, default=FORMAT_VERSION)
    compute_modes: tuple[ComputeMode, ...] = field(
        init=False, default=tuple(ComputeMode)
    )
    state_fields: tuple[()] = field(init=False, default=())
    operators: tuple[()] = field(init=False, default=())


def _record_fields(record: object) -> dict[str, object]:
    if not is_dataclass(record) or isinstance(record, type):
        raise TypeError(f"Expected a capability record: {record!r}")
    result: dict[str, object] = {}
    for item in fields(record):
        value = getattr(record, item.name)
        if value is not ... and (value is not None or item.name == "default"):
            result[item.name] = value
    if isinstance(record, Combination):
        result["supported"] = record.supported
    return result


def export_json(records: Capabilities) -> str:
    return json.dumps(
        records,
        default=_record_fields,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def check_format_version(document: object) -> None:
    match document:
        case {"format_version": object() as version}:
            if type(version) is not int or version != FORMAT_VERSION:
                raise ValueError(f"Unsupported format_version: {version!r}")
        case _:
            raise ValueError("Expected a JSON object with format_version")
