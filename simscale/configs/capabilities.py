"""Versioned records for offline startup checks."""

import json
from collections.abc import Mapping
from dataclasses import dataclass, field, fields, is_dataclass
from enum import StrEnum
from math import isfinite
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


class InputType(StrEnum):
    BOOLEAN = "boolean"
    INTEGER = "integer"
    NUMBER = "number"
    STRING = "string"
    LIST = "list"
    MAP = "map"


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
    """Sources ascend in priority. Task defaults override robot defaults."""

    type: InputType
    sources: tuple[Source, ...]
    aliases: Names = ()
    default: Json | EllipsisType = ...
    repeat: Repeat = Repeat.LAST
    merge_override: Merge | None = None
    item_type: InputType | None = None
    length: int | None = None
    choices: tuple[Json, ...] | None = None
    task_defaults: Mapping[str, Json] | None = None
    robot_defaults: Mapping[str, Json] | None = None
    valid_names: Mapping[str, Names] | None = None
    required_roles: Mapping[str, Names] | None = None
    devices: Mapping[str, ComputeMode] | None = None
    consumers: Names | None = None

    def __post_init__(self) -> None:
        if self.merge == Merge.RECURSIVE and self.type != InputType.MAP:
            raise ValueError(f"Invalid recursive merge for {self.type} input")
        if self.type == InputType.LIST:
            if self.item_type is None:
                raise ValueError("Missing list item_type")
            if self.length is not None and (
                type(self.length) is not int or self.length < 0
            ):
                raise ValueError(f"Invalid list length: {self.length!r}")
        elif self.item_type is not None or self.length is not None:
            raise ValueError(
                f"Unexpected {self.item_type=}, {self.length=} for {self.type}"
            )

    @property
    def merge(self) -> Merge:
        if self.merge_override is not None:
            return self.merge_override
        return Merge.RECURSIVE if self.type == InputType.MAP else Merge.REPLACE


@dataclass(frozen=True)
class Command:
    script: str
    yaml_mode: str
    inputs: Mapping[str, Input]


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
class Bound:
    value: float
    inclusive: bool

    def __post_init__(self) -> None:
        if isinstance(self.value, bool) or (
            not isinstance(self.value, int) and not isfinite(self.value)
        ):
            raise ValueError(f"Invalid bound: {self.value!r}")


@dataclass(frozen=True)
class Limits:
    min: Bound | None = None
    max: Bound | None = None

    def __post_init__(self) -> None:
        lo, hi = self.min, self.max
        if not lo or not hi:
            return
        if lo.value > hi.value:
            raise ValueError(f"Invalid limits: {lo.value} > {hi.value}")
        if lo.value == hi.value and not (lo.inclusive and hi.inclusive):
            raise ValueError(f"Empty interval: {lo} to {hi}")


@dataclass(frozen=True)
class Property:
    unit: str
    targets: Names
    activation: tuple[Test, ...]
    meaning: str
    limits: Limits
    timing: str
    restoration: str
    sharing: str


@dataclass(frozen=True)
class StateField:
    name: str
    unit: str = "m"
    type: str = "number"
    shape: tuple[()] = ()
    frame: str = "environment"
    robots: str = "*"
    tasks: str = "pipeline"
    objects: str = "declared"


@dataclass(frozen=True)
class ConditionOperator:
    name: str
    operands: Names
    result: str = "boolean"


@dataclass(frozen=True)
class Capabilities:
    tasks: Mapping[str, Names] = field(default_factory=dict[str, Names])
    robots: Names = ()
    controllers: Names = ()
    commands: Mapping[Stage, Command] = field(
        default_factory=dict[Stage, Command]
    )
    combinations: tuple[Combination, ...] = ()
    rules: Mapping[str, Rule] = field(default_factory=dict[str, Rule])
    properties: Mapping[str, Property] = field(
        default_factory=dict[str, Property]
    )
    format_version: int = field(init=False, default=FORMAT_VERSION)
    compute_modes: tuple[ComputeMode, ...] = field(
        init=False, default=tuple(ComputeMode)
    )
    state_fields: tuple[StateField, ...] = field(init=False, default=tuple(
        StateField(f"{{object}}.{axis}_m") for axis in "xyz"
    ))
    operators: tuple[ConditionOperator, ...] = field(init=False, default=(
        ConditionOperator("gt", ("field_m", "number_m")),
        ConditionOperator("lt", ("field_m", "number_m")),
        ConditionOperator("all", ("condition", "condition...")),
        ConditionOperator("held", ("condition", "positive_integer")),
        ConditionOperator("sequence", ("condition", "condition...")),
    ))


def _record_fields(record: object) -> dict[str, object]:
    if isinstance(record, Mapping):
        return {**record}
    if not is_dataclass(record) or isinstance(record, type):
        raise TypeError(f"Expected a capability record: {record!r}")
    result: dict[str, object] = {}
    for item in fields(record):
        value = getattr(record, item.name)
        if value is not ... and (value is not None or item.name == "default"):
            result[item.name] = value
    if isinstance(record, Input):
        result.pop("merge_override", None)
        result["merge"] = record.merge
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
        case {}:
            raise ValueError("Missing format_version")
        case _:
            raise ValueError(
                f"Expected a JSON object with format_version, got {document!r}"
            )
