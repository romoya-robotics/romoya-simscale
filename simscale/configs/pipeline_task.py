"""Validate integrated task YAML before starting the simulator."""

from enum import StrEnum
from math import hypot, isclose
from pathlib import Path
from typing import Annotated, Literal

import pydantic as pd
import yaml
from pydantic import Field, StrictFloat
from pydantic.dataclasses import dataclass

from simscale.evaluation.files import read_text

CONFIG = pd.ConfigDict(extra="forbid", allow_inf_nan=False)
Arm = StrEnum("Arm", "LEFT RIGHT")
Op = StrEnum("Op", "GT LT HELD SEQUENCE ALL")

type Text = Annotated[str, Field(pattern=r"\S")]
type Name = Annotated[str, Field(pattern=r"^[A-Za-z_][A-Za-z0-9_]*$")]
type Position = tuple[StrictFloat, StrictFloat, StrictFloat]
type Rotation = tuple[StrictFloat, StrictFloat, StrictFloat, StrictFloat]

def xyzw(q: Rotation) -> Rotation:
    if not isclose(hypot(*q), 1.0, abs_tol=1e-6):
        raise ValueError(f"expected a unit quaternion: {q}")
    w, x, y, z = q
    return x, y, z, w

@dataclass(frozen=True, config=CONFIG)
class PoseRange:
    object_name: Name
    min_position_m: Position
    max_position_m: Position
    min_yaw_rad: StrictFloat
    max_yaw_rad: StrictFloat
    orientation_xyzw: Annotated[
        Rotation, pd.AfterValidator(xyzw)
    ] | None = Field(default=None, alias="orientation_wxyz")

    def __post_init__(self) -> None:
        lower = (*self.min_position_m, self.min_yaw_rad)
        upper = (*self.max_position_m, self.max_yaw_rad)
        if any(a > b for a, b in zip(lower, upper, strict=True)):
            raise ValueError(f"reversed pose range: {self}")

@dataclass(frozen=True, config=CONFIG)
class Compare:
    operator: Literal[Op.GT, Op.LT]
    operands: tuple[str, StrictFloat]

@dataclass(frozen=True, config=CONFIG)
class Held:
    operator: Literal[Op.HELD]
    operands: tuple["Condition", Annotated[pd.StrictInt, Field(gt=0)]]

@dataclass(frozen=True, config=CONFIG)
class Group:
    operator: Literal[Op.SEQUENCE, Op.ALL]
    operands: Annotated[tuple["Condition", ...], Field(min_length=1)]

type Condition = Annotated[
    Compare | Held | Group, Field(discriminator="operator")
]

@dataclass(frozen=True, config=CONFIG)
class Subtask:
    arm: Arm
    object_name: Name
    end_signal: Condition | None = None

@dataclass(frozen=True, config=CONFIG)
class TaskSpec:
    name: Text
    scene_path: pd.FilePath
    objects: tuple[Name, ...]
    start_poses: tuple[PoseRange, ...]
    instruction: Text
    success: Condition
    subtasks: tuple[Subtask, ...]

    def __post_init__(self) -> None:
        path = self.scene_path
        if not path.is_absolute() or path.suffix != ".usd":
            raise ValueError(f"expected absolute .usd path: {self.scene_path}")
        starts = [p.object_name for p in self.start_poses]
        for names in (self.objects, starts):
            if len(names) != len(set(names)):
                raise ValueError(f"duplicate object in {names}")
        used = set(starts).union(s.object_name for s in self.subtasks)
        if unknown := used.difference(self.objects):
            raise ValueError(f"unknown objects: {sorted(unknown)}")
        for arm in Arm:
            tasks = [s for s in self.subtasks if s.arm == arm]
            if not tasks or any(s.end_signal is None for s in tasks[:-1]):
                raise ValueError(f"missing {arm} subtask or signal: {tasks}")
        fields = {f"{o}.{a}_m" for o in self.objects for a in "xyz"}
        pending = [self.success, *(s.end_signal for s in self.subtasks)]
        while pending:
            node = pending.pop()
            if isinstance(node, Compare) and node.operands[0] not in fields:
                raise ValueError(f"unknown state field: {node.operands[0]}")
            if isinstance(node, Held):
                pending.append(node.operands[0])
            elif isinstance(node, Group):
                pending.extend(node.operands)

class TaskLoader(yaml.SafeLoader):
    def flatten_mapping(self, node: yaml.MappingNode) -> None:
        keys = [key.value for key, _ in node.value]
        if len(keys) != len(set(keys)):
            raise ValueError(f"duplicate key in mapping at {node.start_mark}")
        super().flatten_mapping(node)

def load_task(path: Path) -> TaskSpec:
    try:
        data = yaml.load(read_text(path), Loader=TaskLoader)
    except yaml.YAMLError as error:
        raise ValueError(f"{path}: {error}") from error
    return pd.TypeAdapter(TaskSpec).validate_python(data)
