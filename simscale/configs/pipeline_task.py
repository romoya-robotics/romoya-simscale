"""Validate integrated task YAML before starting the simulator."""

from enum import StrEnum
from math import cos, degrees, hypot, inf, isclose, sin
from pathlib import Path
from random import Random
from typing import Annotated, Literal

import numpy as np
import pydantic as pd
import yaml
from pydantic import Discriminator, Field, StrictFloat
from pydantic.dataclasses import dataclass

from simscale.evaluation.files import read_text

CONFIG = pd.ConfigDict(extra="forbid", allow_inf_nan=False)
Arm = StrEnum("Arm", "LEFT RIGHT")
Op = StrEnum("Op", "GT LT HELD SEQUENCE ALL")

type Text = Annotated[str, Field(pattern=r"\S")]
type Name = Annotated[str, Field(pattern=r"^[A-Za-z_][A-Za-z0-9_]*$")]
type Matrix = np.typing.NDArray[np.float64]
type Position = tuple[StrictFloat, StrictFloat, StrictFloat]
type Rotation = tuple[StrictFloat, StrictFloat, StrictFloat, StrictFloat]

def xyzw(q: Rotation) -> Rotation:
    norm = hypot(*q)
    if not isclose(norm, 1.0, abs_tol=1e-6):
        raise ValueError(f"expected a unit quaternion: {q}")
    w, x, y, z = q
    return x / norm, y / norm, z / norm, w / norm

@dataclass(frozen=True, config=CONFIG)
class PoseRange:
    object_name: Name
    min_position_m: Position
    max_position_m: Position
    min_yaw_rad: StrictFloat
    max_yaw_rad: StrictFloat
    orientation_xyzw: Annotated[Rotation, pd.AfterValidator(xyzw)] | None = (
        Field(default=None, alias="orientation_wxyz"))

    def __post_init__(self) -> None:
        lo = (*self.min_position_m, degrees(self.min_yaw_rad))
        hi = (*self.max_position_m, degrees(self.max_yaw_rad))
        if self.min_yaw_rad > self.max_yaw_rad or not all(
                0 <= b - a < inf for a, b in zip(lo, hi, strict=True)):
            raise ValueError(f"invalid pose range: {self}")

    def sample(self, basis: Matrix, rng: Random) -> Matrix:
        """Sample a world transform in USD row-vector order."""
        goal = np.eye(4)
        bounds = zip(self.min_position_m, self.max_position_m, strict=True)
        goal[3, :3] = [rng.uniform(*b) for b in bounds]
        if self.orientation_xyzw:
            u, scales, _ = np.linalg.svd(basis)
            stretch = (u * scales) @ u.T
            *xyz, w = self.orientation_xyzw
            cross = np.cross(xyz, stretch)
            basis = stretch + 2 * np.cross(xyz, cross + w * stretch)
        yaw_rad = rng.uniform(self.min_yaw_rad, self.max_yaw_rad)
        c, s = cos(yaw_rad), sin(yaw_rad)
        goal[:3, :3] = basis @ [[c, s, 0], [-s, c, 0], [0, 0, 1]]
        return goal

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

type Condition = Annotated[Compare | Held | Group, Discriminator("operator")]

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
    def compose_mapping_node(self, anchor: object) -> yaml.MappingNode:
        node = super().compose_mapping_node(anchor)  # pyright: ignore
        if node.tag != self.DEFAULT_MAPPING_TAG:
            raise ValueError(f"unexpected {node.tag} at {node.start_mark}")
        keys: set[str] = set()
        for key, _ in node.value:
            if not isinstance(key, yaml.ScalarNode) or key.value in keys:
                raise ValueError(f"invalid or duplicate key {key.value!r}")
            keys.add(key.value)
        return node

    def construct_object(self, node: yaml.Node, deep: bool = False) -> object:
        if node.tag == "tag:yaml.org,2002:binary":
            raise ValueError(f"unexpected {node.tag} at {node.start_mark}")
        try:
            return super().construct_object(node, deep)  # pyright: ignore
        except (LookupError, AttributeError, OverflowError, ValueError) as e:
            raise ValueError(f"invalid {node.tag} at {node.start_mark}") from e

def load_task(path: Path) -> TaskSpec:
    try:
        data = yaml.load(read_text(path), Loader=TaskLoader)
        return pd.TypeAdapter(TaskSpec).validate_python(data)
    except (yaml.YAMLError, ValueError, OverflowError) as error:
        raise ValueError(f"{path}: {error}") from error
