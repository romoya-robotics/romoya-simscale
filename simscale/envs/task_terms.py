"""Reusable Isaac Lab manager terms for manipulation tasks."""

from collections.abc import Mapping, Sequence

from isaaclab.envs import mdp
from isaaclab.managers import (
    EventTermCfg,
    RewardTermCfg,
    SceneEntityCfg,
    TerminationTermCfg,
)
from isaaclab.utils import configclass

from simscale.configs import pose_range_for
from simscale.envs.conditions import Result, TaskProgress
from simscale.utils.task_logic import (
    check_obj_below_table,
    compute_sparse_success_reward,
)


def evaluate_task(
    progress: TaskProgress, env_id: int, step_id: int,
    positions_m: Mapping[str, Sequence[float]],
) -> Result:
    """Evaluate success and signals from environment-frame positions."""
    state = {
        f"{name}.{axis}_m": value
        for name in progress.task.objects
        for axis, value in zip("xyz", positions_m[name], strict=True)
    }
    return progress.step(env_id, step_id, state)


def object_pose_reset(task: str, name: str) -> EventTermCfg:
    """Sample a named scene object's reset pose using the task's configured ranges."""
    return EventTermCfg(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": pose_range_for(task, name),
            "velocity_range": {},
            "asset_cfg": SceneEntityCfg(name, body_names=".*"),
        },
    )


def below_table(name: str, table_z: float, margin: float = 0.01) -> TerminationTermCfg:
    """End an episode when the object's origin falls below the table by the given margin."""
    return TerminationTermCfg(
        func=check_obj_below_table,
        params={"asset_cfg": SceneEntityCfg(name), "table_z": table_z, "margin": margin},
    )


def check_task_success(env):
    """Return the current full-success flag for each parallel environment."""
    return env.get_task_success()


@configclass
class SparseSuccessRewardsCfg:
    """Credit one unit of episode return when the task first reaches full success."""

    sparse_success_reward = RewardTermCfg(func=compute_sparse_success_reward, weight=1.0)


@configclass
class TaskTerminationsCfg:
    """End on time limit or full success. Tasks can add object-specific failure terms."""

    time_out = TerminationTermCfg(func=mdp.time_out, time_out=True)
    task_success = TerminationTermCfg(func=check_task_success)
