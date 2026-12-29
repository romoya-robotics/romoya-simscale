from typing import Any

import pytest
import torch

from simscale.utils.replay import ReplayTimeline

type State = dict[str, dict[str, dict[str, torch.Tensor]]]


class Episode:
    def __init__(
        self,
        width: int,
        saved: slice,
        *,
        fingers_m: tuple[float, ...] = (0.0,) * 4,
    ) -> None:
        arm = torch.zeros(4, width // 2 - 1)
        finger = torch.tensor(fingers_m).reshape(4, 1)
        positions = torch.cat((arm, finger), dim=1)
        poses = torch.zeros(4, 7)
        poses[:, 2] = torch.tensor([0.30, 0.27, 0.22, 0.17])
        poses[:, 6] = 1

        def snapshot(rows: slice) -> State:
            return {
                "articulation": {
                    "left_arm": {"joint_position": positions[rows]},
                    "right_arm": {
                        "joint_position": torch.zeros_like(positions[rows])
                    },
                },
                "rigid_object": {"pot": {"root_pose": poses[rows]}},
            }

        self.initial = snapshot(slice(1))
        self.states = snapshot(saved)
        self.data: dict[str, Any] = {
            "states": self.states,
            "actions": torch.arange(3 * width, dtype=torch.float32).reshape(
                3, width
            ),
            "obs": {
                "left_arm_joint_pos": arm[:3],
                "left_gripper_state": finger[:3],
                "right_arm_joint_pos": arm[:3],
                "right_gripper_state": torch.zeros_like(finger[:3]),
            },
        }

    def get_initial_state(self) -> State:
        return self.initial

    def get_state(self, index: int) -> State | None:
        if index >= len(self.states["rigid_object"]["pot"]["root_pose"]):
            return None
        return {
            kind: {
                name: {
                    key: value[index, None] for key, value in fields.items()
                }
                for name, fields in objects.items()
            }
            for kind, objects in self.states.items()
        }


def height_m(state: State | None) -> float:
    assert state is not None
    return state["rigid_object"]["pot"]["root_pose"][0, 2].item()


@pytest.mark.parametrize("width", [14, 16])
@pytest.mark.parametrize(
    "saved",
    [slice(3), slice(4), slice(1, 4)],
    ids=["pre", "pre-terminal", "post"],
)
def test_stationary_arms_with_moving_object(
    width: int, saved: slice, caplog: pytest.LogCaptureFixture
) -> None:
    episode = Episode(width, saved)
    timeline = ReplayTimeline(episode)
    if saved == slice(3):
        assert "Replay timing is ambiguous" in caplog.text
    else:
        assert not caplog.messages
    frames = list(timeline.steps("state"))
    assert [height_m(state) for state, _ in frames] == pytest.approx(
        [0.30, 0.27, 0.22]
    )
    assert height_m(timeline.after_action(0)) == pytest.approx(0.27)
    if saved == slice(3):
        assert timeline.after_action(2) is None
    else:
        assert height_m(timeline.after_action(2)) == pytest.approx(0.17)
    rollout = list(timeline.steps("action"))
    assert height_m(rollout[0][0]) == pytest.approx(0.30)
    assert [state for state, _ in rollout[1:]] == [None, None]
    for steps in (frames, rollout):
        assert torch.equal(
            torch.stack([action for _, action in steps]),
            episode.data["actions"],
        )


@pytest.mark.parametrize("saved", [slice(3), slice(1, 4)], ids=["pre", "post"])
@pytest.mark.parametrize("shape", [(3, 6), (3, 1, 6), (3, 2, 3)])
def test_right_arm_motion_resolves_timing(
    saved: slice, shape: tuple[int, ...], caplog: pytest.LogCaptureFixture
) -> None:
    episode = Episode(14, saved)
    positions = torch.zeros(4, 7)
    positions[:, 0] = torch.tensor([0.0, 0.0, 0.1, 0.2])
    right_arm = episode.states["articulation"]["right_arm"]
    right_arm["joint_position"] = positions[saved]
    episode.data["obs"]["right_arm_joint_pos"] = positions[:3, :6].reshape(
        shape
    )
    episode.states["rigid_object"]["pot"]["root_pose"][0, 2] = 0.30
    timeline = ReplayTimeline(episode)
    for index, (state, _) in enumerate(timeline.steps()):
        assert state is not None
        joints = state["articulation"]["right_arm"]["joint_position"]
        assert torch.equal(joints[0], positions[index])
    assert not caplog.messages


@pytest.mark.parametrize("width", [14, 16])
@pytest.mark.parametrize("shape", [(3,), (3, 1), (3, 1, 1)])
@pytest.mark.parametrize("missing_arm", [False, True])
def test_delayed_gripper_motion_identifies_post_step_states(
    width: int,
    shape: tuple[int, ...],
    missing_arm: bool,
    caplog: pytest.LogCaptureFixture,
) -> None:
    episode = Episode(width, slice(1, 4), fingers_m=(0.0, 0.0, -0.01, -0.02))
    obs = episode.data["obs"]
    obs["left_gripper_state"] = obs["left_gripper_state"].reshape(shape)
    if missing_arm:
        del obs["left_arm_joint_pos"]
    episode.states["rigid_object"]["pot"]["root_pose"][0, 2] = 0.30
    timeline = ReplayTimeline(episode)
    assert [height_m(state) for state, _ in timeline.steps()] == pytest.approx(
        [0.30, 0.30, 0.22]
    )
    assert height_m(timeline.after_action(2)) == pytest.approx(0.17)
    assert not caplog.messages


@pytest.mark.parametrize("gripper_only", [False, True])
def test_moving_gripper_identifies_pre_step_without_matching_reset(
    gripper_only: bool,
) -> None:
    episode = Episode(14, slice(3), fingers_m=(0.0, -0.01, -0.02, -0.03))
    if gripper_only:
        obs = episode.data["obs"]
        episode.data["obs"] = {"left_gripper_state": obs["left_gripper_state"]}
    episode.initial["rigid_object"]["pot"]["root_pose"] = torch.zeros(1, 7)
    timeline = ReplayTimeline(episode)
    assert [height_m(state) for state, _ in timeline.steps()] == pytest.approx(
        [0.30, 0.27, 0.22]
    )


@pytest.mark.parametrize("count", [1, 3])
@pytest.mark.parametrize("joint", [0, 6], ids=["arm", "gripper-only"])
def test_stationary_observations_rule_out_reset_pose(
    count: int, joint: int, caplog: pytest.LogCaptureFixture
) -> None:
    episode = Episode(14, slice(count))
    reset = torch.zeros(1, 7)
    reset[0, joint] = 0.37 if joint == 0 else -0.01
    episode.initial["articulation"]["left_arm"]["joint_position"] = reset
    episode.data["actions"] = episode.data["actions"][:count]
    key = "left_arm_joint_pos" if joint == 0 else "left_gripper_state"
    episode.data["obs"] = {key: episode.data["obs"][key][:count]}

    timeline = ReplayTimeline(episode)
    first = timeline.before_action(0)
    assert torch.equal(
        first["articulation"]["left_arm"]["joint_position"], torch.zeros(1, 7)
    )
    assert [height_m(state) for state, _ in timeline.steps()] == pytest.approx(
        [0.30, 0.27, 0.22][:count]
    )
    assert timeline.after_action(count - 1) is None
    assert not caplog.messages


@pytest.mark.parametrize("height_after_m", [0.27, 0.30])
def test_single_post_step_keeps_the_result_state(
    height_after_m: float, caplog: pytest.LogCaptureFixture
) -> None:
    episode = Episode(14, slice(1, 2))
    episode.states["rigid_object"]["pot"]["root_pose"][0, 2] = height_after_m
    episode.data["actions"] = episode.data["actions"][:1]
    episode.data["obs"] = {"left_arm_joint_pos": torch.zeros(1, 6)}
    timeline = ReplayTimeline(episode)
    assert height_m(timeline.before_action(0)) == pytest.approx(0.30)
    assert height_m(timeline.after_action(0)) == pytest.approx(height_after_m)
    assert not caplog.messages


def test_terminal_state_identifies_pre_step_without_observations(
    caplog: pytest.LogCaptureFixture,
) -> None:
    episode = Episode(14, slice(4))
    del episode.data["obs"]
    timeline = ReplayTimeline(episode)
    assert [height_m(state) for state, _ in timeline.steps()] == pytest.approx(
        [0.30, 0.27, 0.22]
    )
    assert height_m(timeline.after_action(2)) == pytest.approx(0.17)
    assert not caplog.messages


def test_no_observations_keep_post_step_timing(
    caplog: pytest.LogCaptureFixture,
) -> None:
    episode = Episode(14, slice(1, 4))
    del episode.data["obs"]
    episode.states["rigid_object"]["pot"]["root_pose"][0, 2] = 0.30
    timeline = ReplayTimeline(episode)
    assert height_m(timeline.before_action(1)) == pytest.approx(0.30)
    assert height_m(timeline.after_action(2)) == pytest.approx(0.17)
    assert not caplog.messages


def test_conflicting_gripper_samples_keep_post_step_timing() -> None:
    episode = Episode(14, slice(1, 4))
    episode.states["rigid_object"]["pot"]["root_pose"][0, 2] = 0.30
    episode.data["obs"]["left_gripper_state"] = torch.full((3, 1), -0.01)
    timeline = ReplayTimeline(episode)
    assert height_m(timeline.after_action(2)) == pytest.approx(0.17)


def test_matching_empty_groups_do_not_shift_the_first_frame() -> None:
    episode = Episode(14, slice(3))
    del episode.data["obs"]["left_gripper_state"]
    del episode.data["obs"]["right_gripper_state"]
    episode.initial["deformable_object"] = {}
    episode.states["deformable_object"] = {}
    timeline = ReplayTimeline(episode)
    assert height_m(timeline.before_action(1)) == pytest.approx(0.27)


def test_each_ambiguous_episode_has_a_named_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    for name in ("demo_3", "demo_7"):
        ReplayTimeline(Episode(14, slice(3)), episode_name=name)
    assert len(caplog.messages) == 2
    assert "demo_3" in caplog.messages[0]
    assert "demo_7" in caplog.messages[1]
