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


def test_delayed_gripper_motion_identifies_post_step_states() -> None:
    episode = Episode(14, slice(1, 4), fingers_m=(0.0, 0.0, -0.01, -0.02))
    episode.states["rigid_object"]["pot"]["root_pose"][0, 2] = 0.30
    timeline = ReplayTimeline(episode)
    assert [height_m(state) for state, _ in timeline.steps()] == pytest.approx(
        [0.30, 0.30, 0.22]
    )
    assert height_m(timeline.after_action(2)) == pytest.approx(0.17)


def test_moving_gripper_identifies_pre_step_without_matching_reset() -> None:
    episode = Episode(14, slice(3), fingers_m=(0.0, -0.01, -0.02, -0.03))
    episode.initial["rigid_object"]["pot"]["root_pose"] = torch.zeros(1, 7)
    timeline = ReplayTimeline(episode)
    assert [height_m(state) for state, _ in timeline.steps()] == pytest.approx(
        [0.30, 0.27, 0.22]
    )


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
