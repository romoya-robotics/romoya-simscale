from pathlib import Path

import numpy as np
import pytest

from simscale.evaluation.protocol import (
    Episode,
    Evaluation,
    episode_targets,
    evaluate,
)


class TwoSlotEnvironment:
    """Slot 0 succeeds every second step. Slot 1 fails on every step."""

    def __init__(self) -> None:
        self.steps = 0

    def reset(self, seed: int | None) -> tuple[None, dict[str, object]]:
        self.steps = 0
        return None, {"seed": seed}

    def step(
        self, _actions: object
    ) -> tuple[None, None, list[bool], list[bool], dict[str, list[bool]]]:
        self.steps += 1
        slot_0_done = self.steps % 2 == 0
        info = {"success": [slot_0_done, False]}
        return None, None, [slot_0_done, False], [False, True], info


def no_action(observations: object) -> None:
    assert observations is None


def test_fast_slot_cannot_exceed_its_share_of_episodes() -> None:
    result = evaluate(
        TwoSlotEnvironment(),
        no_action,
        episodes=3,
        parallel_environments=2,
    )
    assert result.episodes == (
        Episode(1, 1, success=False, q_score=None, action_calls=1),
        Episode(0, 1, success=True, q_score=None, action_calls=2),
        Episode(0, 2, success=True, q_score=None, action_calls=2),
    )
    assert np.isclose(result.success_rate, 2 / 3)


def test_remainder_episodes_go_to_the_first_slots() -> None:
    assert episode_targets(7, 3) == (3, 2, 2)


@pytest.mark.parametrize(("episodes", "slots"), [(0, 1), (1, 0)])
def test_episode_targets_rejects_empty_runs(episodes: int, slots: int) -> None:
    with pytest.raises(ValueError, match="must be positive"):
        episode_targets(episodes, slots)


def test_save_keeps_an_existing_result(tmp_path: Path) -> None:
    path = tmp_path / "result.json"
    path.write_text("earlier result")
    episode = Episode(0, 1, success=True, q_score=None, action_calls=1)
    with pytest.raises(FileExistsError):
        Evaluation(0, 1, 1, (episode,)).save(
            path,
            assets_instance_paths={},
            model_path=None,
            timeout_steps=1,
            n_action_steps=1,
        )
    assert path.read_text() == "earlier result"
