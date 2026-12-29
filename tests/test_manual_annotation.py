from types import SimpleNamespace as Task

import pytest
import torch

from simscale.utils.replay import manual_signal_names, manual_signals


def test_manual_marks_cover_generation_signals_once_in_order() -> None:
    carry = Task(
        dynamic_forward_start_search_start_signal="lifted",
        dynamic_forward_start_search_end_signal="above",
        subtask_term_signal="released",
    )
    approach = Task(
        source_start_signal="moving",
        nearest_higher_start_search_end_signal="aligned",
        subtask_term_signal="grasped",
    )
    rest = Task(source_target_signal="closed", subtask_term_signal=None)
    arms = {"left": [carry, rest], "right": [approach, carry]}
    assert manual_signal_names(arms) == {
        "left": ["lifted", "above", "released", "closed"],
        "right": ["moving", "aligned", "grasped"],
    }


@pytest.mark.parametrize(
    "grasp, count", [(0, 261), (210, 261), (254, 261), (255, 261), (210, 260)]
)
def test_shared_boundary_order(grasp: int, count: int) -> None:
    ready = Task(subtask_term_signal="ready", subtask_term_offset_range=(0, 5))
    both = Task(subtask_term_signal="both", subtask_term_offset_range=(-5, -1))
    arms = {"left": [ready, ready], "right": [both, ready, ready]}
    marks = {"both": grasp, "ready": 254, "source": 0}
    if (grasp, count) == (210, 261):
        signals = manual_signals(arms, marks, torch.arange(count))
        assert signals["both"].nonzero()[0].item() == grasp
        assert signals["source"].all()
    else:
        arm = "left" if count == 260 else "right"
        with pytest.raises(ValueError, match=arm):
            manual_signals(arms, marks, torch.arange(count))


@pytest.mark.parametrize("arm, index", [("right", 2), ("left", 7)])
@pytest.mark.parametrize("frame", [418, 419, 421, 422])
def test_source_start_leaves_room(arm: str, index: int, frame: int) -> None:
    frames = [*range(100, 100 + index), 423, 425, 427, 429]
    marks = {str(i): value for i, value in enumerate(frames)}
    tasks = [
        Task(subtask_term_signal=name, subtask_term_offset_range=(0, 0))
        for name in marks
    ]
    tasks[index].source_start_signal = "motion"
    tasks[index].source_start_signal_offset_steps = 15
    marks["motion"] = frame
    steps = torch.arange(437)
    if frame == 418:
        assert manual_signals({arm: tasks}, marks, steps)["motion"][frame]
    else:
        with pytest.raises(ValueError, match="motion"):
            manual_signals({arm: tasks}, marks, steps)
