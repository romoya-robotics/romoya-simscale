from types import SimpleNamespace as Subtask

from simscale.utils.replay import manual_signal_names


def test_manual_marks_cover_generation_signals_once_in_order() -> None:
    carry = Subtask(
        dynamic_forward_start_search_start_signal="lifted",
        dynamic_forward_start_search_end_signal="above",
        subtask_term_signal="released",
    )
    approach = Subtask(
        source_start_signal="moving",
        nearest_higher_start_search_end_signal="aligned",
        subtask_term_signal="grasped",
    )
    rest = Subtask(source_target_signal="closed", subtask_term_signal=None)
    arms = {"left": [carry, rest], "right": [approach, carry]}
    assert manual_signal_names(arms) == {
        "left": ["lifted", "above", "released", "closed"],
        "right": ["moving", "aligned", "grasped"],
    }
