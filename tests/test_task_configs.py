import pytest

from simscale.configs import list_env_names, resolve_device

EVALUATION_DEVICES = {
    "HangMugOnTree-v0": "cuda",
    "HangMugOnTree-Mimic-v0": "cuda",
    "PutChargerInDrawer-v0": "cpu",
    "PutChargerInDrawer-Mimic-v0": "cpu",
    "PutPotOnCooktop-v0": "cuda",
    "PutPotOnCooktop-Mimic-v0": "cuda",
}


def test_device_expectations_cover_all_tasks() -> None:
    assert set(list_env_names()) == set(EVALUATION_DEVICES)


@pytest.mark.parametrize("task_id", EVALUATION_DEVICES)
@pytest.mark.parametrize("mode", ["teleoperation", "replay", "mimicgen"])
def test_data_collection_defaults_to_cpu(task_id: str, mode: str) -> None:
    assert resolve_device(task_id, mode) == "cpu"


@pytest.mark.parametrize(("task_id", "device"), EVALUATION_DEVICES.items())
def test_evaluation_uses_task_device(task_id: str, device: str) -> None:
    assert resolve_device(task_id, "evaluation") == device


def test_command_line_device_overrides_task() -> None:
    device = resolve_device("PutPotOnCooktop-v0", "evaluation", "cpu")
    assert device == "cpu"


def test_unknown_mode_is_rejected() -> None:
    with pytest.raises(ValueError, match="'training'"):
        resolve_device("PutPotOnCooktop-v0", "training")
