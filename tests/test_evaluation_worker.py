import json
import runpy
import sys
from argparse import ArgumentParser
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import Mock, patch

import pytest


def _simulation_args(parser: ArgumentParser) -> None:
    parser.add_argument("--device")
    parser.add_argument("--enable_cameras", action="store_true")


@pytest.mark.parametrize(
    ("initial", "after_act", "after_reset"),
    [(0, 1, 1), (True, 1, 1), (1.0, 1, 1), (2, 1, 1), (1, 2, 1), (1, 1, 2)],
)
def test_invalid_count_stops_rollout(
    tmp_path: Path,
    initial: object,
    after_act: int,
    after_reset: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    launcher = Mock(add_simulation_args=_simulation_args)
    environment = Mock()
    environment.reset.return_value = ({}, {})
    environment.step.return_value = ({}, 0, [True], [False], {})
    environment.cfg._image_downsample_factor = 1
    tasks = Mock()
    tasks.create_task_environment.return_value = environment
    policy = Mock(n_action_steps=initial)

    def act(_observations: object) -> None:
        policy.n_action_steps = after_act

    def reset(_slot: int) -> None:
        policy.n_action_steps = after_reset

    policy.act.side_effect = act
    policy.on_episode_end.side_effect = reset
    factory = Mock(return_value=policy)
    config = tmp_path / "policy.json"
    config.write_text(json.dumps({"n_action_steps": 1}))
    output = tmp_path / "result.json"
    modules = {
        "simscale.envs.launcher": launcher,
        "torch": Mock(no_grad=nullcontext),
        "simscale.evaluation.observations": Mock(),
        "simscale.utils.task_creation": tasks,
        "example_policy": Mock(create=factory),
    }
    argv = [
        "worker",
        "--task=PutPotOnCooktop-v0",
        "--policy=example_policy:create",
        f"--policy-config={config}",
        f"--asset=pot={tmp_path}",
        f"--output={output}",
        "--seed=17",
        "--num-envs=1",
        "--episodes=2",
        "--device=cpu",
    ]
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    with (
        patch("random.seed"),
        patch("numpy.random.seed"),
        patch.object(sys, "argv", argv),
        patch.object(sys, "path", sys.path.copy()),
        pytest.raises(ValueError, match="n_action_steps"),
    ):
        runpy.run_module("simscale.evaluation.worker", run_name="__main__")
    policy.close.assert_called_once()
    if after_act == after_reset == 1:
        environment.reset.assert_not_called()
    if after_reset == 2:
        environment.step.assert_called_once()
    else:
        environment.step.assert_not_called()
    environment.close.assert_called_once()
    assert not output.exists()
