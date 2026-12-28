import json
import runpy
import sys
from argparse import ArgumentParser
from pathlib import Path
from unittest.mock import Mock, patch

import pytest


def _simulation_args(parser: ArgumentParser) -> None:
    parser.add_argument("--device")
    parser.add_argument("--enable_cameras", action="store_true")


@pytest.mark.parametrize("count", [0, True, 1.0, 2])
def test_invalid_count_stops_before_rollout(
    tmp_path: Path, count: object, monkeypatch: pytest.MonkeyPatch
) -> None:
    launcher = Mock(add_simulation_args=_simulation_args)
    environment = Mock()
    environment.reset.side_effect = AssertionError("Rollout started")
    tasks = Mock()
    tasks.create_task_environment.return_value = environment
    policy = Mock(n_action_steps=count)
    factory = Mock(return_value=policy)
    config = tmp_path / "policy.json"
    config.write_text(json.dumps({"n_action_steps": 1}))
    output = tmp_path / "result.json"
    modules = {
        "simscale.envs.launcher": launcher,
        "torch": Mock(),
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
    environment.reset.assert_not_called()
    environment.close.assert_called_once()
    assert not output.exists()
