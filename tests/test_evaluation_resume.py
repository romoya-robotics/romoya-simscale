import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

from scripts.eval import evaluate
from simscale.evaluation.assets import AssetSelection
from simscale.evaluation.protocol import Episode, Evaluation


@pytest.mark.parametrize("completed", [False, True])
@pytest.mark.parametrize(
    ("initial", "compatible", "incompatible"),
    [(" cpu ", "cpu", "0"), ("0", "1,2", "cpu")],
)
def test_resume_requires_same_physics_mode(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    completed: bool,
    initial: str,
    compatible: str,
    incompatible: str,
) -> None:
    pair = AssetSelection("pair", {"pot": str(tmp_path / "pot")})
    discover = Mock(return_value=[pair])
    monkeypatch.setattr(evaluate, "discover_asset_selections", discover)
    worker = Mock(side_effect=InterruptedError)
    monkeypatch.setattr(evaluate.subprocess, "run", worker)

    def run(devices: str, *flags: str) -> int:
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "evaluate.py",
                "--task=PutPotOnCooktop-v0",
                "--policy=test_policy:create_policy",
                f"--output-root={tmp_path}",
                "--episodes=1",
                "--num-envs=1",
                "--timeout-steps=540",
                "--seed=17",
                f"--devices={devices}",
                *flags,
            ],
        )
        return evaluate.main()

    with pytest.raises(InterruptedError):
        run(initial)
    if completed:
        episode = Episode(0, 1, success=True, q_score=1.0, action_calls=1)
        Evaluation(17, 1, 1, (episode,)).save(
            tmp_path / pair.name / "eval_metadata.json",
            assets_instance_paths=pair.assets,
            model_path=None,
            timeout_steps=540,
            n_action_steps=1,
        )

    worker.reset_mock()
    with pytest.raises(ValueError, match=r"saved physics mode is (cpu|gpu)"):
        run(incompatible, "--resume")
    worker.assert_not_called()

    if completed:
        assert run(compatible, "--resume") == 0
        worker.assert_not_called()
    else:
        with pytest.raises(InterruptedError):
            run(compatible, "--resume")
        worker.assert_called_once()

    signature = tmp_path / pair.name / ".eval_run_signature"
    legacy_digest = signature.read_text().rpartition(":")[2]
    signature.write_text(legacy_digest)
    worker.reset_mock()
    with pytest.raises(ValueError, match="saved physics mode is unknown"):
        run(compatible, "--resume")
    worker.assert_not_called()
    assert signature.read_text() == legacy_digest
