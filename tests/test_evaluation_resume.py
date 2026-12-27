import json
import sys
from pathlib import Path
from subprocess import CompletedProcess, check_call
from unittest.mock import Mock, patch

import numpy as np
import pytest

from scripts.eval import evaluate
from simscale.evaluation.assets import AssetSelection as Pair
from simscale.evaluation.protocol import Episode, Evaluation
from simscale.evaluation.video import EpisodeVideoRecorder

PAIR = Pair("pair", {"pot": str(Path("pot").resolve())})
OTHER = Pair("other", {"pot": str(Path("other").resolve())})


@pytest.fixture
def worker(monkeypatch: pytest.MonkeyPatch) -> Mock:
    worker = Mock(side_effect=InterruptedError)
    monkeypatch.setattr(evaluate.subprocess, "run", worker)
    return worker


def _run(root: Path, pairs: list[Pair], *args: str) -> int:
    argv = [
        "evaluate.py",
        "--task=PutPotOnCooktop-v0",
        "--policy=test_policy:create_policy",
        f"--output-root={root}",
        "--episodes=1",
        "--num-envs=1",
        "--seed=17",
        "--devices=cpu",
        *args,
    ]
    with (
        patch.object(sys, "argv", argv),
        patch.object(
            evaluate, "discover_asset_selections", return_value=pairs
        ),
    ):
        return evaluate.main()


def _save(root: Path, pair: Pair, steps: int = 1) -> Path:
    output = root / pair.name / "eval_metadata.json"
    episode = Episode(0, 1, success=True, q_score=None, action_calls=1)
    Evaluation(17, 1, 1, (episode,)).save(
        output,
        assets_instance_paths=pair.assets,
        model_path=None,
        timeout_steps=540,
        n_action_steps=steps,
    )
    return output


def _snapshot(root: Path) -> dict[Path, bytes | None]:
    return {
        path: path.read_bytes() if path.is_file() else None
        for path in root.rglob("*")
    }


def _reject(
    root: Path, worker: Mock, pairs: list[Pair], error: str, *args: str
) -> None:
    worker.reset_mock()
    before = _snapshot(root)
    with pytest.raises(ValueError, match=error):
        _run(root, pairs, "--resume", *args)
    worker.assert_not_called()
    assert _snapshot(root) == before


@pytest.mark.parametrize("completed", [False, True])
@pytest.mark.parametrize(
    ("initial", "compatible", "incompatible"),
    [(" cpu ", "cpu", "0"), ("0", "1,2", "cpu")],
)
def test_resume_requires_same_physics_mode(
    tmp_path: Path,
    worker: Mock,
    completed: bool,
    initial: str,
    compatible: str,
    incompatible: str,
) -> None:
    with pytest.raises(InterruptedError):
        _run(tmp_path, [PAIR], f"--devices={initial}")
    if completed:
        _save(tmp_path, PAIR)
    error = "saved physics mode is (cpu|gpu)"
    _reject(tmp_path, worker, [PAIR], error, f"--devices={incompatible}")
    mode = f"--devices={compatible}"
    if completed:
        assert _run(tmp_path, [PAIR], mode, "--resume") == 0
        worker.assert_not_called()
    else:
        with pytest.raises(InterruptedError):
            _run(tmp_path, [PAIR], mode, "--resume")
        worker.assert_called_once()
    signature = tmp_path / PAIR.name / ".eval_run_signature"
    signature.write_text(signature.read_text().rpartition(":")[2])
    _reject(tmp_path, worker, [PAIR], "saved physics mode is unknown", mode)


@pytest.mark.parametrize("devices", ["0", "0,1", "cpu"])
@pytest.mark.parametrize("saved_first", [True, False])
@pytest.mark.parametrize("interrupted", [True, False])
def test_mixed_modes(
    tmp_path: Path,
    worker: Mock,
    devices: str,
    saved_first: bool,
    interrupted: bool,
) -> None:
    saved = "0" if devices == "cpu" else "cpu"
    mode = f"--devices={devices}"
    with pytest.raises(InterruptedError):
        _run(tmp_path, [PAIR], f"--devices={saved}")
    if interrupted:
        with pytest.raises(InterruptedError):
            _run(tmp_path, [OTHER], mode)
        videos = tmp_path / OTHER.name / "videos"
        videos.mkdir()
        (videos / "prior.mp4").write_bytes(b"earlier video")
    pairs = [PAIR, OTHER] if saved_first else [OTHER, PAIR]
    previous = "gpu" if devices == "cpu" else "cpu"
    error = f"saved physics mode is {previous}"
    _reject(tmp_path, worker, pairs, error, mode)


@pytest.mark.parametrize("artifact", ["worker.log", "videos/episode.mp4"])
def test_unsigned_output(tmp_path: Path, worker: Mock, artifact: str) -> None:
    previous = tmp_path / PAIR.name / artifact
    previous.parent.mkdir(parents=True)
    previous.write_bytes(b"prior evaluation")
    _reject(tmp_path, worker, [PAIR], "saved physics mode is unknown")


@pytest.mark.parametrize(
    ("field", "invalid"),
    [
        ("success_rate", None),
        ("q_score", None),
        ("model_path", None),
        ("success_rate", 2),
        ("q_score", "bad"),
        ("n_episodes", True),
        ("n_episodes", 1.0),
        ("n_action_steps", True),
        ("timeout_steps", 540.0),
    ],
)
def test_invalid_result_blocks_other_workers(
    tmp_path: Path, worker: Mock, field: str, invalid: float | str | None
) -> None:
    with pytest.raises(InterruptedError):
        _run(tmp_path, [PAIR])
    output = _save(tmp_path, PAIR)
    metadata = json.loads(output.read_text())
    if invalid is None:
        del metadata[field]
    else:
        metadata[field] = invalid
    output.write_text(json.dumps(metadata))
    _reject(tmp_path, worker, [OTHER, PAIR], field)


@pytest.mark.parametrize("steps", [1, 2])
def test_resume_keeps_device_and_policy_steps(
    tmp_path: Path, worker: Mock, steps: int
) -> None:
    with pytest.raises(InterruptedError):
        _run(tmp_path, [PAIR], "--devices=0")
    output = _save(tmp_path, PAIR, steps)
    (tmp_path / OTHER.name).mkdir()

    def finish(command: list[str], **_kwargs: object) -> CompletedProcess[str]:
        _save(tmp_path, OTHER, steps)
        return CompletedProcess(command, 0)

    worker.reset_mock()
    worker.side_effect = finish
    pairs = [PAIR, OTHER]
    assert _run(tmp_path, pairs, "--devices=4,7", "--resume") == 0
    worker.assert_called_once()
    assert worker.call_args.kwargs["env"]["CUDA_VISIBLE_DEVICES"] == "7"
    summary = json.loads((tmp_path / "evaluation_summary.json").read_text())
    assert summary["n_action_steps"] == steps
    assert summary["n_total_episodes"] == len(summary["results"]) == 2
    metadata = json.loads(output.read_text())
    metadata["n_action_steps"] = 3
    output.write_text(json.dumps(metadata))
    _reject(tmp_path, worker, [PAIR], "result", "--devices=0")


def test_mixed_action_counts(tmp_path: Path, worker: Mock) -> None:
    for steps, pair in enumerate([PAIR, OTHER], start=1):
        with pytest.raises(InterruptedError):
            _run(tmp_path, [pair])
        _save(tmp_path, pair, steps)
    fresh = Pair("fresh", {"pot": "pot3"})
    _reject(tmp_path, worker, [fresh, PAIR, OTHER], "does not match")


def test_duplicate_output(tmp_path: Path, worker: Mock) -> None:
    pairs = [Pair("same", {"pot": name}) for name in ("a", "b")]
    with pytest.raises(ValueError, match="Duplicate evaluation output"):
        _run(tmp_path, pairs, "--devices=0,1")
    worker.assert_not_called()
    assert not any(tmp_path.iterdir())


@pytest.mark.parametrize("key", ["checkpoint", "model_path", "directory"])
def test_resume_checks_weights(
    tmp_path: Path, worker: Mock, key: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("PYTHONDONTWRITEBYTECODE", raising=False)
    monkeypatch.delenv("PYTHONPYCACHEPREFIX", raising=False)
    folder = tmp_path / "model"
    folder.mkdir()
    weights = folder / "latest"
    weights.write_bytes(b"old")
    config = tmp_path / "policy.json"
    settings = {key: str(weights)}
    if key == "directory":
        settings = {"checkpoint": str(folder), "model_path": "model-id"}
        (folder / "model.py").write_text("offset = 0")
    config.write_text(json.dumps(settings))
    flag = f"--policy-config={config}"
    with pytest.raises(InterruptedError):
        _run(tmp_path, [PAIR], flag)
    if key == "directory":
        env = worker.call_args.kwargs["env"]
        check_call([sys.executable, "-c", "import model"], cwd=folder, env=env)
    weights.write_bytes(b"new")
    _reject(tmp_path, worker, [PAIR], "settings", flag)
    weights.write_bytes(b"old")
    with pytest.raises(InterruptedError):
        _run(tmp_path, [PAIR], flag, "--resume")


@pytest.mark.parametrize("damage", ["partial", "slot", "empty", "corrupt"])
def test_resume_checks_recordings(
    tmp_path: Path, worker: Mock, damage: str
) -> None:
    with pytest.raises(InterruptedError):
        _run(tmp_path, [PAIR], "--record-video")
    videos = _save(tmp_path, PAIR).parent / "videos"
    recorder = EpisodeVideoRecorder(
        videos, environments=1, fps=30, camera="rgb"
    )
    recorder.record({"policy": {"rgb": np.zeros((1, 16, 16, 3), np.uint8)}})
    clip = recorder.finish(0, 1, success=True, q_score=None)
    worker.reset_mock()
    assert _run(tmp_path, [PAIR], "--record-video", "--resume") == 0
    worker.assert_not_called()
    if damage == "partial":
        clip.rename(videos / ".env_00000_episode_00001.partial.mp4")
    elif damage == "slot":
        clip.rename(videos / clip.name.replace("env_00000", "env_00001"))
    else:
        clip.write_bytes(b"" if damage == "empty" else b"invalid")
    _reject(tmp_path, worker, [PAIR], "video", "--record-video")
