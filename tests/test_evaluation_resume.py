import json
import sys
from contextlib import nullcontext
from functools import partial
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
    worker = Mock(side_effect=_finish)
    monkeypatch.setattr(evaluate.subprocess, "run", worker)
    return worker


def _run(root: Path, pairs: list[Pair], *args: str) -> int:
    argv = ["evaluate", "--task=PutPotOnCooktop-v0", "--policy=test_policy:p"]
    argv += ["--episodes=1", "--num-envs=1", "--seed=17", "--devices=cpu"]
    argv += [f"--output-root={root}", *args]
    discover = patch.object(
        evaluate, "discover_asset_selections", return_value=pairs
    )
    with patch.object(sys, "argv", argv), discover:
        return evaluate.main()


def _finish(
    command: list[str], *, steps: int = 1, **_kwargs: object
) -> CompletedProcess[str]:
    output = Path(command[command.index("--output") + 1])
    asset = command[command.index("--asset") + 1].split("=", 1)[1]
    episode = Episode(0, 1, True, None, 1)
    Evaluation(17, 1, 1, (episode,)).save(
        output,
        assets_instance_paths={"pot": asset},
        model_path=None,
        timeout_steps=540,
        n_action_steps=steps,
    )
    return CompletedProcess(command, 0)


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


@pytest.mark.parametrize("devices", ["0", "0,1", "cpu"])
@pytest.mark.parametrize("first", [True, False])
@pytest.mark.parametrize("prior", [True, False])
@pytest.mark.parametrize("completed", [True, False])
def test_resume_mode(
    tmp_path: Path,
    worker: Mock,
    devices: str,
    first: bool,
    prior: bool,
    completed: bool,
) -> None:
    mode = f"--devices={devices}"
    initial = "--devices=0" if devices == "cpu" else "--devices= cpu "
    retry = "--devices=1,2" if devices == "cpu" else "--devices=cpu"
    if prior:
        worker.side_effect = InterruptedError
        with pytest.raises(InterruptedError):
            _run(tmp_path, [OTHER], mode)
        videos = tmp_path / OTHER.name / "videos"
        videos.mkdir()
        (videos / "prior.mp4").write_bytes(b"earlier video")
    worker.side_effect = _finish if completed else InterruptedError
    outcome = nullcontext() if completed else pytest.raises(InterruptedError)
    with outcome:
        assert _run(tmp_path, [PAIR], initial) == 0
    pairs = [PAIR, OTHER] if first else [OTHER, PAIR]
    previous = "gpu" if devices == "cpu" else "cpu"
    _reject(tmp_path, worker, pairs, f"saved physics mode is {previous}", mode)
    with outcome:
        assert _run(tmp_path, [PAIR], retry, "--resume") == 0
    assert worker.call_count == (0 if completed else 1)
    signature = tmp_path / PAIR.name / ".eval_run_signature"
    signature.write_text(signature.read_text().rpartition(":")[2])
    _reject(tmp_path, worker, [PAIR], "saved physics mode is unknown", retry)


@pytest.mark.parametrize("artifact", ["worker.log", "videos/episode.mp4"])
def test_unsigned_output(tmp_path: Path, worker: Mock, artifact: str) -> None:
    previous = tmp_path / PAIR.name / artifact
    previous.parent.mkdir(parents=True)
    previous.write_bytes(b"prior evaluation")
    _reject(tmp_path, worker, [PAIR], "saved physics mode is unknown")


@pytest.mark.parametrize(
    ("field", "invalid", "error"),
    [
        ("success_rate", None, "success_rate"),
        ("q_score", None, "q_score"),
        ("model_path", None, "model_path"),
        ("success_rate", 2, "success_rate"),
        ("q_score", "bad", "q_score"),
        ("n_episodes", True, "n_episodes"),
        ("n_episodes", 1.0, "n_episodes"),
        ("n_action_steps", True, "n_action_steps"),
        ("n_action_steps", 3, "checksum"),
        ("timeout_steps", 540.0, "timeout_steps"),
    ],
)
def test_invalid_result_blocks_other_workers(
    tmp_path: Path, worker: Mock, field: str, invalid: object, error: str
) -> None:
    assert _run(tmp_path, [PAIR]) == 0
    output = tmp_path / PAIR.name / "eval_metadata.json"
    metadata = json.loads(output.read_text())
    if invalid is None:
        del metadata[field]
    else:
        metadata[field] = invalid
    output.write_text(json.dumps(metadata))
    _reject(tmp_path, worker, [OTHER, PAIR], error)


@pytest.mark.parametrize("steps", [1, 2])
def test_device_and_steps(tmp_path: Path, worker: Mock, steps: int) -> None:
    worker.side_effect = partial(_finish, steps=steps)
    assert _run(tmp_path, [PAIR], "--devices=0") == 0
    (tmp_path / OTHER.name).mkdir()
    worker.reset_mock()
    pairs = [PAIR, OTHER]
    assert _run(tmp_path, pairs, "--devices=4,7", "--resume") == 0
    worker.assert_called_once()
    assert worker.call_args.kwargs["env"]["CUDA_VISIBLE_DEVICES"] == "7"
    summary = json.loads((tmp_path / "evaluation_summary.json").read_text())
    assert summary["n_action_steps"] == steps
    assert summary["n_total_episodes"] == len(summary["results"]) == 2


def test_mixed_action_counts(tmp_path: Path, worker: Mock) -> None:
    for steps, pair in enumerate([PAIR, OTHER], start=1):
        worker.side_effect = partial(_finish, steps=steps)
        assert _run(tmp_path, [pair]) == 0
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
    worker.side_effect = InterruptedError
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
def test_recordings(tmp_path: Path, worker: Mock, damage: str) -> None:
    assert _run(tmp_path, [PAIR], "--record-video") == 0
    videos = tmp_path / PAIR.name / "videos"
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


def test_swapped_result(tmp_path: Path, worker: Mock) -> None:
    other = tmp_path / "other-run"
    assert _run(tmp_path, [PAIR]) == 0
    worker.side_effect = partial(_finish, steps=2)
    assert _run(other, [PAIR], "--devices=0") == 0
    result = Path(PAIR.name, "eval_metadata.json")
    (tmp_path / result).write_bytes((other / result).read_bytes())
    _reject(tmp_path, worker, [OTHER, PAIR], "result")


def test_policy_edit_during_rollout(
    tmp_path: Path, worker: Mock, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sys, "path", [str(tmp_path), *sys.path])
    source = tmp_path / "test_policy.py"
    source.write_text("gain = 1")

    def change(command: list[str], **_kwargs: object) -> CompletedProcess[str]:
        source.write_text("gain = 2")
        return _finish(command)

    worker.side_effect = change
    with pytest.raises(ValueError, match="changed"):
        _run(tmp_path, [PAIR, OTHER])
    worker.assert_called_once()
    assert not list(tmp_path.rglob("eval_metadata.json"))
