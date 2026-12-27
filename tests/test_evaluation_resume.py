import json
import sys
from pathlib import Path
from subprocess import CompletedProcess
from unittest.mock import Mock, patch

import numpy as np
import pytest

from scripts.eval import evaluate
from simscale.evaluation.assets import AssetSelection
from simscale.evaluation.protocol import Episode, Evaluation
from simscale.evaluation.video import EpisodeVideoRecorder


@pytest.fixture
def worker(monkeypatch: pytest.MonkeyPatch) -> Mock:
    worker = Mock(side_effect=InterruptedError)
    monkeypatch.setattr(evaluate.subprocess, "run", worker)
    return worker


def _run(
    tmp_path: Path, pairs: list[AssetSelection], devices: str, *flags: str
) -> int:
    argv = [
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
    ]
    with (
        patch.object(sys, "argv", argv),
        patch.object(
            evaluate, "discover_asset_selections", return_value=pairs
        ),
    ):
        return evaluate.main()


def _save_result(tmp_path: Path, pair: AssetSelection) -> Path:
    output = tmp_path / pair.name / "eval_metadata.json"
    episode = Episode(0, 1, success=True, q_score=None, action_calls=1)
    Evaluation(17, 1, 1, (episode,)).save(
        output,
        assets_instance_paths=pair.assets,
        model_path=None,
        timeout_steps=540,
        n_action_steps=1,
    )
    return output


def _snapshot(root: Path) -> dict[Path, bytes | None]:
    return {
        path: path.read_bytes() if path.is_file() else None
        for path in root.rglob("*")
    }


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
    pair = AssetSelection("pair", {"pot": str(tmp_path / "pot")})
    with pytest.raises(InterruptedError):
        _run(tmp_path, [pair], initial)
    if completed:
        _save_result(tmp_path, pair)

    worker.reset_mock()
    with pytest.raises(ValueError, match=r"saved physics mode is (cpu|gpu)"):
        _run(tmp_path, [pair], incompatible, "--resume")
    assert worker.call_count == 0

    if completed:
        assert _run(tmp_path, [pair], compatible, "--resume") == 0
        assert worker.call_count == 0
    else:
        with pytest.raises(InterruptedError):
            _run(tmp_path, [pair], compatible, "--resume")
        worker.assert_called_once()

    signature = tmp_path / pair.name / ".eval_run_signature"
    legacy_digest = signature.read_text().rpartition(":")[2]
    signature.write_text(legacy_digest)
    worker.reset_mock()
    with pytest.raises(ValueError, match="saved physics mode is unknown"):
        _run(tmp_path, [pair], compatible, "--resume")
    assert worker.call_count == 0
    assert signature.read_text() == legacy_digest


@pytest.mark.parametrize("devices", ["0", "0,1"])
@pytest.mark.parametrize("saved_first", [True, False])
def test_rejects_mixed_modes_before_any_worker_starts(
    tmp_path: Path, worker: Mock, devices: str, saved_first: bool
) -> None:
    saved = AssetSelection("saved", {"pot": str(tmp_path / "pot1")})
    fresh = AssetSelection("fresh", {"pot": str(tmp_path / "pot2")})
    with pytest.raises(InterruptedError):
        _run(tmp_path, [saved], "cpu")
    worker.reset_mock()
    before = _snapshot(tmp_path)
    pairs = [saved, fresh] if saved_first else [fresh, saved]
    with pytest.raises(ValueError, match="saved physics mode is cpu"):
        _run(tmp_path, pairs, devices, "--resume")
    assert worker.call_count == 0
    assert _snapshot(tmp_path) == before


@pytest.mark.parametrize("artifact", ["worker.log", "videos/episode.mp4"])
def test_resume_rejects_partial_output_without_signature(
    tmp_path: Path, worker: Mock, artifact: str
) -> None:
    pair = AssetSelection("pair", {"pot": str(tmp_path / "pot")})
    previous = tmp_path / pair.name / artifact
    previous.parent.mkdir(parents=True)
    previous.write_bytes(b"prior evaluation")
    before = _snapshot(tmp_path)
    with pytest.raises(ValueError, match="saved physics mode is unknown"):
        _run(tmp_path, [pair], "cpu", "--resume")
    assert worker.call_count == 0
    assert _snapshot(tmp_path) == before


def test_late_mismatch_preserves_earlier_interrupted_pair(
    tmp_path: Path, worker: Mock
) -> None:
    first = AssetSelection("first", {"pot": str(tmp_path / "pot1")})
    last = AssetSelection("last", {"pot": str(tmp_path / "pot2")})
    for pair, mode in [(first, "cpu"), (last, "0")]:
        with pytest.raises(InterruptedError):
            _run(tmp_path, [pair], mode)
    videos = tmp_path / first.name / "videos"
    videos.mkdir()
    (videos / "prior.mp4").write_bytes(b"earlier video")
    worker.reset_mock()
    before = _snapshot(tmp_path)
    with pytest.raises(ValueError, match="saved physics mode is gpu"):
        _run(tmp_path, [first, last], "cpu", "--resume")
    assert worker.call_count == 0
    assert _snapshot(tmp_path) == before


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
    saved = AssetSelection("saved", {"pot": str(tmp_path / "pot1")})
    fresh = AssetSelection("fresh", {"pot": str(tmp_path / "pot2")})
    with pytest.raises(InterruptedError):
        _run(tmp_path, [saved], "cpu")
    output = _save_result(tmp_path, saved)
    metadata = json.loads(output.read_text())
    if invalid is None:
        del metadata[field]
    else:
        metadata[field] = invalid
    output.write_text(json.dumps(metadata))
    worker.reset_mock()
    before = _snapshot(tmp_path)
    with pytest.raises(ValueError, match=field):
        _run(tmp_path, [fresh, saved], "cpu", "--resume")
    assert worker.call_count == 0
    assert _snapshot(tmp_path) == before


def test_resume_keeps_device_assignment_and_counts_all_pairs(
    tmp_path: Path, worker: Mock
) -> None:
    saved = AssetSelection("saved", {"pot": str(tmp_path / "pot1")})
    fresh = AssetSelection("fresh", {"pot": str(tmp_path / "pot2")})
    with pytest.raises(InterruptedError):
        _run(tmp_path, [saved], "0")
    _save_result(tmp_path, saved)
    (tmp_path / fresh.name).mkdir()

    def finish(command: list[str], **_kwargs: object) -> CompletedProcess[str]:
        _save_result(tmp_path, fresh)
        return CompletedProcess(command, 0)

    worker.reset_mock()
    worker.side_effect = finish
    assert _run(tmp_path, [saved, fresh], "4,7", "--resume") == 0
    worker.assert_called_once()
    assert worker.call_args.kwargs["env"]["CUDA_VISIBLE_DEVICES"] == "7"
    summary = json.loads((tmp_path / "evaluation_summary.json").read_text())
    assert summary["n_total_episodes"] == 2
    assert len(summary["results"]) == 2


def test_duplicate_output_is_rejected_before_launch(
    tmp_path: Path, worker: Mock
) -> None:
    pairs = [AssetSelection("same", {"pot": name}) for name in ("a", "b")]
    with pytest.raises(ValueError, match="Duplicate evaluation output"):
        _run(tmp_path, pairs, "0,1")
    assert worker.call_count == 0
    assert not any(tmp_path.iterdir())


@pytest.mark.parametrize("key", ["checkpoint", "model_path", "directory"])
def test_resume_checks_weights(tmp_path: Path, worker: Mock, key: str) -> None:
    pair = AssetSelection("pair", {"pot": str(tmp_path / "pot")})
    folder = tmp_path / "model"
    folder.mkdir()
    weights = folder / "latest"
    weights.write_bytes(b"old")
    config = tmp_path / "policy.json"
    settings = {key: str(weights)}
    if key == "directory":
        settings = {"checkpoint": str(folder), "model_path": "model-id"}
    config.write_text(json.dumps(settings))
    flag = f"--policy-config={config}"
    with pytest.raises(InterruptedError):
        _run(tmp_path, [pair], "cpu", flag)
    worker.reset_mock()
    weights.write_bytes(b"new")
    before = _snapshot(tmp_path)
    with pytest.raises(ValueError, match="settings"):
        _run(tmp_path, [pair], "cpu", flag, "--resume")
    assert _snapshot(tmp_path) == before
    worker.assert_not_called()
    weights.write_bytes(b"old")
    with pytest.raises(InterruptedError):
        _run(tmp_path, [pair], "cpu", flag, "--resume")


@pytest.mark.parametrize("damage", ["partial", "slot", "empty", "corrupt"])
def test_resume_checks_recordings(
    tmp_path: Path, worker: Mock, damage: str
) -> None:
    pair = AssetSelection("pair", {"pot": str(tmp_path / "pot")})
    flags = ("cpu", "--record-video")
    with pytest.raises(InterruptedError):
        _run(tmp_path, [pair], *flags)
    videos = _save_result(tmp_path, pair).parent / "videos"
    recorder = EpisodeVideoRecorder(
        videos, environments=1, fps=30, camera="rgb"
    )
    recorder.record({"policy": {"rgb": np.zeros((1, 16, 16, 3), np.uint8)}})
    clip = recorder.finish(0, 1, success=True, q_score=None)
    worker.reset_mock()
    assert _run(tmp_path, [pair], *flags, "--resume") == 0
    if damage == "partial":
        clip.rename(videos / ".env_00000_episode_00001.partial.mp4")
    elif damage == "slot":
        clip.rename(videos / clip.name.replace("env_00000", "env_00001"))
    else:
        clip.write_bytes(b"" if damage == "empty" else b"invalid")
    before = _snapshot(tmp_path)
    with pytest.raises(ValueError, match="video"):
        _run(tmp_path, [pair], *flags, "--resume")
    assert _snapshot(tmp_path) == before
    worker.assert_not_called()
