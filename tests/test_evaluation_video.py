from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
from pytest import mark, raises

from simscale.evaluation.video import (
    EpisodeVideoRecorder,
    validate_episode_videos,
)


def test_uneven_recordings(tmp_path: Path) -> None:
    recorder = EpisodeVideoRecorder(
        tmp_path, environments=2, fps=30, camera="rgb",
        max_episodes_per_slot=(2, 1),
    )
    frames = {"policy": {"rgb": np.zeros((2, 16, 16, 3), np.uint8)}}
    recorder.record(frames)
    recorder.finish(0, 1, success=True, q_score=1.0)
    recorder.finish(1, 1, success=False, q_score=0.0)
    recorder.record(frames)
    recorder.finish(0, 2, success=True, q_score=1.0)
    validate_episode_videos(tmp_path, (2, 1), 2 / 3)
    with raises(ValueError, match="Unexpected episode video"):
        validate_episode_videos(tmp_path, (1, 2), 2 / 3)
    with raises(ValueError, match="video outcomes"):
        validate_episode_videos(tmp_path, (2, 1), 1 / 3)


@mark.parametrize(("width", "height"), [(20, 15), (161, 120)])
def test_odd_video_dimensions(tmp_path: Path, width: int, height: int) -> None:
    recorder = EpisodeVideoRecorder(
        tmp_path, environments=1, fps=30, camera="rgb",
    )
    frames = np.zeros((1, height, width, 3), np.uint8)
    with (
        patch("av.open") as start,
        raises(ValueError, match=f"{width}x{height}"),
    ):
        recorder.record({"policy": {"rgb": frames}})
    start.assert_not_called()
    recorder.close()
    assert not list(tmp_path.iterdir())


@mark.parametrize("failure", ["setup", "encode", "mux"])
def test_failed_recording_cleanup(tmp_path: Path, failure: str) -> None:
    recorder = EpisodeVideoRecorder(
        tmp_path, environments=1, fps=30, camera="rgb",
    )
    container = Mock()
    stream = container.add_stream.return_value
    stream.encode.return_value = [object()]
    operation = {
        "setup": container.add_stream,
        "encode": stream.encode,
        "mux": container.mux,
    }[failure]
    operation.side_effect = RuntimeError(failure)

    def open_video(path: str | Path, mode: str) -> Mock:
        assert mode == "w"
        Path(path).touch()
        return container

    frames = {"policy": {"rgb": np.zeros((1, 16, 16, 3), np.uint8)}}
    with (
        patch("av.open", side_effect=open_video),
        raises(RuntimeError, match=failure),
    ):
        try:
            recorder.record(frames)
        finally:
            recorder.close()
    recorder.close()
    container.close.assert_called_once()
    assert stream.encode.call_count == (0 if failure == "setup" else 1)
    assert not list(tmp_path.iterdir())
