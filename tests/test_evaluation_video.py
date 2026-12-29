from pathlib import Path

import numpy as np
from pytest import raises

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
