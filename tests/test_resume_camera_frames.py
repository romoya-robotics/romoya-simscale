from contextlib import closing, nullcontext
from pathlib import Path
from unittest.mock import Mock, patch

import pytest
import torch

from simscale.evaluation.video import EpisodeVideoRecorder
from simscale.utils.recorders import LeRobotRecorderManager


def _recorder(root: Path, *, resume: bool) -> LeRobotRecorderManager:
    robot = Mock(camera_names=["front", "rear"])
    robot.camera_lerobot_key.side_effect = str
    return LeRobotRecorderManager(
        repo_id="local/test",
        root=str(root),
        base_width=16,
        base_height=16,
        robot_spec=robot,
        resume=resume,
    )


def _record_pair(recorder: LeRobotRecorderManager) -> None:
    recorder.start_recording()
    row = torch.arange(14, dtype=torch.float32).unsqueeze(0)
    pixels = torch.zeros((1, 16, 16, 3), dtype=torch.uint8)
    obs = {
        "front_camera_rgb": pixels,
        "rear_camera_rgb": pixels,
        "left_arm_joint_pos": row[:, :7],
        "right_arm_joint_pos": row[:, 7:],
    }
    for _ in range(2):
        recorder.record_frame(obs, row)


def _write_video(path: Path, frames: int) -> None:
    writer = EpisodeVideoRecorder(
        path.parent, environments=1, fps=30, camera="front"
    )
    pixels = torch.zeros((1, 16, 16, 3), dtype=torch.uint8)
    with closing(writer):
        for _ in range(frames):
            writer.record({"policy": {"front": pixels}})
        writer.finish(0, 1, success=True, q_score=None).rename(path)


@pytest.mark.parametrize("video_frames", [0, 1, 2])
@pytest.mark.parametrize("damage", ["truncated", "gap", "none"])
def test_resume_requires_complete_source_for_rebuild(
    tmp_path: Path, video_frames: int, damage: str
) -> None:
    root = tmp_path / "recording"
    with closing(_recorder(root, resume=False)) as recorder:
        _record_pair(recorder)
        assert recorder.save_episode()
    frame = (
        root / "images/observation.images.rear/episode_000000/frame_000001.png"
    )
    if damage == "truncated":
        frame.write_bytes(frame.read_bytes()[:40])
    elif damage == "gap":
        frame.rename(frame.with_name("frame_000002.png"))
    videos = [
        root / f"videos/chunk-000/observation.images.{key}/episode_000000.mp4"
        for key in ("front", "rear")
    ]
    if video_frames:
        for video in videos:
            video.parent.mkdir(parents=True, exist_ok=True)
            video.write_bytes(b"original video")
    originals = {p: p.read_bytes() for p in root.rglob("*.png")}
    with (
        patch(
            "simscale.utils.recorders.find_working_video_tools",
            return_value=tmp_path,
        ),
        patch("simscale.utils.recorders.subprocess") as tools,
    ):
        tools.run.return_value = Mock(
            returncode=0, stdout=str(video_frames), stderr=""
        )
        if video_frames < 2 and damage != "none":
            with (
                pytest.raises(
                    ValueError, match=r"episode_000000\.mp4.*frame_000001\.png"
                ),
                closing(_recorder(root, resume=True)),
            ):
                pass
        else:
            with closing(_recorder(root, resume=True)) as resumed:
                assert resumed.episode_count == 1
    assert {p: p.read_bytes() for p in root.rglob("*.png")} == originals
    if video_frames == 1 and damage == "none":
        assert all(not video.exists() for video in videos)
        archived = list(root.rglob("*.mp4.interrupted"))
        assert len(archived) == 2
        assert all(p.read_bytes() == b"original video" for p in archived)
    elif video_frames:
        assert all(p.read_bytes() == b"original video" for p in videos)
    else:
        assert all(not video.exists() for video in videos)


@pytest.mark.parametrize("replay", [False, True])
@pytest.mark.parametrize("frames", [1, 2])
def test_cleanup_requires_full_video(
    tmp_path: Path, replay: bool, frames: int
) -> None:
    def encode(
        _directory: Path, path: Path, *_args: object, **_kw: object
    ) -> None:
        _write_video(path, frames)

    root = tmp_path / "recording"
    module = "lerobot.common.datasets.lerobot_dataset"
    outcome = (
        pytest.raises(RuntimeError, match=r"episode_000000\.mp4")
        if frames == 1
        else nullcontext()
    )
    with (
        patch("simscale.utils.recorders.working_video_tools_on_path"),
        patch(f"{module}.encode_video_frames", side_effect=encode),
        patch(f"{module}.get_video_info", return_value={}),
        outcome,
        closing(_recorder(root, resume=False)) as recorder,
    ):
        _record_pair(recorder)
        if replay:
            assert recorder.save_streamed_replay_episode()
            recorder.wait_for_pending_replay_encodes()
        else:
            assert recorder.save_episode()
            recorder.consolidate(run_compute_stats=True)
    assert len(list(root.rglob("*.png"))) == (4 if frames == 1 else 0)
