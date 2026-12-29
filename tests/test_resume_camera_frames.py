from collections.abc import Generator
from contextlib import closing, contextmanager, nullcontext
from functools import partial
from pathlib import Path
from unittest.mock import Mock, patch

import av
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


def _write_video(path: Path, frames: int, damage: str = "none") -> None:
    writer = EpisodeVideoRecorder(
        path.parent, environments=1, fps=30, camera="front"
    )
    pixels = torch.zeros((1, 16, 16, 3), dtype=torch.uint8)
    faststart = partial(av.open, options={"movflags": "+faststart"})
    with patch("av.open", faststart), closing(writer):
        for _ in range(frames):
            writer.record({"policy": {"front": pixels}})
        writer.finish(0, 1, success=True, q_score=None).rename(path)

    if damage == "none":
        return
    with av.open(str(path)) as video:
        last = [packet for packet in video.demux(video=0) if packet.size][-1]
    assert last.pos is not None
    with path.open("r+b") as file:
        file.seek(last.pos)
        if damage == "truncated":
            file.truncate()
        else:
            file.write(bytes(last.size))
    with av.open(str(path)) as video:
        assert video.streams.video[0].frames == frames


@pytest.mark.parametrize("video_frames", [0, 1, 2])
@pytest.mark.parametrize(
    "damage", ["truncated", "payload", "gap", "extra", "none"]
)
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
    extra = frame.with_name("frame_000002.png")
    if damage == "truncated":
        frame.write_bytes(frame.read_bytes()[:40])
    elif damage == "payload":
        data = bytearray(frame.read_bytes())
        data[data.index(b"IDAT") + 4] ^= 255
        frame.write_bytes(data)
    elif damage == "gap":
        frame.rename(extra)
    elif damage == "extra":
        extra.write_bytes(frame.read_bytes())
    videos = [
        root / f"videos/chunk-000/observation.images.{key}/episode_000000.mp4"
        for key in ("front", "rear")
    ]
    if video_frames:
        for video in videos:
            _write_video(video, video_frames)
    originals = {p: p.read_bytes() for p in root.rglob("*.png")}
    encoded = {p: p.read_bytes() for p in videos if p.exists()}
    if video_frames < 2 and damage != "none":
        reason = r"PNGs 3/2" if damage == "extra" else r"frame_000001\.png"
        with (
            pytest.raises(ValueError, match=rf"episode_000000\.mp4.*{reason}"),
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
        for path in archived:
            original = path.relative_to(
                root / ".resume_quarantine"
            ).with_suffix("")
            assert path.read_bytes() == encoded[root / original]
    else:
        assert {p: p.read_bytes() for p in videos if p.exists()} == encoded


@contextmanager
def _encoder(frames: int, damage: str) -> Generator[None, None, None]:
    def encode(
        _directory: Path, path: Path, *_args: object, **_kw: object
    ) -> None:
        if path.parent.name == "observation.images.rear":
            _write_video(path, frames, damage)
        else:
            _write_video(path, 2)

    module = "lerobot.common.datasets.lerobot_dataset"
    with (
        patch("simscale.utils.recorders.working_video_tools_on_path"),
        patch(f"{module}.encode_video_frames", side_effect=encode),
        patch(f"{module}.get_video_info", return_value={}),
    ):
        yield


@pytest.mark.parametrize("replay", [False, True])
@pytest.mark.parametrize(
    ("frames", "damage"),
    [(1, "none"), (2, "none"), (2, "truncated"), (2, "corrupt")],
)
def test_cleanup_requires_full_video(
    tmp_path: Path, replay: bool, frames: int, damage: str
) -> None:
    root = tmp_path / "recording"
    valid = frames == 2 and damage == "none"
    outcome = (
        nullcontext()
        if valid
        else pytest.raises(RuntimeError, match=r"rear/episode_000000\.mp4")
    )
    with (
        _encoder(frames, damage),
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
    assert len(list(root.rglob("*.png"))) == (0 if valid else 4)


@pytest.mark.parametrize("damage", ["truncated", "corrupt"])
def test_resume_rebuilds_undecodable_video(
    tmp_path: Path, damage: str
) -> None:
    root = tmp_path / "recording"
    with closing(_recorder(root, resume=False)) as recorder:
        _record_pair(recorder)
        assert recorder.save_episode()
    rear = root / "videos/chunk-000/observation.images.rear/episode_000000.mp4"
    _write_video(rear, 2, damage)
    original = rear.read_bytes()

    with (
        _encoder(2, "none"),
        closing(_recorder(root, resume=True)) as resumed,
    ):
        assert resumed.episode_count == 1
        assert not rear.exists()
        (archived,) = root.rglob("*.mp4.interrupted")
        assert archived.read_bytes() == original
        assert len(list(root.rglob("*.png"))) == 4
        resumed.consolidate(run_compute_stats=True)
    assert not list(root.rglob("*.png"))
    videos = list(root.rglob("*.mp4"))
    assert len(videos) == 2
    for path in videos:
        with av.open(str(path)) as video:
            assert sum(1 for _ in video.decode(video=0)) == 2
