import json
import subprocess
from contextlib import closing, nullcontext
from pathlib import Path
from unittest.mock import Mock, patch

import av
import pytest
import torch

from simscale.utils.recorders import LeRobotRecorderManager
from simscale.utils.video_tools import find_working_video_tools

REAR_VIDEO = "videos/chunk-000/observation.images.rear/episode_000000.mp4"
FRONT_VIDEO = "videos/chunk-000/observation.images.front/episode_000000.mp4"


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


def _record_pair(
    recorder: LeRobotRecorderManager, *, resize_rear: bool = False
) -> None:
    recorder.start_recording()
    row = torch.arange(14, dtype=torch.float32).unsqueeze(0)
    pixels = torch.zeros((1, 16, 16, 3), dtype=torch.uint8)
    obs = {
        "front_camera_rgb": pixels,
        "rear_camera_rgb": pixels,
        "left_arm_joint_pos": row[:, :7],
        "right_arm_joint_pos": row[:, 7:],
    }
    recorder.record_frame(obs, row)
    if resize_rear:
        obs["rear_camera_rgb"] = torch.zeros((1, 24, 32, 3), dtype=torch.uint8)
    recorder.record_frame(obs, row)


@pytest.mark.parametrize("replay", [False, True])
def test_reject_wrong_size_before_metadata(
    tmp_path: Path, replay: bool
) -> None:
    root = tmp_path / "recording"
    with (
        pytest.raises(OSError, match=r"rear/episode_000000/frame_000001\.png"),
        closing(_recorder(root, resume=False)) as recorder,
    ):
        _record_pair(recorder, resize_rear=True)
        if replay:
            recorder.save_streamed_replay_episode()
        else:
            recorder.save_episode()
    assert not (root / "meta/episodes.jsonl").exists()
    assert not list(root.rglob("*.parquet"))
    assert len(list(root.rglob("*.png"))) == 4


def _write_media(path: Path, frames: int, damage: str = "none") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    size = "32x24" if damage == "size" else "16x16"
    fps = 60 if damage == "fps" else 30
    ffmpeg = find_working_video_tools() / "ffmpeg"
    args = [str(ffmpeg), "-nostdin", "-loglevel", "error", "-y"]
    args += ["-f", "lavfi", "-i", f"color=size={size}:rate={fps}"]
    args += ["-frames:v", str(frames), "-threads", "1"]
    if path.suffix == ".mp4":
        args += ["-c:v", "libx264", "-movflags", "+faststart"]
        if damage == "offset":
            args += ["-output_ts_offset", "0.5"]
    subprocess.run([*args, str(path)], check=True)
    if damage == "header":
        path.write_bytes(path.read_bytes()[:12])
    if damage not in ("truncated", "corrupt"):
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
    "damage", ["truncated", "payload", "gap", "extra", "size", "none"]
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
    elif damage == "size":
        _write_media(frame, 1, "size")
    elif damage == "gap":
        frame.rename(extra)
    elif damage == "extra":
        extra.write_bytes(frame.read_bytes())
    videos = [root / FRONT_VIDEO, root / REAR_VIDEO]
    if video_frames:
        for video in videos:
            _write_media(video, video_frames)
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


@pytest.mark.parametrize("replay", [False, True])
@pytest.mark.parametrize(
    "damage",
    ["short", "none", "truncated", "corrupt", "size", "fps", "offset"],
)
def test_cleanup_requires_full_video(
    tmp_path: Path, replay: bool, damage: str
) -> None:
    root = tmp_path / "recording"
    valid = damage == "none"
    outcome = (
        nullcontext()
        if valid
        else pytest.raises(RuntimeError, match=r"rear/episode_000000\.mp4")
    )
    with outcome, closing(_recorder(root, resume=False)) as recorder:
        _record_pair(recorder)
        _write_media(root / REAR_VIDEO, 1 if damage == "short" else 2, damage)
        if replay:
            assert recorder.save_streamed_replay_episode()
            recorder.wait_for_pending_replay_encodes()
        else:
            assert recorder.save_episode()
            recorder.consolidate(run_compute_stats=True)
    assert len(list(root.rglob("*.png"))) == (0 if valid else 4)
    if not replay and damage in ("size", "fps"):
        info_path = root / "meta/info.json"
        previous = json.loads(info_path.read_text())
        feature = previous["features"]["observation.images.rear"]
        assert not feature.get("info")
        feature["info"] = {"video.fps": 60}
        info_path.write_text(json.dumps(previous))
        with closing(_recorder(root, resume=True)) as resumed:
            resumed.consolidate(run_compute_stats=True)
        meta = json.loads(info_path.read_text())
        info = meta["features"]["observation.images.rear"]["info"]
        assert info["video.width"] == info["video.height"] == 16
        assert info["video.fps"] == 30


@pytest.mark.parametrize(
    "damage", ["header", "truncated", "corrupt", "size", "fps", "offset"]
)
@pytest.mark.parametrize("cleaned_front", [False, True])
@pytest.mark.parametrize("replay", [False, True])
def test_resume_rebuilds_invalid_video(
    tmp_path: Path, damage: str, cleaned_front: bool, replay: bool
) -> None:
    root = tmp_path / "recording"
    with closing(_recorder(root, resume=False)) as recorder:
        _record_pair(recorder)
        assert recorder.save_episode()
    rear = root / REAR_VIDEO
    _write_media(rear, 2, damage)
    original = rear.read_bytes()
    if damage == "header" and not cleaned_front:
        with (
            patch("av.open", side_effect=PermissionError("access denied")),
            pytest.raises(RuntimeError, match="access denied"),
            closing(_recorder(root, resume=True)),
        ):
            pass
        assert rear.read_bytes() == original
    front = root / FRONT_VIDEO
    if cleaned_front:
        _write_media(front, 2)
        (root / "images/observation.images.front/episode_000000").rename(
            tmp_path / "removed"
        )
    original_front = front.read_bytes() if cleaned_front else None

    with closing(_recorder(root, resume=True)) as resumed:
        assert resumed.episode_count == 1
        assert not rear.exists()
        (archived,) = root.rglob("*.mp4.interrupted")
        assert archived.read_bytes() == original
        assert len(list(root.rglob("*.png"))) == (2 if cleaned_front else 4)
        if replay:
            resumed.encode_replay_episode_and_cleanup(0)
        resumed.consolidate(run_compute_stats=True)
    if cleaned_front:
        assert front.read_bytes() == original_front
    assert not list(root.rglob("*.png"))
    videos = list(root.rglob("*.mp4"))
    assert len(videos) == 2
    for path in videos:
        with av.open(str(path)) as video:
            assert sum(1 for _ in video.decode(video=0)) == 2


@pytest.mark.parametrize("damage", ["shift", "size", "crc"])
def test_recheck_sources_before_encoding(tmp_path: Path, damage: str) -> None:
    root = tmp_path / "recording"
    with closing(_recorder(root, resume=False)) as recorder:
        _record_pair(recorder)
        assert recorder.save_episode()
        recorder.wait_for_pending_saves()
        folder = root / "images/observation.images.rear/episode_000000"
        if damage == "shift":
            (folder / "frame_000000.png").rename(folder / "frame_000002.png")
        elif damage == "crc":
            path = folder / "frame_000001.png"
            data = bytearray(path.read_bytes())
            start = data.index(b"IDAT")
            length = int.from_bytes(data[start - 4 : start], "big")
            data[start + 4 + length] ^= 255
            path.write_bytes(data)
        else:
            _write_media(folder / "frame_000001.png", 1, "size")
        with pytest.raises(ValueError, match=r"rear/episode_000000"):
            recorder.consolidate(run_compute_stats=True)
    assert len(list(root.rglob("*.png"))) == 4
    assert not list(root.rglob("*.mp4"))
