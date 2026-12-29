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

INVALID_PNG_FORMATS = ("gray", "rgba", "rgb48be", "pal8")
BAD_IMAGES = ("payload", "size", *INVALID_PNG_FORMATS)
SOURCES = ("truncated", "gap", "extra", "none", "missing", *BAD_IMAGES)
BAD_VIDEOS = {
    "truncated": "Decoded|Cannot decode|Corrupt",
    "corrupt": "Decoded|Cannot decode|Corrupt",
    "size": "32x24", "fps": "fps", "offset": "timestamp",
    "mono": "gray", "gbrp": "gbrp",
}
REAR_VIDEO = "videos/chunk-000/observation.images.rear/episode_000000.mp4"
REAR_IMAGES = "images/observation.images.rear/episode_000000"
FRONT_VIDEO = "videos/chunk-000/observation.images.front/episode_000000.mp4"


def _recorder(root: Path, *, resume: bool) -> LeRobotRecorderManager:
    robot = Mock(camera_names=["front", "rear"], camera_lerobot_key=str)
    return LeRobotRecorderManager(
        "local/test", str(root), base_width=16, base_height=16,
        robot_spec=robot, resume=resume,
    )


def _record_pair(rec: LeRobotRecorderManager, *, resize: bool = False) -> None:
    rec.start_recording()
    row = torch.arange(14, dtype=torch.float32).unsqueeze(0)
    pixels = torch.zeros((1, 16, 16, 3), dtype=torch.uint8)
    obs = {
        "front_camera_rgb": pixels, "rear_camera_rgb": pixels,
        "left_arm_joint_pos": row[:, :7], "right_arm_joint_pos": row[:, 7:],
    }
    rec.record_frame(obs, row)
    if resize:
        obs["rear_camera_rgb"] = torch.zeros((1, 24, 32, 3), dtype=torch.uint8)
    rec.record_frame(obs, row)


def _write_media(path: Path, frames: int, damage: str = "none") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    size = "32x24" if damage == "size" else "16x16"
    fps = 60 if damage == "fps" else 30
    ffmpeg = find_working_video_tools() / "ffmpeg"
    args = [str(ffmpeg), "-nostdin", "-loglevel", "error", "-y"]
    args += ["-f", "lavfi", "-i", f"color=size={size}:rate={fps}"]
    args += ["-frames:v", str(frames), "-threads", "1"]
    if damage in INVALID_PNG_FORMATS:
        args += ["-pix_fmt", damage]
    elif damage == "mono":
        args += ["-c:v", "jpeg2000", "-pix_fmt", "gray"]
    elif path.suffix == ".mp4":
        codec = "libx264rgb" if damage == "gbrp" else "libx264"
        args += ["-c:v", codec, "-movflags", "+faststart"]
        if damage == "offset":
            args += ["-output_ts_offset", "0.5"]
    subprocess.run([*args, str(path)], check=True)
    if damage in ("payload", "crc"):
        data = bytearray(path.read_bytes())
        start = data.index(b"IDAT")
        length = int.from_bytes(data[start - 4 : start], "big")
        offset = length if damage == "crc" else 0
        data[start + 4 + offset] ^= 255
        path.write_bytes(data)
    elif damage == "header":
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


def _saved_root(tmp_path: Path, count: int = 1) -> Path:
    root = tmp_path / "recording"
    with closing(_recorder(root, resume=False)) as recorder:
        for _ in range(count):
            _record_pair(recorder)
            assert recorder.save_episode()
    return root


@pytest.mark.parametrize("mode", ["deferred", "replay", "inline"])
@pytest.mark.parametrize("damage", ["size", "payload"])
def test_bad_png_on_save(tmp_path: Path, mode: str, damage: str) -> None:
    root = tmp_path / "recording"

    def save(path: str) -> None:
        bad = Path(path) == root / REAR_IMAGES / "frame_000001.png"
        _write_media(Path(path), 1, "payload" if bad else "none")

    broken_writer = patch("PIL.Image.Image.save", side_effect=save)
    with (
        broken_writer if damage == "payload" else nullcontext(),
        pytest.raises(OSError, match=r"rear/episode_000000/frame_000001\.png"),
        closing(_recorder(root, resume=False)) as recorder,
    ):
        _record_pair(recorder, resize=damage == "size")
        if mode == "replay":
            recorder.save_streamed_replay_episode()
        else:
            recorder.save_episode(encode_videos=mode == "inline")
    assert not (root / "meta/episodes.jsonl").exists()
    assert not list(root.rglob("*.parquet"))
    assert len(list(root.rglob("*.png"))) == 4


@pytest.mark.parametrize("video_frames", [0, 1, 2])
@pytest.mark.parametrize("damage", SOURCES)
@pytest.mark.parametrize("index", [0, 1])
def test_resume_requires_complete_source_for_rebuild(
    tmp_path: Path, video_frames: int, damage: str, index: int
) -> None:
    root = _saved_root(tmp_path, index + 1)
    name = f"episode_{index:06d}"
    frame = (root / REAR_IMAGES).with_name(name) / "frame_000001.png"
    extra = frame.with_name("frame_000002.png")
    if damage == "truncated":
        frame.write_bytes(frame.read_bytes()[:40])
    elif damage == "missing":
        frame.parent.rename(root.parent / "removed")
    elif damage in BAD_IMAGES:
        _write_media(frame, 1, damage)
    elif damage == "gap":
        frame.rename(extra)
    elif damage == "extra":
        extra.write_bytes(frame.read_bytes())
    videos = [root / FRONT_VIDEO, (root / REAR_VIDEO).with_name(name + ".mp4")]
    if video_frames:
        for video in videos:
            _write_media(video, video_frames)
    originals = {p: p.read_bytes() for p in root.rglob("*.png")}
    encoded = {p: p.read_bytes() for p in videos if p.exists()}
    if video_frames < 2 and damage != "none":
        reasons = {"extra": "PNGs 3/2", "missing": "PNGs 0/2"}
        reason = reasons.get(damage, r"frame_000001\.png")
        if damage == "size":
            reason += ".*32x24"
        with pytest.raises(ValueError, match=rf"{name}\.mp4.*{reason}"):
            _recorder(root, resume=True).close()
    else:
        with closing(_recorder(root, resume=True)) as resumed:
            assert resumed.episode_count == index + 1
    assert {p: p.read_bytes() for p in root.rglob("*.png")} == originals
    if video_frames == 1 and damage == "none":
        assert all(not video.exists() for video in videos)
        archived = list(root.rglob("*.mp4.interrupted"))
        assert len(archived) == 2
        for path in archived:
            source = path.relative_to(root / ".resume_quarantine")
            assert path.read_bytes() == encoded[root / source.with_suffix("")]
    else:
        assert {p: p.read_bytes() for p in videos if p.exists()} == encoded


@pytest.mark.parametrize("mode", ["generation", "replay", "after_cleanup"])
@pytest.mark.parametrize("damage", ["short", "none", *BAD_VIDEOS])
def test_video_cleanup(tmp_path: Path, mode: str, damage: str) -> None:
    root = tmp_path / "recording"
    invalid = pytest.raises(RuntimeError, match=r"rear/episode_000000\.mp4")
    outcome = nullcontext() if damage == "none" else invalid
    with outcome as error, closing(_recorder(root, resume=False)) as recorder:
        _record_pair(recorder)
        if mode == "after_cleanup":
            assert recorder.save_streamed_replay_episode()
            recorder.wait_for_pending_replay_encodes()
            assert not list(root.rglob("*.png"))
        _write_media(root / REAR_VIDEO, 1 if damage == "short" else 2, damage)
        if mode == "replay":
            assert recorder.save_streamed_replay_episode()
            recorder.wait_for_pending_replay_encodes()
        else:
            if mode == "generation":
                assert recorder.save_episode()
            recorder.consolidate(run_compute_stats=True)
    if error is not None:
        error.match(BAD_VIDEOS.get(damage, "reports"))
    removed = damage == "none" or mode == "after_cleanup"
    assert len(list(root.rglob("*.png"))) == (0 if removed else 4)
    if mode == "generation" and damage in ("size", "fps"):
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


@pytest.mark.parametrize("damage", ["header", *BAD_VIDEOS])
@pytest.mark.parametrize("cleaned_front", [False, True])
@pytest.mark.parametrize("replay", [False, True])
def test_resume_rebuilds_invalid_video(
    tmp_path: Path, damage: str, cleaned_front: bool, replay: bool
) -> None:
    root = _saved_root(tmp_path)
    rear = root / REAR_VIDEO
    _write_media(rear, 2, damage)
    original = rear.read_bytes()
    if damage == "header" and not cleaned_front:
        with (
            patch("av.open", side_effect=PermissionError("access denied")),
            pytest.raises(RuntimeError, match="access denied"),
        ):
            _recorder(root, resume=True).close()
        stream = Mock(frames=2, average_rate=30, codec_context=None)
        with patch("av.open") as opened:
            opened.return_value.__enter__.return_value.streams.video = [stream]
            with pytest.raises(RuntimeError, match="No decoder available"):
                _recorder(root, resume=True).close()
        assert rear.read_bytes() == original
        assert len(list(root.rglob("*.png"))) == 4
    front = root / FRONT_VIDEO
    if cleaned_front:
        _write_media(front, 2)
        folder = root / "images/observation.images.front/episode_000000"
        folder.rename(tmp_path / "removed")
    original_front = front.read_bytes() if cleaned_front else None

    with closing(_recorder(root, resume=True)) as resumed:
        assert resumed.episode_count == 1
        assert not rear.exists()
        (archived,) = root.rglob("*.mp4.interrupted")
        assert archived.read_bytes() == original
        assert len(list(root.rglob("*.png"))) == (2 if cleaned_front else 4)
        if replay:
            resumed.encode_replay_episode_and_cleanup(0)
            with patch("av.open", side_effect=AssertionError("reopened MP4")):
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
        folder = root / REAR_IMAGES
        if damage == "shift":
            (folder / "frame_000000.png").rename(folder / "frame_000002.png")
        else:
            _write_media(folder / "frame_000001.png", 1, damage)
        with pytest.raises(ValueError, match=r"rear/episode_000000"):
            recorder.consolidate(run_compute_stats=True)
    assert len(list(root.rglob("*.png"))) == 4
    assert not list(root.rglob("*.mp4"))
