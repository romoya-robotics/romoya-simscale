import json
import re
import subprocess
from contextlib import closing, nullcontext
from pathlib import Path
from unittest.mock import Mock, patch

import av
import pytest
import torch

from simscale.utils.recorders import LeRobotRecorderManager as Recorder
from simscale.utils.video_tools import find_working_video_tools

INVALID_PNG_FORMATS = ("gray", "rgba", "rgb48be", "pal8")
BAD_IMAGES = ("payload", "size", *INVALID_PNG_FORMATS)
LONG_EXTRA = "a" * 236 + ".mp4"
SOURCES = ("truncated", "gap", "extra", "none", "missing", *BAD_IMAGES)
ENC = {"gray": "jpeg2000", "codec": "jpeg2000", "gbrp": "libx264rgb"}
BAD_VIDEOS = {
    "audio": "stream counts", "multi": "stream counts",
    "truncated": "Decoded|Cannot decode|Corrupt",
    "corrupt": "Decoded|Cannot decode|Corrupt",
    "size": "32x24", "fps": "fps", "pts": "timestamp", "mov": "qt",
    "gray": "gray", "gbrp": "gbrp", "codec": "jpeg2000", "yuv444p": "yuv444p",
}
CLEANUP_ERRORS = {**BAD_VIDEOS, "short": "reports", "edge": "timestamp"}
REAR_KEY = "observation.images.rgb2"
REAR_VIDEO = f"videos/chunk-000/{REAR_KEY}/episode_000000.mp4"
REAR_IMAGES = f"images/{REAR_KEY}/episode_000000"
FRONT_VIDEO = "videos/chunk-000/observation.images.rgb1/episode_000000.mp4"


def _recorder(root: Path, *, resume: bool) -> Recorder:
    robot = Mock(camera_names=["rgb1", "rgb2"], camera_lerobot_key=str)
    return Recorder("local/test", str(root), robot_spec=robot, resume=resume,
                    base_width=16, base_height=12)


def _record_frames(rec: Recorder, n: int = 2, *, resize: bool = False) -> None:
    rec.start_recording()
    row = torch.arange(14, dtype=torch.float32).unsqueeze(0)
    pixels = torch.zeros((1, 12, 16, 3), dtype=torch.uint8)
    obs = {
        "rgb1_camera_rgb": pixels, "rgb2_camera_rgb": pixels,
        "left_arm_joint_pos": row[:, :7], "right_arm_joint_pos": row[:, 7:],
    }
    for index in range(n):
        if resize and index == 1:
            obs["rgb2_camera_rgb"] = pixels.repeat(1, 2, 2, 1)
        rec.record_frame(obs, row)


def _write_media(path: Path, frames: int, damage: str = "none") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    size = "32x24" if damage == "size" else "16x12"
    fps = 60 if damage == "fps" else 30
    ffmpeg = find_working_video_tools() / "ffmpeg"
    args = f"-nostdin -v error -y -f lavfi -i color=s={size}:r={fps}".split()
    args += {
        "mov": "-f mov", "mp41": "-brand mp41", "multi": "-map 0 -map 0",
        "rounded": "-video_track_timescale 20000 -brand mp42",
        "pts": "-output_ts_offset 0.5", "audio": "-f lavfi -i anullsrc=d=0.1",
        "edge": r"-bf 0 -vf settb=1/30000,setpts=PTS+3*eq(N\,6) "
                "-fps_mode passthrough -enc_time_base 1:30000",
    }.get(damage, "").split()
    args += ["-frames:v", str(frames), "-threads", "1"]
    if path.suffix == ".mp4":
        args += ["-c:v", ENC.get(damage, "libx264"), "-movflags", "faststart"]
    if damage in (*INVALID_PNG_FORMATS, "yuv444p"):
        args += ["-pix_fmt", damage]
    subprocess.run([ffmpeg, *args, path], check=True)
    if damage in ("payload", "crc"):
        data = bytearray(path.read_bytes())
        pos = data.index(b"IDAT")
        offset = int.from_bytes(data[pos - 4 : pos]) if damage == "crc" else 0
        data[pos + 4 + offset] ^= 255
        path.write_bytes(data)
    elif damage == "header":
        path.write_bytes(path.read_bytes()[:12])
    if damage not in ("truncated", "corrupt"):
        return
    with av.open(str(path)) as video:
        last = [packet for packet in video.demux(video=0) if packet.size][-1]
    assert last.pos is not None
    tail = b"" if damage == "truncated" else bytes(last.size)
    path.write_bytes(path.read_bytes()[:last.pos] + tail)
    with av.open(str(path)) as video:
        assert video.streams.video[0].frames == frames


def _saved_root(tmp_path: Path, count: int = 1) -> Path:
    root = tmp_path / "recording"
    with closing(_recorder(root, resume=False)) as recorder:
        for _ in range(count):
            _record_frames(recorder)
            assert recorder.save_episode()
    return root


@pytest.mark.parametrize("mode", ["deferred", "replay", "inline"])
@pytest.mark.parametrize("damage", ["size", "payload"])
def test_bad_png_on_save(tmp_path: Path, mode: str, damage: str) -> None:
    root = tmp_path / "recording"

    def save(path: str) -> None:
        bad = Path(path) == root / REAR_IMAGES / "frame_000001.png"
        _write_media(Path(path), 1, "payload" if bad else "none")

    writer = patch("PIL.Image.Image.save", side_effect=save)
    with (
        writer if damage == "payload" else nullcontext(),
        pytest.raises(OSError, match=r"rgb2/episode_000000/frame_000001\.png"),
        closing(_recorder(root, resume=False)) as recorder,
    ):
        _record_frames(recorder, resize=damage == "size")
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
            _write_media(video, video_frames, "mp41")
    originals = {p: p.read_bytes() for p in root.rglob("*.png")}
    encoded = {p: p.read_bytes() for p in videos if p.exists()}
    if video_frames < 2 and damage != "none":
        reasons = {"extra": "PNGs 3/2", "missing": "PNGs 0/2"}
        reasons["size"] = r"frame_000001\.png.*32x24"
        reason = reasons.get(damage, r"frame_000001\.png")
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
@pytest.mark.parametrize("damage", ["none", "rounded", *CLEANUP_ERRORS])
def test_video_cleanup(tmp_path: Path, mode: str, damage: str) -> None:
    root = tmp_path / "recording"
    invalid = pytest.raises(RuntimeError, match=r"rgb2/episode_000000\.mp4")
    valid = damage not in CLEANUP_ERRORS
    n = {"rounded": 3, "edge": 9}.get(damage, 2)
    outcome = nullcontext() if valid else invalid
    with outcome as error, closing(_recorder(root, resume=False)) as recorder:
        _record_frames(recorder, n)
        length = 1 if damage == "short" else n
        if mode != "after_cleanup":
            _write_media(root / REAR_VIDEO, length, damage)
        if mode == "generation":
            assert recorder.save_episode()
        else:
            assert recorder.save_streamed_replay_episode()
            recorder.wait_for_pending_replay_encodes()
            assert not list(root.rglob("*.png"))
        if mode == "after_cleanup":
            _write_media(root / REAR_VIDEO, length, damage)
        recorder.consolidate(run_compute_stats=True)
    if error is not None:
        detail = str(error.value).replace(str(tmp_path), "")
        assert re.search(CLEANUP_ERRORS[damage], detail)
    removed = valid or mode == "after_cleanup"
    assert len(list(root.rglob("*.png"))) == (0 if removed else 2 * n)
    info_path = root / "meta/info.json"
    if mode == "generation" and damage in ("size", "fps"):
        previous = json.loads(info_path.read_text())
        feature = previous["features"][REAR_KEY]
        assert not feature.get("info")
        feature["info"] = {"video.fps": 60}
        info_path.write_text(json.dumps(previous))
        with closing(_recorder(root, resume=True)) as resumed:
            extra = root / "images/other/episode_000001/frame_000000.png"
            _write_media(extra, 1)
            resumed.consolidate(run_compute_stats=True)
            assert extra.is_file()
    elif not valid:
        return
    info = json.loads(info_path.read_text())["features"][REAR_KEY]["info"]
    assert (info["video.width"], info["video.height"]) == (16, 12)
    custom = json.loads((root / "meta/metadata.json").read_text())
    video = custom["modalities"]["video"]["rgb2"]
    assert info["video.fps"] == video["fps"] == 30
    assert info["video.codec"] == video["codec"] == "h264"
    assert info["video.pix_fmt"] == video["pixel_format"] == "yuv420p"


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
        denied = patch("av.open", side_effect=PermissionError("access denied"))
        with denied, pytest.raises(RuntimeError, match="access denied"):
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
        _write_media(front, 2, "mp41")
        folder = root / "images/observation.images.rgb1/episode_000000"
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
    root = _saved_root(tmp_path)
    with closing(_recorder(root, resume=True)) as recorder:
        folder = root / REAR_IMAGES
        if damage == "shift":
            (folder / "frame_000000.png").rename(folder / "frame_000002.png")
        else:
            _write_media(folder / "frame_000001.png", 1, damage)
        with pytest.raises(ValueError, match=r"rgb2/episode_000000"):
            recorder.consolidate(run_compute_stats=True)
    assert len(list(root.rglob("*.png"))) == 4
    assert not list(root.rglob("*.mp4"))


@pytest.mark.parametrize(
    "extra_name", ["preview.mp4", "sidecar.parquet", LONG_EXTRA]
)
@pytest.mark.parametrize("extra_kind", ["file", "directory"])
@pytest.mark.parametrize(
    "extra_dir", [REAR_IMAGES, "images/other", "images/other/episode_000001"]
)
def test_cleanup_extra_camera_files(
    tmp_path: Path, extra_name: str, extra_dir: str, extra_kind: str
) -> None:
    root = _saved_root(tmp_path)
    extra = root / extra_dir / extra_name
    extra.parent.mkdir(parents=True, exist_ok=True)
    if extra_kind == "directory":
        extra.mkdir()
        (extra / "sentinel").write_bytes(b"extra")
    else:
        extra.write_bytes(b"extra")

    with closing(_recorder(root, resume=True)) as recorder:
        recorder.consolidate(run_compute_stats=True)

    if extra_dir.endswith("episode_000001"):
        extra = (
            root / ".resume_quarantine/images/other"
            / "episode_000001.interrupted" / extra_name
        )
    assert extra.exists() == (extra_dir != REAR_IMAGES)
    assert not list(root.rglob("*.png"))
    for video_path in (root / REAR_VIDEO, root / FRONT_VIDEO):
        with av.open(str(video_path)) as video:
            assert len(list(video.decode(video=0))) == 2


def test_consolidate_rejects_extra_live_video(tmp_path: Path) -> None:
    root = _saved_root(tmp_path)
    extra = root / "videos/chunk-000/other/preview.mp4"
    extra.parent.mkdir(parents=True)
    extra.write_bytes(b"extra")

    with (
        closing(_recorder(root, resume=True)) as recorder,
        pytest.raises(AssertionError),
    ):
        recorder.consolidate(run_compute_stats=True)

    assert extra.read_bytes() == b"extra"
    assert len(list(root.rglob("*.png"))) == 4
