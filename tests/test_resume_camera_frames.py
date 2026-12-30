import errno
import json
import os
import re
import signal
import subprocess
import sys
from collections.abc import Callable, Generator
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing, contextmanager, nullcontext
from importlib import import_module
from multiprocessing import get_context
from pathlib import Path
from threading import Event
from typing import Any, Protocol
from unittest.mock import Mock, patch

import av
import pytest
import torch
from av.error import PermissionError as AVPermissionError

from simscale.utils.recorders import LeRobotRecorderManager as Recorder
from simscale.utils.replay import replay_state_batches, validate_replay_prefix
from simscale.utils.video_tools import (
    find_working_video_tools,
    working_video_tools_on_path,
)

MANIFEST_ROW = json.dumps({
    "episode_index": 0, "source_episode_id": 0,
    "source_episode_name": "demo_0", "rendered_frames": 2,
    "retained_frames": 2,
})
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


class _VideoEpisodeEncoder(Protocol):
    def encode_episode_videos(self, episode_index: int) -> object: ...


def _bind_video_encoder(
    dataset: _VideoEpisodeEncoder,
) -> Callable[[int], object]:
    return dataset.encode_episode_videos


def _recorder(root: Path, *, resume: bool) -> Recorder:
    robot = Mock(camera_names=["rgb1", "rgb2"], camera_lerobot_key=str)
    return Recorder("local/test", str(root), robot_spec=robot, resume=resume,
                    base_width=16, base_height=12)


def _record_frames(rec: Recorder, n: int = 2, *, resize: bool = False) -> None:
    rec.start_recording()
    row = torch.arange(14, dtype=torch.float32).unsqueeze(0)
    pixels = torch.zeros((1, 12, 16, 3), dtype=torch.uint8)
    pixels[..., 0] = rec.episode_count
    obs = {
        "left_arm_joint_pos": row[:, :7], "right_arm_joint_pos": row[:, 7:],
    }
    for index in range(n):
        level = 32 + 64 * (index % 2)
        pixels[..., 1] = index // 2
        obs["rgb1_camera_rgb"] = pixels + level
        obs["rgb2_camera_rgb"] = pixels + (level + 128)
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


@contextmanager
def _edit_episode_table(root: Path) -> Generator[dict[str, list[Any]]]:
    arrow = import_module("pyarrow")
    parquet = import_module("pyarrow.parquet")
    path = root / "data/chunk-000/episode_000000.parquet"
    with parquet.ParquetFile(path) as source:
        table = source.read()
    columns = table.to_pydict()
    yield columns
    schema = table.select(list(columns)).schema
    edited = arrow.Table.from_pydict(columns, schema=schema)
    parquet.write_table(edited, path)


def _png_contents(root: Path) -> dict[Path, bytes]:
    images = {path: path.read_bytes() for path in root.rglob("*.png")}
    assert images
    return images


def _assert_pngs_preserved(previous: dict[Path, bytes]) -> None:
    for path, content in previous.items():
        assert path.read_bytes() == content, path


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
    originals = _png_contents(root)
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
    assert _png_contents(root) == originals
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
        real_encode = _bind_video_encoder(recorder.dataset)
        injected = False

        def encode_with_test_video(index: int) -> object:
            nonlocal injected
            paths = real_encode(index)
            if mode != "after_cleanup" and not injected:
                _write_media(root / REAR_VIDEO, length, damage)
                injected = True
            return paths

        with patch.object(
            recorder.dataset, "encode_episode_videos",
            side_effect=encode_with_test_video,
        ):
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


def _assert_camera_videos(
    front: Path, rear: Path, *, reused_front: bool = False
) -> None:
    front_levels = (0, 0) if reused_front else (32, 96)
    cameras = ((front, front_levels), (rear, (160, 224)))
    for path, levels in cameras:
        with av.open(str(path)) as video:
            assert video.metadata["major_brand"] in {"isom", "mp41", "mp42"}
            assert not video.streams.audio
            (stream,) = video.streams.video
            assert stream.frames == 2
            assert stream.average_rate == 30
            assert stream.codec_context is not None
            assert stream.codec_context.name == "h264"
            frames = list(video.decode(stream))
            assert len(frames) == 2
            for index, frame in enumerate(frames):
                assert not frame.is_corrupt
                assert (frame.width, frame.height) == (16, 12)
                assert frame.format.name == "yuv420p"
                assert frame.time is not None
                assert abs(frame.time - index / 30) < 0.0001
                rgb = frame.to_ndarray(format="rgb24")
                level = levels[index]
                assert level - 8 <= rgb.min() <= rgb.max() <= level + 8


def test_resume_preserves_unreadable_video_on_retry(tmp_path: Path) -> None:
    root = _saved_root(tmp_path)
    rear = root / REAR_VIDEO
    _write_media(rear, 2, "header")
    original = rear.read_bytes()
    images = _png_contents(root)
    archive = root / ".resume_quarantine" / (REAR_VIDEO + ".interrupted")

    denied = AVPermissionError(errno.EACCES, "access denied")
    for failure in (denied, PermissionError("access denied"), None):
        error = "access denied" if failure else "No decoder available"
        with patch("av.open") as opened:
            if failure is not None:
                opened.side_effect = failure
            else:
                stream = Mock(frames=2, average_rate=30, codec_context=None)
                video = opened.return_value.__enter__.return_value
                video.format.name = "mp4"
                video.metadata = {"major_brand": "isom"}
                video.streams.audio = []
                video.streams.video = [stream]
            with pytest.raises(RuntimeError, match=error):
                _recorder(root, resume=True).close()
        assert rear.read_bytes() == original
        assert not list(archive.parent.glob("*.mp4*"))
        assert _png_contents(root) == images

    _recorder(root, resume=True).close()
    assert not rear.exists()
    assert archive.read_bytes() == original
    rear.write_bytes(b"second interruption")
    _recorder(root, resume=True).close()
    assert not rear.exists()
    assert archive.read_bytes() == original
    second = archive.with_suffix(".interrupted.1")
    assert second.read_bytes() == b"second interruption"
    assert _png_contents(root) == images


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
    images = _png_contents(root)
    assert len(images) == 4
    archived = root / ".resume_quarantine" / (REAR_VIDEO + ".interrupted")
    front = root / FRONT_VIDEO
    if cleaned_front:
        _write_media(front, 2, "mp41")
        folder = root / "images/observation.images.rgb1/episode_000000"
        folder.rename(tmp_path / "removed")
        images = _png_contents(root)
        assert len(images) == 2
    original_front = front.read_bytes() if cleaned_front else None
    with closing(_recorder(root, resume=True)) as resumed:
        assert resumed.episode_count == 1
        assert not rear.exists()
        assert archived.read_bytes() == original
        assert _png_contents(root) == images
        if replay:
            resumed.encode_replay_episode_and_cleanup(0)
            assert rear.is_file()
            assert front.is_file()
            assert not list(root.rglob("*.png"))
            with patch("av.open", side_effect=AssertionError) as opened:
                resumed.encode_replay_episode_and_cleanup(0)
            opened.assert_not_called()
        resumed.consolidate(run_compute_stats=True)
    assert archived.read_bytes() == original
    if cleaned_front:
        assert front.read_bytes() == original_front
    assert not list(root.rglob("*.png"))
    assert set(root.rglob("*.mp4")) == {front, rear}
    _assert_camera_videos(front, rear, reused_front=cleaned_front)


@pytest.mark.parametrize("damage", ["shift", "size", "crc"])
def test_recheck_sources_before_encoding(tmp_path: Path, damage: str) -> None:
    root = _saved_root(tmp_path)
    with closing(_recorder(root, resume=True)) as recorder:
        folder = root / REAR_IMAGES
        if damage == "shift":
            (folder / "frame_000000.png").rename(folder / "frame_000002.png")
        else:
            _write_media(folder / "frame_000001.png", 1, damage)
        images = _png_contents(root)
        assert len(images) == 4
        with pytest.raises(ValueError, match=r"rgb2/episode_000000"):
            recorder.consolidate(run_compute_stats=True)
    assert _png_contents(root) == images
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
    payload = extra / "sentinel" if extra_kind == "directory" else extra
    payload.parent.mkdir(parents=True, exist_ok=True)
    payload.write_bytes(b"extra")

    with closing(_recorder(root, resume=True)) as recorder:
        if extra_dir.endswith("episode_000001"):
            archive = root / ".resume_quarantine/images/other"
            relative = payload.relative_to(extra.parent)
            payload = archive / "episode_000001.interrupted" / relative
            assert not extra.parent.exists()
        assert payload.read_bytes() == b"extra"
        recorder.consolidate(run_compute_stats=True)

    if extra_dir != "images/other":
        assert not extra.parent.exists()
    if extra_dir != REAR_IMAGES:
        assert payload.read_bytes() == b"extra"
    assert not list(root.rglob("*.png"))
    _assert_camera_videos(root / FRONT_VIDEO, root / REAR_VIDEO)


@pytest.mark.parametrize("relative", [
    "data/chunk-000/preview.parquet",
    "data/chunk-000/train.parquet.bak",
    "videos/chunk-000/other/preview.mp4",
])
def test_resume_rejects_extra_media_before_load(
    tmp_path: Path, relative: str
) -> None:
    root = _saved_root(tmp_path)
    extra = root / relative
    extra.parent.mkdir(parents=True, exist_ok=True)
    source = root / "data/chunk-000/episode_000000.parquet"
    table = source.read_bytes()
    payload = b"extra" if extra.suffix == ".mp4" else table
    extra.write_bytes(payload)
    images = _png_contents(root)
    assert len(images) == 4

    with patch(
        "lerobot.common.datasets.lerobot_dataset.LeRobotDataset"
    ) as loader:
        error = rf"Unexpected dataset media: .*{re.escape(extra.name)}"
        with pytest.raises(ValueError, match=error):
            _recorder(root, resume=True).close()
        loader.assert_not_called()

    assert extra.read_bytes() == payload
    assert source.read_bytes() == table
    assert _png_contents(root) == images


def test_resume_names_missing_episode_table(tmp_path: Path) -> None:
    root = _saved_root(tmp_path)
    missing = root / "data/chunk-000/episode_000000.parquet"
    missing.unlink()

    with patch(
        "lerobot.common.datasets.lerobot_dataset.LeRobotDataset"
    ) as loader:
        with pytest.raises(
            ValueError, match=r"Missing dataset media: .*000000\.parquet"
        ):
            _recorder(root, resume=True).close()
        loader.assert_not_called()
    assert len(list(root.rglob("*.png"))) == 4


def test_missing_episode_table_stops_optimized_cleanup(tmp_path: Path) -> None:
    root = tmp_path / "recording"
    with closing(_recorder(root, resume=False)) as recorder:
        _record_frames(recorder, 2)
        assert recorder.save_episode()
        _record_frames(recorder, 3)
        assert recorder.save_episode()
    originals = _png_contents(root)
    assert len(originals) == 10

    child = """
from contextlib import closing
from pathlib import Path
from runpy import run_path
import sys
import pytest

root = Path(sys.argv[1])
recorder_for = run_path(sys.argv[2])["_recorder"]
with closing(recorder_for(root, resume=True)) as recorder:
    (root / "data/chunk-000/episode_000000.parquet").unlink()
    error = "Missing dataset media: .*episode_000000[.]parquet"
    with pytest.raises(ValueError, match=error):
        recorder.consolidate(run_compute_stats=False)
print("Missing table rejected")
"""
    result = subprocess.run(
        [sys.executable, "-O", "-c", child, str(root), __file__],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True, text=True, timeout=30, check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "Missing table rejected" in result.stdout
    assert _png_contents(root) == originals
    assert not list(root.rglob("*.mp4"))


def _set_video_path(root: Path, template: str) -> None:
    info_path = root / "meta/info.json"
    info = json.loads(info_path.read_text())
    info["video_path"] = template
    info_path.write_text(json.dumps(info))


def test_missing_table_stops_replay_before_encoding(tmp_path: Path) -> None:
    root = _saved_root(tmp_path)
    table = root / "data/chunk-000/episode_000000.parquet"
    original = _png_contents(root)
    assert len(original) == 4

    with closing(_recorder(root, resume=True)) as recorder:
        table.unlink()
        missing = re.escape(f"Missing dataset media: {table}")
        with pytest.raises(ValueError, match=rf"^{missing}$"):
            recorder.encode_replay_episode_and_cleanup(0)

    assert _png_contents(root) == original
    assert not list(root.rglob("*.mp4"))


@pytest.mark.parametrize("damage", ["truncated", "corrupt_page"])
def test_unreadable_table_keeps_sources(tmp_path: Path, damage: str) -> None:
    root = _saved_root(tmp_path)
    table = root / "data/chunk-000/episode_000000.parquet"
    original = _png_contents(root)
    assert len(original) == 4

    with closing(_recorder(root, resume=True)) as recorder:
        data = bytearray(table.read_bytes())
        if damage == "truncated":
            del data[12:]
            cause = import_module("pyarrow").ArrowInvalid
        else:
            data[4:24] = bytes(20)
            cause = OSError
        table.write_bytes(data)
        unreadable = re.escape(f"Cannot read dataset media {table}:")
        with pytest.raises(ValueError, match=rf"^{unreadable}") as error:
            recorder.encode_replay_episode_and_cleanup(0)
        assert isinstance(error.value.__cause__, cause)

    assert _png_contents(root) == original


@pytest.mark.parametrize(
    "rows,reason",
    [
        (1, r"has 1 rows, expected 2$"),
        (3, r"Video timestamp mismatch for episode 0 camera .*\.rgb[12]$"),
    ],
    ids=["short", "long"],
)
def test_wrong_table_length_keeps_sources(
    tmp_path: Path, rows: int, reason: str
) -> None:
    root = _saved_root(tmp_path)
    relative = Path("data/chunk-000/episode_000000.parquet")
    original = _png_contents(root)
    assert len(original) == 4
    other = tmp_path / "other"
    with closing(_recorder(other, resume=False)) as second:
        _record_frames(second, rows)
        assert second.save_episode()

    with closing(_recorder(root, resume=True)) as recorder:
        (root / relative).write_bytes((other / relative).read_bytes())
        with pytest.raises(ValueError, match=reason) as error:
            recorder.encode_replay_episode_and_cleanup(0)
        assert str(root / relative) in str(error.value)

    assert _png_contents(root) == original


def test_replay_preserves_sources_when_table_lost_before_cleanup(
    tmp_path: Path,
) -> None:
    root = _saved_root(tmp_path)
    table = root / "data/chunk-000/episode_000000.parquet"
    original = _png_contents(root)

    with closing(_recorder(root, resume=True)) as recorder:
        for video in (root / FRONT_VIDEO, root / REAR_VIDEO):
            _write_media(video, 2)

        def lose_table(_index: int) -> None:
            table.unlink()

        missing = re.escape(f"Missing dataset media: {table}")
        with (
            patch.object(
                recorder.dataset,
                "encode_episode_videos",
                side_effect=lose_table,
            ),
            pytest.raises(ValueError, match=rf"{missing}$"),
        ):
            recorder.encode_replay_episode_and_cleanup(0)

    assert _png_contents(root) == original


@pytest.mark.parametrize("replay", [False, True])
@pytest.mark.parametrize("relative", [
    "videos/chunk-000/other/preview.mp4",
    "videos/chunk-000/other/preview.parquet",
    "data/chunk-000/train.parquet.bak",
    "videos/preview.mp4",
])
def test_rejects_extra_live_media(
    tmp_path: Path, relative: str, replay: bool
) -> None:
    root = _saved_root(tmp_path)
    original = _png_contents(root)
    extra = root / relative
    with closing(_recorder(root, resume=True)) as recorder:
        extra.parent.mkdir(parents=True, exist_ok=True)
        extra.write_bytes(b"extra")
        message = "Unexpected dataset media: " + re.escape(str(extra))
        with pytest.raises(ValueError, match=message):
            if replay:
                recorder.encode_replay_episode_and_cleanup(0)
            else:
                recorder.consolidate(run_compute_stats=True)

    assert extra.read_bytes() == b"extra"
    assert _png_contents(root) == original
    if not replay:
        assert len(original) == 4
        assert not (root / FRONT_VIDEO).exists()
        assert not (root / REAR_VIDEO).exists()


def _assert_resume_rejected_before_load(root: Path, match: str) -> None:
    with ExitStack() as cleanup, patch(
        "lerobot.common.datasets.lerobot_dataset.LeRobotDataset"
    ) as loader:
        with pytest.raises(ValueError, match=match):
            cleanup.callback(_recorder(root, resume=True).close)
        loader.assert_not_called()


@pytest.mark.parametrize(
    "template,episodes",
    [
        ("images/{video_key}/episode_{episode_index:06d}/video.mp4", 1),
        ("images/encoded/{video_key}/episode_{episode_index:06d}.mp4", 1),
        (
            "images/{video_key}/episode_{episode_index:06d}/../../../videos/"
            "{video_key}/episode_{episode_index:06d}.mp4",
            1,
        ),
        ("videos/tmp/../{video_key}/episode_{episode_index:06d}.mp4", 1),
        ("videos/episode_{episode_index:06d}.mp4", 1),
        ("videos/{video_key}.mp4", 2),
        ("data/cameras/{video_key}/episode_{episode_index:06d}.mp4", 1),
    ],
)
def test_resume_rejects_unsafe_video_destinations(
    tmp_path: Path, template: str, episodes: int
) -> None:
    root = _saved_root(tmp_path, episodes)
    _set_video_path(root, template)
    original = _png_contents(root)

    _assert_resume_rejected_before_load(root, "video_path")

    assert _png_contents(root) == original
    assert not list(root.rglob("*.mp4"))


def test_replay_accepts_distinct_custom_video_destinations(
    tmp_path: Path,
) -> None:
    root = _saved_root(tmp_path)
    _set_video_path(root, "custom/{video_key}/episode_{episode_index:06d}.mp4")

    with closing(_recorder(root, resume=True)) as recorder:
        recorder.encode_replay_episode_and_cleanup(0)

    front = root / "custom/observation.images.rgb1/episode_000000.mp4"
    rear = root / "custom" / REAR_KEY / "episode_000000.mp4"
    assert set(root.rglob("*.mp4")) == {front, rear}
    assert not front.samefile(rear)
    for path in (front, rear):
        assert path.resolve() == root.resolve() / path.relative_to(root)
    _assert_camera_videos(front, rear)
    assert not list(root.rglob("*.png"))


@pytest.mark.parametrize(
    "name", ["preview.mp4.pending-cleanup", "preview.mp_", "sidecar.parque_"]
)
@pytest.mark.parametrize("kind", ["file", "directory"])
def test_resume_preserves_interrupted_cleanup_media(
    tmp_path: Path, name: str, kind: str
) -> None:
    root = _saved_root(tmp_path)
    artifact = root / REAR_IMAGES / name
    saved = artifact / "sentinel" if kind == "directory" else artifact
    saved.parent.mkdir(exist_ok=True)
    saved.write_bytes(b"recover me")
    original = _png_contents(root)

    with patch(
        "lerobot.common.datasets.lerobot_dataset.LeRobotDataset"
    ) as loader:
        with pytest.raises(ValueError, match=re.escape(name)):
            _recorder(root, resume=True).close()
        loader.assert_not_called()

    assert saved.read_bytes() == b"recover me"
    assert _png_contents(root) == original


def test_deferred_saves_do_not_recheck_earlier_media_paths(
    tmp_path: Path,
) -> None:
    root = tmp_path / "recording"
    with closing(_recorder(root, resume=False)) as recorder:
        meta = recorder.dataset.meta
        with (
            patch.object(
                meta, "get_data_file_path", wraps=meta.get_data_file_path
            ) as data,
            patch.object(
                meta, "get_video_file_path", wraps=meta.get_video_file_path
            ) as video,
        ):
            for _ in range(10):
                _record_frames(recorder)
                assert recorder.save_episode()
            recorder.wait_for_pending_saves()
        assert data.call_count <= 30
        assert video.call_count <= 30
        assert recorder.episode_count == 10


@pytest.mark.parametrize("target", [
    ".parquet", ".mp4", "meta/info.json", "meta/episodes.jsonl", "directory",
])
def test_sync_failure_preserves_pngs(tmp_path: Path, target: str) -> None:
    root = _saved_root(tmp_path)
    original = _png_contents(root)
    real_fsync = os.fsync

    def fail_sync(descriptor: int) -> None:
        path = Path(f"/proc/self/fd/{descriptor}").readlink()
        if (
            (target == "directory" and path.is_dir())
            or (target.startswith("meta/") and path == root / target)
            or path.suffix == target
        ):
            raise OSError(f"cannot flush {path}")
        real_fsync(descriptor)

    with closing(_recorder(root, resume=True)) as recorder:
        for video in (root / FRONT_VIDEO, root / REAR_VIDEO):
            _write_media(video, 2)
        with (
            patch("os.fsync", side_effect=fail_sync),
            pytest.raises(OSError, match="cannot flush"),
        ):
            recorder.encode_replay_episode_and_cleanup(0)

    assert _png_contents(root) == original


def test_replay_cleanup_with_relative_dataset_root(tmp_path: Path) -> None:
    root = _saved_root(tmp_path)
    checkout = Path(__file__).resolve().parents[1]
    child = """
from contextlib import closing
from pathlib import Path
import sys
sys.path[:0] = [str(Path(sys.argv[1]) / "tests"), sys.argv[1]]
from test_resume_camera_frames import _recorder
with closing(_recorder(Path(sys.argv[2]), resume=True)) as recorder:
    recorder.encode_replay_episode_and_cleanup(0)
"""
    subprocess.run(
        [sys.executable, "-B", "-c", child, str(checkout), root.name],
        cwd=root.parent, timeout=30, check=True,
    )
    assert not list(root.rglob("*.png"))
    assert len(list(root.rglob("*.mp4"))) == 2


@pytest.mark.parametrize("scope", ["same_episode", "later_episode"])
def test_resume_preserves_pngs_for_hardlinked_videos(
    tmp_path: Path, scope: str
) -> None:
    root = _saved_root(tmp_path, 2 if scope == "later_episode" else 1)
    first = root / FRONT_VIDEO
    other = root / REAR_VIDEO
    if scope == "later_episode":
        other = first.with_name("episode_000001.mp4")
    _write_media(first, 2)
    other.parent.mkdir(parents=True, exist_ok=True)
    os.link(first, other)
    original_video = first.read_bytes()
    original = _png_contents(root)

    _assert_resume_rejected_before_load(root, "shares a file")

    assert _png_contents(root) == original
    assert os.path.samestat(first.lstat(), other.lstat())
    assert first.read_bytes() == original_video


def test_replay_accepts_integral_float_fps(tmp_path: Path) -> None:
    root = _saved_root(tmp_path)
    info_path = root / "meta/info.json"
    info = json.loads(info_path.read_text())
    info["fps"] = 30.0
    info_path.write_text(json.dumps(info))
    for video in (root / FRONT_VIDEO, root / REAR_VIDEO):
        _write_media(video, 2)

    with closing(_recorder(root, resume=True)) as recorder:
        recorder.encode_replay_episode_and_cleanup(0)

    assert not list(root.rglob("*.png"))
    assert len(list(root.rglob("*.mp4"))) == 2


def test_replay_accepts_video_hardlinked_to_external_backup(
    tmp_path: Path,
) -> None:
    root = _saved_root(tmp_path)
    first = root / FRONT_VIDEO
    second = root / REAR_VIDEO
    _write_media(first, 2)
    _write_media(second, 2)
    backup = tmp_path / "backup.mp4"
    os.link(first, backup)
    original = backup.read_bytes()
    original_rear = second.read_bytes()

    with closing(_recorder(root, resume=True)) as recorder:
        recorder.encode_replay_episode_and_cleanup(0)

    assert os.path.samestat(first.lstat(), backup.lstat())
    assert backup.read_bytes() == original
    assert second.read_bytes() == original_rear
    assert not first.samefile(second)
    assert not list(root.rglob("*.png"))


def test_resume_rejects_unsafe_camera_key(tmp_path: Path) -> None:
    root = _saved_root(tmp_path)
    info_path = root / "meta/info.json"
    info = json.loads(info_path.read_text())
    info["features"][".."] = dict(info["features"]["observation.images.rgb1"])
    info["video_path"] = "episode_{episode_index:06d}/cam-{video_key}.mp4"
    info_path.write_text(json.dumps(info))
    extra = root / "episode_000000"
    extra.mkdir()
    source = root / "images/observation.images.rgb1/episode_000000"
    for frame in source.glob("*.png"):
        (extra / frame.name).write_bytes(frame.read_bytes())
    original = _png_contents(root)

    _assert_resume_rejected_before_load(root, "camera key")

    assert _png_contents(root) == original
    assert not list(root.rglob("*.mp4"))


def test_replay_rejects_late_table_symlink_into_images(tmp_path: Path) -> None:
    root = _saved_root(tmp_path)
    original = _png_contents(root)
    table = root / "data/chunk-000/episode_000000.parquet"
    with closing(_recorder(root, resume=True)) as recorder:
        moved = root / REAR_IMAGES / "episode.parquet"
        table.replace(moved)
        original_table = moved.read_bytes()
        table.symlink_to(moved)
        with pytest.raises(ValueError, match="media path changed"):
            recorder.encode_replay_episode_and_cleanup(0)

    assert moved.is_file()
    assert table.readlink() == moved
    assert moved.read_bytes() == original_table
    assert _png_contents(root) == original


def test_replay_rejects_late_video_symlink(tmp_path: Path) -> None:
    root = _saved_root(tmp_path)
    original = _png_contents(root)
    with closing(_recorder(root, resume=True)) as recorder:
        front = root / FRONT_VIDEO
        rear = root / REAR_VIDEO
        _write_media(front, 2)
        original_video = front.read_bytes()
        rear.parent.mkdir(parents=True, exist_ok=True)
        rear.symlink_to(front)
        with pytest.raises(ValueError, match="symlink"):
            recorder.encode_replay_episode_and_cleanup(0)

    assert rear.readlink() == front
    assert front.read_bytes() == original_video
    assert _png_contents(root) == original


@pytest.mark.parametrize(
    "folder,linked,reason",
    [
        ("images", False, "reserved folder"),
        ("images", True, "reserved folder|symlink"),
        ("custom", True, "symlink"),
    ],
)
def test_resume_rejects_unsafe_video_parent(
    tmp_path: Path, folder: str, linked: bool, reason: str
) -> None:
    root = _saved_root(tmp_path)
    original = _png_contents(root)
    template = (
        folder + "/{video_key}/episode_000000/output/"
        "episode_{episode_index:06d}.mp4"
    )
    _set_video_path(root, template)
    paths: list[str] = []
    for key in ("observation.images.rgb1", REAR_KEY):
        path = root / template.format(video_key=key, episode_index=0)
        paths.append(re.escape(str(path)))
        if linked:
            destination = root / "videos" / key
            destination.mkdir(parents=True)
            path.parent.parent.mkdir(parents=True, exist_ok=True)
            path.parent.symlink_to(destination, target_is_directory=True)
    error = rf"video_path .*({reason}): ({'|'.join(paths)})$"
    _assert_resume_rejected_before_load(root, error)

    assert _png_contents(root) == original
    assert not list(root.rglob("*.mp4"))


@pytest.mark.parametrize("location", ["root", "camera"])
def test_resume_rejects_linked_images_before_quarantine(
    tmp_path: Path, location: str
) -> None:
    root = _saved_root(tmp_path)
    other_parent = tmp_path / "other"
    other_parent.mkdir()
    other = _saved_root(other_parent, count=2)
    original = _png_contents(other)
    assert len(original) == 8
    linked = root / "images"
    other_linked = other / "images"
    if location == "camera":
        linked /= REAR_KEY
        other_linked /= REAR_KEY
    linked.rename(tmp_path / "saved_images")
    linked.symlink_to(other_linked, target_is_directory=True)

    with pytest.raises(ValueError, match="symlink"):
        _recorder(root, resume=True).close()

    assert _png_contents(other) == original
    assert not (root / ".resume_quarantine").exists()


def test_replay_rejects_linked_png_source(tmp_path: Path) -> None:
    root = _saved_root(tmp_path)
    source = root / REAR_IMAGES / "frame_000001.png"
    backup = tmp_path / "backup.png"
    with closing(_recorder(root, resume=True)) as recorder:
        source.replace(backup)
        source.symlink_to(backup)
        images = _png_contents(root)
        with pytest.raises(ValueError, match="camera image"):
            recorder.encode_replay_episode_and_cleanup(0)

    assert backup.is_file()
    assert source.is_symlink()
    assert source.readlink() == backup
    assert _png_contents(root) == images
    assert len(list((root / REAR_IMAGES).glob("*.png"))) == 2


def test_replay_rejects_wrong_episode_table(tmp_path: Path) -> None:
    root = _saved_root(tmp_path, count=2)
    first = root / "data/chunk-000/episode_000000.parquet"
    second = root / "data/chunk-000/episode_000001.parquet"
    first.write_bytes(second.read_bytes())
    original = _png_contents(root)
    assert len(original) == len(set(original.values())) == 8

    with (
        closing(_recorder(root, resume=True)) as recorder,
        pytest.raises(ValueError, match=r"Wrong episode_index for episode 0$"),
    ):
        recorder.encode_replay_episode_and_cleanup(0)

    assert _png_contents(root) == original


def test_replay_allows_in_progress_next_table(tmp_path: Path) -> None:
    root = _saved_root(tmp_path)
    with closing(_recorder(root, resume=True)) as recorder:
        first = root / "data/chunk-000/episode_000000.parquet"
        next_table = root / "data/chunk-000/episode_000001.parquet"
        next_table.write_bytes(first.read_bytes())
        recorder.encode_replay_episode_and_cleanup(0)

    assert next_table.is_file()
    assert not list(root.rglob("*.png"))


@pytest.mark.parametrize("column", ["frame_index", "index"])
def test_replay_rejects_indices_changed_before_resume(
    tmp_path: Path, column: str
) -> None:
    root = _saved_root(tmp_path)
    with _edit_episode_table(root) as columns:
        columns[column] = [0, 0] if column == "frame_index" else [2, 3]
    original = _png_contents(root)

    with (
        closing(_recorder(root, resume=True)) as recorder,
        pytest.raises(ValueError, match=rf"Wrong {column} for episode 0$"),
    ):
        recorder.encode_replay_episode_and_cleanup(0)

    assert _png_contents(root) == original


def test_resume_quarantines_unpublished_next_table(tmp_path: Path) -> None:
    root = _saved_root(tmp_path)
    table = root / "data/chunk-000/episode_000000.parquet"
    orphan = table.with_name("episode_000001.parquet")
    data = table.read_bytes()
    orphan.write_bytes(data)

    with closing(_recorder(root, resume=True)) as recorder:
        assert recorder.episode_count == 1

    moved = root / ".resume_quarantine/data/chunk-000"
    moved /= "episode_000001.parquet.interrupted"
    assert not orphan.exists()
    assert moved.read_bytes() == data
    assert len(list(root.rglob("*.png"))) == 4


def test_resume_rejects_episode_metadata_count_mismatch(
    tmp_path: Path,
) -> None:
    root = _saved_root(tmp_path, count=2)
    episodes = root / "meta/episodes.jsonl"
    first, second = episodes.read_text().splitlines()
    episodes.write_text(first + "\n")
    assert second
    orphan = root / "images" / REAR_KEY / "episode_000002"
    orphan.mkdir()
    source = root / "images" / REAR_KEY / "episode_000001"
    for frame in source.glob("*.png"):
        (orphan / frame.name).write_bytes(frame.read_bytes())
    original_orphan = {
        path.name: path.read_bytes() for path in orphan.glob("*.png")
    }

    with patch(
        "lerobot.common.datasets.lerobot_dataset.LeRobotDataset"
    ) as loader:
        with pytest.raises(ValueError, match=r"episodes\.jsonl"):
            _recorder(root, resume=True).close()
        loader.assert_not_called()

    assert len(list(root.rglob("*.png"))) == 10
    remaining_orphan = {
        path.name: path.read_bytes() for path in orphan.glob("*.png")
    }
    assert remaining_orphan == original_orphan


def test_resume_rejects_underreported_count_without_moves(
    tmp_path: Path,
) -> None:
    root = _saved_root(tmp_path, count=2)
    info_path = root / "meta/info.json"
    info = json.loads(info_path.read_text())
    info["total_episodes"] = 1
    info_path.write_text(json.dumps(info))
    table = root / "data/chunk-000/episode_000001.parquet"
    table_bytes = table.read_bytes()
    original = _png_contents(root)

    with pytest.raises(ValueError, match=r"episodes\.jsonl"):
        _recorder(root, resume=True).close()

    assert _png_contents(root) == original
    assert table.read_bytes() == table_bytes


def test_resume_rejects_zero_count_with_episode_entry(tmp_path: Path) -> None:
    root = _saved_root(tmp_path)
    info_path = root / "meta/info.json"
    info = json.loads(info_path.read_text())
    info["total_episodes"] = 0
    info_path.write_text(json.dumps(info))
    original = _png_contents(root)

    with pytest.raises(ValueError, match=r"episodes\.jsonl"):
        _recorder(root, resume=True).close()

    assert _png_contents(root) == original
    assert (root / "meta/episodes.jsonl").is_file()


def test_cleanup_blocks_concurrent_metadata_save(tmp_path: Path) -> None:
    root = _saved_root(tmp_path)
    child = """
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from unittest.mock import patch
import shutil
import sys
import threading
sys.path.insert(0, sys.argv[2])
from test_resume_camera_frames import _recorder, _record_frames
from lerobot.common.datasets.lerobot_dataset import LeRobotDatasetMetadata
root = Path(sys.argv[1])
deleting = threading.Event()
save_ready = threading.Event()
writer_entered = threading.Event()
release = threading.Event()
real_rmtree = shutil.rmtree

def pause_delete(path: Path) -> None:
    if path.is_relative_to(root / "images"):
        deleting.set()
        assert release.wait(12)
    real_rmtree(path)

with closing(_recorder(root, resume=True)) as recorder:
    real_save = recorder.dataset.save_episode
    real_validate = recorder._validate_media_paths
    def record_save(task: str, encode_videos: bool) -> None:
        writer_entered.set()
        real_save(task=task, encode_videos=encode_videos)
    def record_validation(meta: LeRobotDatasetMetadata, count: int) -> None:
        real_validate(meta, count)
        if deleting.is_set():
            save_ready.set()
    with (patch("shutil.rmtree", side_effect=pause_delete),
          patch.object(
              recorder.dataset, "save_episode", side_effect=record_save
          ),
          patch.object(
              recorder, "_validate_media_paths", side_effect=record_validation
          ),
          ThreadPoolExecutor(max_workers=1) as worker):
        cleanup = worker.submit(recorder.encode_replay_episode_and_cleanup, 0)
        try:
            assert deleting.wait(12)
            _record_frames(recorder)
            assert recorder.save_episode()
            assert save_ready.wait(10)
            assert not writer_entered.wait(0.5)
        finally:
            release.set()
        cleanup.result(timeout=12)
        recorder.wait_for_pending_saves()
        assert writer_entered.is_set()
print("writer waited for cleanup")
"""
    tests = Path(__file__).parent
    result = subprocess.run(
        [sys.executable, "-B", "-c", child, str(root), str(tests)],
        cwd=tests.resolve().parent,
        capture_output=True, text=True, timeout=45, check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "writer waited for cleanup" in result.stdout


def test_replay_rejects_changed_episode_metadata(tmp_path: Path) -> None:
    root = _saved_root(tmp_path)
    original = _png_contents(root)
    with closing(_recorder(root, resume=True)) as recorder:
        info_path = root / "meta/info.json"
        info = json.loads(info_path.read_text())
        info["total_episodes"] = 2
        info_path.write_text(json.dumps(info))
        with pytest.raises(ValueError, match=r"info.json|episodes.jsonl"):
            recorder.encode_replay_episode_and_cleanup(0)

    assert _png_contents(root) == original


def test_replay_rejects_late_video_parent_link_before_write(
    tmp_path: Path,
) -> None:
    root = _saved_root(tmp_path)
    original = _png_contents(root)
    with closing(_recorder(root, resume=True)) as recorder:
        outside = tmp_path / "outside-videos"
        outside.mkdir()
        parent = (root / FRONT_VIDEO).parent
        parent.parent.mkdir(parents=True, exist_ok=True)
        parent.symlink_to(outside, target_is_directory=True)
        error = rf"symlink: {re.escape(str(root / FRONT_VIDEO))}"
        with pytest.raises(ValueError, match=error):
            recorder.encode_replay_episode_and_cleanup(0)

    assert parent.readlink() == outside
    assert not list(outside.iterdir())
    assert _png_contents(root) == original


def test_save_rejects_late_table_link_before_write(tmp_path: Path) -> None:
    root = _saved_root(tmp_path)
    previous = _png_contents(root)
    outside = tmp_path / "outside.parquet"
    outside.write_bytes(b"keep")

    with closing(_recorder(root, resume=True)) as recorder:
        table = root / "data/chunk-000/episode_000001.parquet"
        table.symlink_to(outside)
        _record_frames(recorder)
        error = rf"symlink: {re.escape(str(table))}"
        with pytest.raises(ValueError, match=error):
            assert recorder.save_episode()
            recorder.wait_for_pending_saves()

    _assert_pngs_preserved(previous)
    assert table.readlink() == outside
    assert outside.read_bytes() == b"keep"


def test_resume_preserves_committed_numeric_video_name(tmp_path: Path) -> None:
    root = _saved_root(tmp_path)
    info_path = root / "meta/info.json"
    info = json.loads(info_path.read_text())
    info["video_path"] = (
        "videos/chunk-{episode_chunk:03d}/{video_key}/"
        "episode_1{episode_index:06d}.mp4"
    )
    info_path.write_text(json.dumps(info))
    videos: dict[Path, bytes] = {}
    for key, mode in (("observation.images.rgb1", "mp41"), (REAR_KEY, "none")):
        video = root / "videos/chunk-000" / key / "episode_1000000.mp4"
        _write_media(video, 2, mode)
        videos[video] = video.read_bytes()

    with closing(_recorder(root, resume=True)) as recorder:
        assert recorder.episode_count == 1

    for video, original in videos.items():
        assert video.read_bytes() == original
    assert not list((root / ".resume_quarantine").rglob("*.mp4*"))


def test_resume_rejects_hardlinks_without_source_images(
    tmp_path: Path,
) -> None:
    root = _saved_root(tmp_path)
    front, rear = root / FRONT_VIDEO, root / REAR_VIDEO
    _write_media(front, 2)
    _write_media(rear, 2)
    with closing(_recorder(root, resume=True)) as recorder:
        recorder.encode_replay_episode_and_cleanup(0)
    assert not list(root.rglob("*.png"))
    rear.unlink()
    os.link(front, rear)
    original = front.read_bytes()

    with pytest.raises(ValueError, match="shares a file"):
        _recorder(root, resume=True).close()

    assert front.samefile(rear)
    assert front.read_bytes() == original
    assert not list((root / ".resume_quarantine").rglob("*.mp4*"))


def test_replay_detects_alias_added_after_video_index(tmp_path: Path) -> None:
    root = _saved_root(tmp_path, count=2)
    front0 = root / FRONT_VIDEO
    rear1 = (root / REAR_VIDEO).with_name("episode_000001.mp4")
    videos: dict[Path, bytes] = {}
    for key in ("observation.images.rgb1", REAR_KEY):
        for index in (0, 1):
            path = root / "videos/chunk-000" / key / f"episode_{index:06d}.mp4"
            _write_media(path, 2)
            videos[path] = path.read_bytes()
    original = {
        path: path.read_bytes()
        for path in (root / "images").rglob("episode_000000/*.png")
    }
    assert len(original) == 4
    with closing(_recorder(root, resume=True)) as recorder:
        recorder.encode_replay_episode_and_cleanup(1)
        assert _png_contents(root) == original
        assert {p: p.read_bytes() for p in videos} == videos
        rear1.unlink()
        os.link(front0, rear1)
        videos[rear1] = videos[front0]
        with pytest.raises(ValueError, match="shares a file"):
            recorder.encode_replay_episode_and_cleanup(0)

    assert _png_contents(root) == original
    assert os.path.samestat(rear1.lstat(), front0.lstat())
    assert {p: p.read_bytes() for p in videos} == videos


@pytest.mark.parametrize("directory", [False, True])
def test_other_table_required(tmp_path: Path, directory: bool) -> None:
    root = _saved_root(tmp_path, count=2)
    original = _png_contents(root)
    with closing(_recorder(root, resume=True)) as recorder:
        other = root / "data/chunk-000/episode_000001.parquet"
        other.unlink()
        if directory:
            other.mkdir()
            for video in (root / FRONT_VIDEO, root / REAR_VIDEO):
                _write_media(video, 2)
        error = "not a regular file" if directory else "Missing dataset media"
        message = f"{error}: {re.escape(str(other))}"
        with pytest.raises(ValueError, match=message):
            recorder.encode_replay_episode_and_cleanup(0)

    assert _png_contents(root) == original


def test_resume_rejects_wrong_total_frames(tmp_path: Path) -> None:
    root = _saved_root(tmp_path)
    info_path = root / "meta/info.json"
    info = json.loads(info_path.read_text())
    info["total_frames"] = 1
    info_path.write_text(json.dumps(info))

    with pytest.raises(ValueError, match="total_frames"):
        _recorder(root, resume=True).close()
    assert len(list(root.rglob("*.png"))) == 4


@pytest.mark.parametrize("kind", ["table", "video"])
def test_replay_rejects_other_episode_media_link(
    tmp_path: Path, kind: str
) -> None:
    root = _saved_root(tmp_path, count=2)
    original = _png_contents(root)
    assert len(original) == 8
    with closing(_recorder(root, resume=True)) as recorder:
        if kind == "table":
            media = root / "data/chunk-000/episode_000001.parquet"
            outside = tmp_path / "outside.parquet"
            media.replace(outside)
        else:
            media = (root / REAR_VIDEO).with_name("episode_000001.mp4")
            outside = tmp_path / "outside.mp4"
            _write_media(outside, 2)
            media.parent.mkdir(parents=True, exist_ok=True)
        original_media = outside.read_bytes()
        media.symlink_to(outside)
        reason = "media path changed through a symlink"
        error = rf"{reason}: {re.escape(str(media))}"
        with pytest.raises(ValueError, match=error):
            recorder.encode_replay_episode_and_cleanup(0)

    assert _png_contents(root) == original
    assert outside.is_file()
    assert media.readlink() == outside
    assert outside.read_bytes() == original_media


@pytest.mark.parametrize(
    "metadata_name",
    ["stats.json", "embodiment.json", "modality.json", "metadata.json"],
)
def test_consolidation_keeps_video_and_sources_when_metadata_is_linked(
    tmp_path: Path, metadata_name: str
) -> None:
    root = _saved_root(tmp_path)
    original_pngs = _png_contents(root)
    with closing(_recorder(root, resume=True)) as recorder:
        videos = (root / FRONT_VIDEO, root / REAR_VIDEO)
        for video in videos:
            _write_media(video, 2)
        originals = {path: path.read_bytes() for path in videos}
        metadata = root / "meta" / metadata_name
        metadata.symlink_to(root / FRONT_VIDEO)
        error = rf"symlink: {re.escape(str(metadata))}"
        with pytest.raises(ValueError, match=error):
            recorder.consolidate(run_compute_stats=True)

    assert metadata.readlink() == root / FRONT_VIDEO
    assert {path: path.read_bytes() for path in videos} == originals
    assert _png_contents(root) == original_pngs


@pytest.mark.parametrize("mode", ["generation", "replay"])
def test_new_frame_link_cannot_redirect_image_write(
    tmp_path: Path, mode: str
) -> None:
    root = _saved_root(tmp_path)
    previous = _png_contents(root)
    outside = tmp_path / "outside.png"
    outside.write_bytes(b"preserve this file")
    with closing(_recorder(root, resume=True)) as recorder:
        frame = root / "images" / REAR_KEY / "episode_000001/frame_000000.png"
        frame.parent.mkdir(parents=True)
        frame.symlink_to(outside)
        _record_frames(recorder)
        error = rf"symlink: {re.escape(str(frame))}"
        with pytest.raises(ValueError, match=error):
            if mode == "replay":
                recorder.save_streamed_replay_episode()
            else:
                assert recorder.save_episode()
                recorder.wait_for_pending_saves()

    _assert_pngs_preserved(previous)
    assert frame.readlink() == outside
    assert outside.read_bytes() == b"preserve this file"


@pytest.mark.parametrize("column", ["timestamp", "task_index"])
def test_replay_rejects_values_changed_after_resume(
    tmp_path: Path, column: str
) -> None:
    root = _saved_root(tmp_path)
    original = _png_contents(root)
    with closing(_recorder(root, resume=True)) as recorder:
        with _edit_episode_table(root) as columns:
            if column == "timestamp":
                columns[column] = [time_s + 1 for time_s in columns[column]]
            else:
                columns[column] = [999] * len(columns[column])
        for video in (root / FRONT_VIDEO, root / REAR_VIDEO):
            _write_media(video, 2)
        with pytest.raises(
            ValueError, match=rf"Wrong {column} for episode 0$"
        ):
            recorder.encode_replay_episode_and_cleanup(0)

    assert _png_contents(root) == original


def test_replay_keeps_sources_when_task_mapping_is_empty(
    tmp_path: Path
) -> None:
    root = _saved_root(tmp_path)
    original = _png_contents(root)
    with closing(_recorder(root, resume=True)) as recorder:
        (root / "meta/tasks.jsonl").write_bytes(b"")
        for video in (root / FRONT_VIDEO, root / REAR_VIDEO):
            _write_media(video, 2)
        with pytest.raises(
            ValueError, match=r"tasks\.jsonl does not match loaded tasks$"
        ):
            recorder.encode_replay_episode_and_cleanup(0)

    assert _png_contents(root) == original


def test_resume_rejects_uppercase_video_suffix(tmp_path: Path) -> None:
    root = _saved_root(tmp_path)
    info_path = root / "meta/info.json"
    info = json.loads(info_path.read_text())
    info["video_path"] = info["video_path"].replace(".mp4", ".MP4")
    info_path.write_text(json.dumps(info))
    original = _png_contents(root)

    with pytest.raises(ValueError, match="video_path"):
        _recorder(root, resume=True).close()

    assert _png_contents(root) == original


@pytest.mark.parametrize("timing", ["resume", "save"])
def test_linked_info_cannot_redirect_metadata_write(
    tmp_path: Path, timing: str
) -> None:
    root = _saved_root(tmp_path)
    previous = _png_contents(root)
    info = root / "meta/info.json"
    outside = tmp_path / "outside-info.json"
    original = info.read_bytes()
    error = rf"symlink: {re.escape(str(info))}"
    if timing == "resume":
        info.replace(outside)
        info.symlink_to(outside)
        _assert_resume_rejected_before_load(root, error)
    else:
        with closing(_recorder(root, resume=True)) as recorder:
            info.replace(outside)
            info.symlink_to(outside)
            _record_frames(recorder)
            with pytest.raises(ValueError, match=error):
                assert recorder.save_episode()
                recorder.wait_for_pending_saves()

    _assert_pngs_preserved(previous)
    assert info.readlink() == outside
    assert outside.read_bytes() == original


def test_changed_video_blocks_consolidation(tmp_path: Path) -> None:
    root = _saved_root(tmp_path)
    original = _png_contents(root)
    with closing(_recorder(root, resume=True)) as recorder:
        real_consolidate = recorder.dataset.consolidate

        def corrupt_video(**options: bool) -> None:
            real_consolidate(**options)
            (root / FRONT_VIDEO).write_bytes(b"video changed")

        with (
            patch.object(recorder.dataset, "consolidate", corrupt_video),
            pytest.raises(ValueError, match=r"video changed|invalid video"),
        ):
            recorder.consolidate(run_compute_stats=True)

    assert _png_contents(root) == original


@pytest.mark.parametrize("kind", ["image", "table", "hardlink"])
def test_new_episode_does_not_overwrite_existing_media(
    tmp_path: Path, kind: str
) -> None:
    root = _saved_root(tmp_path)
    previous = _png_contents(root)
    first = root / "data/chunk-000/episode_000000.parquet"
    original = first.read_bytes()
    if kind == "image":
        target = root / "images" / REAR_KEY / "episode_000001/frame_000000.png"
    else:
        target = first.with_name("episode_000001.parquet")
    with closing(_recorder(root, resume=True)) as recorder:
        target.parent.mkdir(parents=True, exist_ok=True)
        if kind == "hardlink":
            os.link(first, target)
        else:
            target.write_bytes(b"unpublished data")
        _record_frames(recorder)
        error = rf"already exists: {re.escape(str(target))}"
        with pytest.raises(ValueError, match=error):
            assert recorder.save_episode()
            recorder.wait_for_pending_saves()

    _assert_pngs_preserved(previous)
    assert first.read_bytes() == original
    if kind == "hardlink":
        assert os.path.samestat(first.lstat(), target.lstat())
    else:
        assert target.read_bytes() == b"unpublished data"


@pytest.mark.parametrize("column", ["action", "observation.state"])
@pytest.mark.parametrize("timing", ["resume", "cleanup"])
def test_missing_declared_table_column_keeps_sources(
    tmp_path: Path, column: str, timing: str
) -> None:
    root = _saved_root(tmp_path)
    original = _png_contents(root)

    def drop_column() -> None:
        with _edit_episode_table(root) as columns:
            del columns[column]

    schema_error = rf"Invalid schema .*expected column {re.escape(column)}\b"
    if timing == "resume":
        drop_column()
        with pytest.raises(ValueError, match=schema_error):
            _recorder(root, resume=True).close()
    else:
        with closing(_recorder(root, resume=True)) as recorder:
            drop_column()
            for video in (root / FRONT_VIDEO, root / REAR_VIDEO):
                _write_media(video, 2)
            with pytest.raises(ValueError, match=schema_error):
                recorder.encode_replay_episode_and_cleanup(0)

    assert _png_contents(root) == original


@pytest.mark.parametrize(
    "offsets_us,front,rear,error",
    [
        ((51, -50), "none", "none", "Wrong timestamp spacing for episode 0"),
        ((50, 101, 50), "rounded", "rounded", "Wrong timestamp for episode 0"),
        ((-84,) * 3, "rounded", "none", r"Video timestamp mismatch .*\.rgb1"),
        ((-84,) * 3, "none", "rounded", r"Video timestamp mismatch .*\.rgb2"),
        (
            (-84,) * 3, "rounded", "rounded",
            r"Video timestamp mismatch .*\.rgb[12]",
        ),
        ((-99, 0, -99), "none", "none", None),
    ],
    ids=["spacing", "absolute", "front", "rear", "both", "valid"],
)
def test_replay_cleanup_requires_valid_timing(
    tmp_path: Path,
    offsets_us: tuple[int, ...],
    front: str,
    rear: str,
    error: str | None,
) -> None:
    root = tmp_path / "recording"
    frames = len(offsets_us)
    with closing(_recorder(root, resume=False)) as recorder:
        _record_frames(recorder, frames)
        assert recorder.save_episode()
    original = _png_contents(root)
    assert len(original) == len(set(original.values())) == 2 * frames
    with closing(_recorder(root, resume=True)) as recorder:
        with _edit_episode_table(root) as columns:
            times_s = columns["timestamp"]
            columns["timestamp"] = [
                time_s + offset_us / 1_000_000
                for time_s, offset_us in zip(times_s, offsets_us, strict=True)
            ]
        _write_media(root / FRONT_VIDEO, frames, front)
        _write_media(root / REAR_VIDEO, frames, rear)
        if error is None:
            recorder.encode_replay_episode_and_cleanup(0)
            assert not list(root.rglob("*.png"))
            return

        with pytest.raises(ValueError, match=rf"{error}$"):
            recorder.encode_replay_episode_and_cleanup(0)

    assert _png_contents(root) == original


@pytest.mark.parametrize(
    "template", [
        "data/episode_{episode_index:06d}.parquet",
        "data/a/b/episode_{episode_index:06d}.parquet",
        "images/observation.images.rgb1/"
        "episode_{episode_index:06d}/episode.parquet",
    ],
)
def test_resume_rejects_table_layout_stats_cannot_read(
    tmp_path: Path, template: str
) -> None:
    root = _saved_root(tmp_path)
    info_path = root / "meta/info.json"
    info = json.loads(info_path.read_text())
    info["data_path"] = template
    info_path.write_text(json.dumps(info))
    table = root / "data/chunk-000/episode_000000.parquet"
    moved = root / template.format(episode_index=0)
    moved.parent.mkdir(parents=True, exist_ok=True)
    table.rename(moved)
    saved_table = moved.read_bytes()
    original = _png_contents(root)

    _assert_resume_rejected_before_load(root, "data_path")

    assert _png_contents(root) == original
    assert moved.is_file()
    assert moved.read_bytes() == saved_table
    assert not list(root.rglob("*.mp4"))


@pytest.mark.parametrize("encode_videos", [False, True])
def test_unsaved_episode_rejects_existing_video(
    tmp_path: Path, encode_videos: bool
) -> None:
    root = _saved_root(tmp_path)
    future = (root / REAR_VIDEO).with_name("episode_000001.mp4")
    previous = _png_contents(root)
    expected: dict[Path, tuple[int, int, int]] = {}
    with closing(_recorder(root, resume=True)) as recorder:
        _write_media(future, 2)
        original = future.read_bytes()
        recorder.start_recording()
        row = torch.arange(14, dtype=torch.float32).unsqueeze(0)
        for index in range(2):
            obs = {
                "left_arm_joint_pos": row[:, :7],
                "right_arm_joint_pos": row[:, 7:],
            }
            for camera in (1, 2):
                color = (camera * 60, 20 + index * 40, 180)
                pixel = torch.tensor(color, dtype=torch.uint8)
                obs[f"rgb{camera}_camera_rgb"] = pixel.expand(1, 12, 16, 3)
                folder = root / "images" / f"observation.images.rgb{camera}"
                path = folder / "episode_000001" / f"frame_{index:06d}.png"
                expected[path] = color
            recorder.record_frame(obs, row)
        error = rf"already exists: {re.escape(str(future))}"
        with pytest.raises(ValueError, match=error):
            assert recorder.save_episode(encode_videos=encode_videos)
            recorder.wait_for_pending_saves()

    assert future.read_bytes() == original
    images = _png_contents(root)
    assert previous.items() <= images.items()
    assert images.keys() - previous.keys() == expected.keys()
    for path, color in expected.items():
        assert images[path].startswith(b"\x89PNG\r\n\x1a\n")
        with av.open(str(path)) as image:
            (frame,) = image.decode(video=0)
            assert frame.format.name == "rgb24"
            assert (frame.width, frame.height) == (16, 12)
            assert frame.to_ndarray().tobytes() == bytes(color) * (16 * 12)


def test_deferred_episode_rejects_video_added_after_save(
    tmp_path: Path,
) -> None:
    root = _saved_root(tmp_path)
    future = (root / REAR_VIDEO).with_name("episode_000001.mp4")
    with closing(_recorder(root, resume=True)) as recorder:
        _record_frames(recorder)
        assert recorder.save_episode()
        recorder.wait_for_pending_saves()
        images = _png_contents(root)
        assert len(images) == 8
        _write_media(future, 2)
        original_video = future.read_bytes()
        with pytest.raises(ValueError, match="already exists"):
            recorder.consolidate(run_compute_stats=True)

    assert future.read_bytes() == original_video
    assert _png_contents(root) == images


def _validate_saved_replay(root: Path) -> None:
    source = Mock()
    actions = torch.arange(14, dtype=torch.float32).repeat(2, 1)
    source.load_episode.return_value.data = {"actions": actions, "obs": {}}
    validate_replay_prefix(root, source, ["demo_0"], [0], 1, 0, 0)


@pytest.mark.parametrize("link", [os.symlink, os.link])
@pytest.mark.parametrize("operation", ["repair", "create", "resume", "append"])
def test_manifest_preserves_linked_video(
    tmp_path: Path, link: Callable[[Path, Path], None], operation: str
) -> None:
    root = _saved_root(tmp_path)
    with closing(_recorder(root, resume=True)) as recorder:
        recorder.encode_replay_episode_and_cleanup(0)
    front = root / FRONT_VIDEO
    original = front.read_bytes()
    manifest = root / "meta/replay_sources.jsonl"
    if operation == "repair":
        link(front, root / "meta/replay_sources.jsonl.tmp")
        _validate_saved_replay(root)
        assert json.loads(manifest.read_text())["source_episode_id"] == 0
    else:
        link(front, manifest)
        error = r"linked|private regular file"
        with pytest.raises(ValueError, match=error):
            _validate_saved_replay(root)
        env = Mock(num_envs=2)
        env.lerobot_recorder.episode_count = int(operation != "create")
        ids = [0] if operation == "append" else []
        with pytest.raises(ValueError, match=error):
            replay_state_batches(
                env, Mock(), Mock(), [], ids, [], Mock(),
                manifest_path=manifest,
            )
    assert front.read_bytes() == original


@pytest.mark.parametrize("column", ["action", "observation.state"])
@pytest.mark.parametrize(
    "bad,reason",
    [
        (None, "Null"),
        (float("nan"), "Nonfinite"),
        (float("inf"), "Nonfinite"),
        (float("-inf"), "Nonfinite"),
    ],
)
def test_invalid_saved_vector_keeps_camera_sources(
    tmp_path: Path, column: str, bad: float | None, reason: str
) -> None:
    root = _saved_root(tmp_path)
    original = _png_contents(root)
    with closing(_recorder(root, resume=True)) as recorder:
        with _edit_episode_table(root) as columns:
            columns[column][0][0] = bad
        if bad is None:
            parquet = import_module("pyarrow.parquet")
            path = root / "data/chunk-000/episode_000000.parquet"
            with parquet.ParquetFile(path) as source:
                vector = source.read(columns=[column])[column].combine_chunks()
            assert vector.null_count == 0
            assert vector.values.null_count == 1
        for video in (root / FRONT_VIDEO, root / REAR_VIDEO):
            _write_media(video, 2)
        with pytest.raises(
            ValueError, match=rf"{reason} value in {re.escape(column)}\b"
        ):
            recorder.encode_replay_episode_and_cleanup(0)

    assert _png_contents(root) == original


def test_inline_save_uses_configured_ffmpeg(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "recording"
    tool_dir = find_working_video_tools()
    with closing(_recorder(root, resume=False)) as recorder:
        _record_frames(recorder)
        with monkeypatch.context() as patch:
            patch.setenv("PATH", "")
            patch.setenv("SIMSCALE_FFMPEG_DIR", str(tool_dir))
            assert recorder.save_episode(encode_videos=True)
            recorder.wait_for_pending_saves()
            assert os.environ["PATH"] == ""
        assert (root / FRONT_VIDEO).is_file()
        assert (root / REAR_VIDEO).is_file()


@pytest.mark.parametrize("kind", ["image", "video"])
def test_fifo_rejected_before_encoding(tmp_path: Path, kind: str) -> None:
    context = get_context("spawn")
    process = context.Process(target=_check_fifo, args=(tmp_path, kind))
    process.start()
    process.join(timeout=30)
    if process.is_alive():
        process.kill()
        process.join()
        pytest.fail(f"Blocked on {kind} FIFO")
    assert process.exitcode == 0


def _check_fifo(tmp_path: Path, kind: str) -> None:
    root = _saved_root(tmp_path)
    with closing(_recorder(root, resume=True)) as recorder:
        if kind == "image":
            path = root / REAR_IMAGES / "frame_000001.png"
            path.unlink()
            error = "Expected a regular file"
        else:
            path = root / REAR_VIDEO
            error = "must be a regular file"
            path.parent.mkdir(parents=True, exist_ok=True)
        images = _png_contents(root)
        os.mkfifo(path)

        with (
            patch.object(
                recorder.dataset, "encode_episode_videos",
                side_effect=AssertionError("encoder reached FIFO"),
            ),
            pytest.raises(ValueError, match=error),
        ):
            recorder.encode_replay_episode_and_cleanup(0)

    assert path.is_fifo()
    assert not any(p != path for p in root.rglob("*.mp4"))
    assert {p for p in root.rglob("*.png") if p != path} == images.keys()
    assert {p: p.read_bytes() for p in images} == images


def test_video_tool_context_restores_path_after_concurrent_calls(
    monkeypatch: pytest.MonkeyPatch
) -> None:
    original_path = "/usr/bin:/bin"
    monkeypatch.setenv("PATH", original_path)
    first_entered = Event()
    second_attempted = Event()
    second_entered = Event()
    release_first = Event()
    release_second = Event()
    monkeypatch.setattr(
        "simscale.utils.video_tools.find_working_video_tools",
        lambda: Path("/usr/bin"),
    )

    def first() -> None:
        with working_video_tools_on_path():
            first_entered.set()
            assert release_first.wait(5)

    def second() -> None:
        assert first_entered.wait(5)
        second_attempted.set()
        with working_video_tools_on_path():
            second_entered.set()
            assert release_second.wait(5)

    with ThreadPoolExecutor(max_workers=2) as pool:
        first_call = pool.submit(first)
        second_call = pool.submit(second)
        assert first_entered.wait(5)
        assert second_attempted.wait(5)
        second_entered.wait(0.2)
        release_first.set()
        first_call.result(timeout=5)
        assert second_entered.wait(5)
        release_second.set()
        second_call.result(timeout=5)

    assert os.environ["PATH"] == original_path


def test_episode_tables_must_sort_in_episode_order(tmp_path: Path) -> None:
    root = _saved_root(tmp_path, 10)
    info_path = root / "meta/info.json"
    info = json.loads(info_path.read_text())
    info["data_path"] = (
        "data/chunk-{episode_chunk:03d}/episode_{episode_index}.parquet"
    )
    info_path.write_text(json.dumps(info))
    for index in range(10):
        source = root / f"data/chunk-000/episode_{index:06d}.parquet"
        source.rename(root / f"data/chunk-000/episode_{index}.parquet")
    original = _png_contents(root)

    with pytest.raises(ValueError, match="episode 10 breaks episode order"):
        _recorder(root, resume=True).close()

    assert _png_contents(root) == original


@pytest.mark.parametrize("replay", [False, True])
def test_preserve_replaced_folder(tmp_path: Path, replay: bool) -> None:
    root = _saved_root(tmp_path)
    images = root / REAR_IMAGES
    with closing(_recorder(root, resume=True)) as rec:
        encode = _bind_video_encoder(rec.dataset)

        def swap(index: int) -> object:
            result = encode(index)
            if not (tmp_path / "original").exists():
                images.rename(tmp_path / "original")
                images.mkdir()
            return result

        with (
            patch.object(rec.dataset, "encode_episode_videos", swap),
            pytest.raises(ValueError, match="image directory changed"),
        ):
            if replay:
                rec.encode_replay_episode_and_cleanup(0)
            else:
                rec.consolidate()
    assert images.is_dir()
    assert len(_png_contents(tmp_path)) == 4


@pytest.mark.parametrize("failure", ["flush", "late_change"])
def test_stats_failure_keeps_pngs(tmp_path: Path, failure: str) -> None:
    root = _saved_root(tmp_path, 2)
    original = _png_contents(root)
    stats = root / "meta/stats.json"
    real_fsync = os.fsync

    def fail_flush(descriptor: int) -> None:
        path = Path(f"/proc/self/fd/{descriptor}").readlink()
        if failure == "flush" and path == stats:
            raise OSError("stats flush failed")
        real_fsync(descriptor)
        if failure == "late_change" and path == stats.parent:
            stats.write_text("{}")

    error = OSError if failure == "flush" else ValueError
    with (
        closing(_recorder(root, resume=True)) as recorder,
        patch("os.fsync", side_effect=fail_flush),
        pytest.raises(error, match="stats"),
    ):
        recorder.consolidate(run_compute_stats=True)
    assert _png_contents(root) == original


def _record_nonfinite_vector(recorder: Recorder, key: str, bad: float) -> None:
    recorder.start_recording()
    row = torch.arange(14, dtype=torch.float32).unsqueeze(0)
    pixels = torch.zeros((1, 12, 16, 3), dtype=torch.uint8)
    observation = {
        "rgb1_camera_rgb": pixels,
        "rgb2_camera_rgb": pixels,
        "left_arm_joint_pos": row[:, :7],
        "right_arm_joint_pos": row[:, 7:],
    }
    action = row.clone()
    if key == "action":
        action[0, 0] = bad
    else:
        observation["left_arm_joint_pos"][0, 0] = bad
    recorder.record_frame(observation, action)


@pytest.mark.parametrize("mode", ["generation", "replay"])
@pytest.mark.parametrize("key", ["action", "observation.state"])
@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_nonfinite_vector_is_not_published(
    tmp_path: Path, mode: str, key: str, bad: float
) -> None:
    root = tmp_path / "recording"
    with closing(_recorder(root, resume=False)) as recorder:
        _record_nonfinite_vector(recorder, key, bad)
        with pytest.raises(
            ValueError, match=rf"Nonfinite value in {re.escape(key)}\b"
        ):
            if mode == "replay":
                recorder.save_streamed_replay_episode()
            else:
                assert recorder.save_episode()
                recorder.wait_for_pending_saves()

    assert not (root / "meta/episodes.jsonl").exists()
    assert not list(root.rglob("*.parquet"))


@pytest.mark.parametrize("change", ["truncate", "replace"])
def test_table_changed_during_sync_keeps_camera_sources(
    tmp_path: Path, change: str
) -> None:
    root = _saved_root(tmp_path)
    original = _png_contents(root)
    table = root / "data/chunk-000/episode_000000.parquet"
    with closing(_recorder(root, resume=True)) as recorder:
        for video in (root / FRONT_VIDEO, root / REAR_VIDEO):
            _write_media(video, 2)
        real_fsync = os.fsync
        changed = False

        def alter_after_table_sync(descriptor: int) -> None:
            nonlocal changed
            real_fsync(descriptor)
            opened = Path(f"/proc/self/fd/{descriptor}").readlink()
            if not changed and opened == table:
                changed = True
                if change == "truncate":
                    table.write_bytes(table.read_bytes()[:12])
                else:
                    replacement = table.with_name("replacement.tmp")
                    replacement.write_bytes(table.read_bytes())
                    replacement.replace(table)

        changed_table = re.escape(
            f"Episode table changed after validation: {table}"
        )
        with (
            patch("os.fsync", side_effect=alter_after_table_sync),
            pytest.raises(ValueError, match=rf"{changed_table}$"),
        ):
            recorder.encode_replay_episode_and_cleanup(0)
        assert changed

    assert _png_contents(root) == original


def test_video_fifo_added_during_sync_does_not_block(tmp_path: Path) -> None:
    root = _saved_root(tmp_path)
    original = _png_contents(root)
    front = root / FRONT_VIDEO
    info = root / "meta/info.json"
    with closing(_recorder(root, resume=True)) as recorder:
        for video in (front, root / REAR_VIDEO):
            _write_media(video, 2)
        real_fsync = os.fsync

        def replace_after_metadata_sync(descriptor: int) -> None:
            real_fsync(descriptor)
            opened = Path(f"/proc/self/fd/{descriptor}").readlink()
            if opened == info and not front.is_fifo():
                front.unlink()
                os.mkfifo(front)

        def timed_out(_signum: int, _frame: object) -> None:
            raise TimeoutError("blocked opening video FIFO")

        previous = signal.signal(signal.SIGALRM, timed_out)
        signal.alarm(3)
        try:
            with (
                patch("os.fsync", side_effect=replace_after_metadata_sync),
                pytest.raises(
                    (OSError, ValueError), match=r"regular|changed|media"
                ),
            ):
                recorder.encode_replay_episode_and_cleanup(0)
        finally:
            signal.alarm(0)
            signal.signal(signal.SIGALRM, previous)
        assert front.is_fifo()

    assert _png_contents(root) == original


def test_consolidation_checks_all_tables_before_cleanup(
    tmp_path: Path,
) -> None:
    root = _saved_root(tmp_path, 2)
    original = _png_contents(root)
    tables = sorted((root / "data").rglob("*.parquet"))
    with closing(_recorder(root, resume=True)) as recorder:
        tables[1].write_bytes(tables[0].read_bytes())
        with pytest.raises(ValueError, match="episode_index"):
            recorder.consolidate(run_compute_stats=True)

    assert _png_contents(root) == original


@pytest.mark.parametrize(
    "name", ["info.json", "episodes.jsonl", "tasks.jsonl"]
)
def test_metadata_changed_during_sync_keeps_camera_sources(
    tmp_path: Path, name: str
) -> None:
    root = _saved_root(tmp_path)
    original = _png_contents(root)
    metadata = root / "meta" / name
    changed = Event()
    real_fsync = os.fsync

    def truncate_after_sync(descriptor: int) -> None:
        real_fsync(descriptor)
        if Path(f"/proc/self/fd/{descriptor}").readlink() == metadata:
            metadata.write_bytes(b"{}")
            changed.set()

    with (
        closing(_recorder(root, resume=True)) as recorder,
        patch("os.fsync", side_effect=truncate_after_sync),
        pytest.raises(ValueError, match=rf"validation: .*{re.escape(name)}"),
    ):
        recorder.encode_replay_episode_and_cleanup(0)

    assert changed.is_set()
    assert _png_contents(root) == original


def test_late_video_change_preserves_entire_batch(tmp_path: Path) -> None:
    root = _saved_root(tmp_path, 2)
    original = _png_contents(root)
    last = (root / REAR_VIDEO).with_name("episode_000001.mp4")
    real_fsync = os.fsync

    def damage_first_video(descriptor: int) -> None:
        real_fsync(descriptor)
        if Path(f"/proc/self/fd/{descriptor}").readlink() == last:
            (root / FRONT_VIDEO).write_bytes(b"corrupt")

    with (
        closing(_recorder(root, resume=True)) as recorder,
        patch("os.fsync", side_effect=damage_first_video),
        pytest.raises(ValueError, match="video changed"),
    ):
        recorder.consolidate(run_compute_stats=True)

    assert _png_contents(root) == original
    with closing(_recorder(root, resume=True)) as resumed:
        resumed.consolidate(run_compute_stats=True)
    assert not list(root.rglob("*.png"))
    videos = list((root / "videos").rglob("*.mp4"))
    assert len(videos) == 4
    for video_path in videos:
        with av.open(str(video_path)) as video:
            assert len(list(video.decode(video=0))) == 2


def test_resume_quarantines_custom_media(tmp_path: Path) -> None:
    root = _saved_root(tmp_path)
    info = root / "meta/info.json"
    config = json.loads(info.read_text())
    config["data_path"] = "data/custom/row_{episode_index:06d}.parquet"
    config["video_path"] = "custom/{video_key}/clip_{episode_index:06d}.mp4"
    info.write_text(json.dumps(config))
    table = root / "data/custom/row_000000.parquet"
    table.parent.mkdir()
    (root / "data/chunk-000/episode_000000.parquet").rename(table)
    orphan = table.with_name("row_000001.parquet")
    video = root / "custom/observation.images.rgb1/clip_000001.mp4"
    video.parent.mkdir(parents=True)
    for path in (orphan, video):
        path.write_bytes(b"partial")
    with closing(_recorder(root, resume=True)) as recorder:
        assert recorder.episode_count == 1
    for path in (orphan, video):
        moved = root / ".resume_quarantine" / path.relative_to(root)
        saved = moved.with_suffix(path.suffix + ".interrupted")
        assert saved.read_bytes() == b"partial"


def test_late_quarantine_link(tmp_path: Path) -> None:
    root = _saved_root(tmp_path)
    other = tmp_path / "outside"
    other.mkdir()
    extra = other / "extra.mp4"
    extra.write_bytes(b"unrelated")
    os.utime(other, ns=(0, 0))
    images = _png_contents(root)
    assert len(images) == 4
    with closing(_recorder(root, resume=True)) as recorder:
        (root / ".resume_quarantine").symlink_to(other)
        with pytest.raises(ValueError, match="symlink"):
            recorder.consolidate(run_compute_stats=True)
    assert other.stat().st_mtime_ns == 0
    assert list(other.iterdir()) == [extra]
    assert extra.read_bytes() == b"unrelated"
    assert _png_contents(root) == images


@pytest.mark.parametrize("failure", ["fchmod", "file", "replace", "dir"])
def test_retry_manifest_repair(tmp_path: Path, failure: str) -> None:
    root = _saved_root(tmp_path)
    manifest = root / "meta/replay_sources.jsonl"
    row = MANIFEST_ROW.encode()
    complete = row + b"\n"
    manifest.write_bytes(row)
    manifest.chmod(0o640)
    stale = root / "meta/.replay_sources.jsonl.stale.tmp"
    stale.write_bytes(b"keep")
    sync = os.fsync

    def interrupt(fd: int) -> None:
        path = Path(f"/proc/self/fd/{fd}").readlink()
        if failure == ("dir" if path.is_dir() else "file"):
            raise OSError("interrupted")
        sync(fd)

    if failure in {"replace", "fchmod"}:
        fault = patch(f"os.{failure}", side_effect=OSError("interrupted"))
    else:
        fault = patch("os.fsync", interrupt)
    with fault, pytest.raises(OSError, match="interrupted"):
        _validate_saved_replay(root)
    assert manifest.read_bytes() == (complete if failure == "dir" else row)
    assert manifest.stat().st_mode & 0o777 == 0o640
    assert list(stale.parent.glob(".replay_sources.jsonl.*.tmp")) == [stale]
    _validate_saved_replay(root)
    assert manifest.read_bytes() == complete
    assert manifest.stat().st_mode & 0o777 == 0o640
    assert stale.read_bytes() == b"keep"


def test_repair_preserves_occupied_temporary_path(tmp_path: Path) -> None:
    root = _saved_root(tmp_path)
    existing = root / "meta/.replay_sources.jsonl.collision.tmp"
    existing.write_bytes(b"keep")
    collision = Mock(hex="collision")
    with (
        patch("simscale.utils.replay.uuid4", return_value=collision),
        pytest.raises(FileExistsError),
    ):
        _validate_saved_replay(root)
    assert existing.read_bytes() == b"keep"


def test_manifest_rejects_linked_parent(tmp_path: Path) -> None:
    directory = tmp_path / "linked"
    directory.symlink_to(tmp_path)
    manifest = directory / "replay_sources.jsonl"
    env = Mock(lerobot_recorder=Mock(episode_count=0))
    with pytest.raises(ValueError, match="manifest is linked"):
        replay_state_batches(
            env, Mock(), Mock(), [], [], [], Mock(), manifest_path=manifest
        )
    assert not manifest.exists()


@pytest.mark.parametrize("state", ["complete", "no_row", "no_newline"])
@pytest.mark.parametrize("mode", [0o400, 0o600, 0o660])
def test_resume_manifest(tmp_path: Path, state: str, mode: int) -> None:
    root = _saved_root(tmp_path)
    manifest = root / "meta/replay_sources.jsonl"
    row = MANIFEST_ROW
    contents = {"complete": row + "\n", "no_row": "", "no_newline": row}
    manifest.write_text(contents[state])
    manifest.chmod(mode)
    before = manifest.stat()
    _validate_saved_replay(root)
    env = Mock(num_envs=2, lerobot_recorder=Mock(episode_count=1))
    deny = Mock(side_effect=PermissionError)
    with patch("os.open", deny), patch.object(Path, "open", deny):
        assert replay_state_batches(
            env, Mock(), Mock(), [], [], [], Mock(), manifest_path=manifest
        ) == 0
    if state == "complete":
        assert os.path.samestat(before, manifest.stat())
    assert manifest.stat().st_mode == before.st_mode
    assert manifest.read_bytes().endswith(b"\n")
    assert json.loads(manifest.read_text())["source_episode_id"] == 0


def test_replay_writes_then_appends_manifest(tmp_path: Path) -> None:
    manifest = tmp_path / "replay_sources.jsonl"
    manifest.write_text("stale\n")
    env = Mock(num_envs=2, device="cpu")
    env.observation_manager.compute.return_value = {"policy": {}}
    recorder = env.lerobot_recorder
    recorder._discard_first_n_frames = recorder._discard_last_n_frames = 0
    source = Mock()
    episode = source.load_episode.return_value
    episode.data = {"actions": torch.zeros(1, 14)}
    episode.get_action.return_value = episode.data["actions"][0]
    episode.get_initial_state.return_value = {}
    names = ["demo_0", "demo_1"]
    for count, index in enumerate([1, 0]):
        recorder.episode_count = count
        assert replay_state_batches(
            env, Mock(), source, names, [index], [], Mock(),
            manifest_path=manifest,
        ) == 1

    rows = [json.loads(line) for line in manifest.read_text().splitlines()]
    assert [row["episode_index"] for row in rows] == [0, 1]
    assert [row["source_episode_id"] for row in rows] == [1, 0]
    assert [row["source_episode_name"] for row in rows] == names[::-1]


def test_resume_rejects_short_table_before_quarantine(tmp_path: Path) -> None:
    root = _saved_root(tmp_path)
    short = tmp_path / "short"
    with closing(_recorder(short, resume=False)) as recorder:
        _record_frames(recorder, n=1)
        assert recorder.save_episode()
    table = next(root.rglob("*.parquet"))
    table.write_bytes(next(short.rglob("*.parquet")).read_bytes())
    orphan = table.with_name("episode_000001.parquet")
    orphan.write_bytes(b"partial")
    with pytest.raises(ValueError, match=r"000000\.parquet.*1 row.*2"):
        _recorder(root, resume=True).close()
    assert orphan.read_bytes() == b"partial"


def test_resume_ignores_only_finder_metadata(tmp_path: Path) -> None:
    root = _saved_root(tmp_path)
    marker = root / "data/.DS_Store"
    marker.write_bytes(b"metadata")
    with closing(_recorder(root, resume=True)) as recorder:
        assert recorder.episode_count == 1
    assert marker.read_bytes() == b"metadata"
    (root / "data/train.parquet.bak").write_bytes(b"partial")
    with pytest.raises(ValueError, match=r"train\.parquet\.bak"):
        _recorder(root, resume=True).close()


def test_long_quarantine_names_survive_retries(tmp_path: Path) -> None:
    root = _saved_root(tmp_path)
    info = root / "meta/info.json"
    config = json.loads(info.read_text())
    template = "custom/{video_key}/" + "é" * 120 + "{episode_index:06d}.mp4"
    config["video_path"] = template
    info.write_text(json.dumps(config))
    video = root / template.format(video_key=REAR_KEY, episode_index=1)
    video.parent.mkdir(parents=True)
    for payload in (b"first", b"second"):
        video.write_bytes(payload)
        _recorder(root, resume=True).close()
        assert not video.exists()
    archived = root / ".resume_quarantine" / video.parent.relative_to(root)
    copies = sorted(p.read_bytes() for p in archived.iterdir())
    assert copies == [b"first", b"second"]


@pytest.mark.parametrize("replay", [False, True])
def test_cleanup_preserves_staged_media(tmp_path: Path, replay: bool) -> None:
    root = tmp_path / "recording"
    marker = root / REAR_IMAGES / "saved.mp4.pending-cleanup"
    with (
        pytest.raises(ValueError, match="pending-cleanup"),
        closing(_recorder(root, resume=False)) as recorder,
    ):
        _record_frames(recorder)
        marker.parent.mkdir(parents=True)
        marker.write_bytes(b"recover")
        if replay:
            recorder.save_streamed_replay_episode()
        else:
            assert recorder.save_episode()
            recorder.consolidate()
    assert marker.read_bytes() == b"recover"
    assert len(list(root.rglob("*.png"))) == 4
