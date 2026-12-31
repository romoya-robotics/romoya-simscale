import errno
import io
import json
import os
import pickle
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
from struct import pack
from threading import Event, Lock
from typing import Any, Protocol
from unittest.mock import Mock, patch

import av
import pytest
import torch
from av.error import PermissionError as AVPermissionError

from simscale.utils.recorders import LeRobotRecorderManager as Recorder
from simscale.utils.replay import replay_state_batches, validate_replay_prefix
from simscale.utils.video_tools import find_working_video_tools
from simscale.utils.video_tools import working_video_tools_on_path as on_path

DEMOS = ["demo_0", "demo_1"]
MANIFEST_ROW = json.dumps({
    "episode_index": 0, "source_episode_id": 0, "rendered_frames": 2,
    "source_episode_name": "demo_0", "retained_frames": 2,
})
INVALID_PNG_FORMATS = ("gray", "rgba", "rgb48be", "pal8")
BAD_IMAGES = ("payload", "crc", "size", *INVALID_PNG_FORMATS)
DATASET_CLASS = "simscale.utils.recorders.RecordingDataset"
LONG_MP4 = "a" * 236 + ".mp4"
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
TABLE_LAYOUT_ERROR = re.escape("must match data/*/*.parquet")
DENIED_CASES = ("denied", "new-denied", "replay-denied", "replay-new-denied")
EXTRA_DIRS = (REAR_IMAGES, "images/other", "images/other/episode_000001")


class _VideoEpisodeEncoder(Protocol):
    def encode_episode_videos(self, episode_index: int) -> object: ...


def _bind_video_encoder(
    dataset: _VideoEpisodeEncoder,
) -> Callable[[int], object]:
    return dataset.encode_episode_videos


class _EpisodePublisher(Protocol):
    def save_episode(self, task: str, encode_videos: bool) -> None: ...


def _bind_episode_publisher(
    dataset: _EpisodePublisher,
) -> Callable[[str, bool], None]:
    return dataset.save_episode


def _recorder(root: Path, *, resume: bool) -> Recorder:
    robot = Mock(camera_names=["rgb1", "rgb2"], camera_lerobot_key=str)
    return Recorder(
        f"local/{root.name}", str(root), robot_spec=robot, resume=resume,
        base_width=16, base_height=12,
    )


def _record_frames(
    rec: Recorder, n: int = 2, *, resize: bool = False, batched: bool = False
) -> None:
    if batched:
        rec.start_streamed_replay_batch([0, 1])
    else:
        rec.start_recording()
    for index in range(n):
        values = torch.arange(2 if batched else 1) * 60 + 10 * (index + 1)
        joints = values.float().view(-1, 1).repeat(1, 14)
        levels = values.byte() + rec.episode_count
        pixels = levels.view(-1, 1, 1, 1).expand(-1, 12, 16, 3)
        rear = pixels.repeat(1, 2, 2, 1) if resize and index == 1 else pixels
        rec.record_frame({
            "rgb1_camera_rgb": pixels, "rgb2_camera_rgb": 255 - rear,
            "left_arm_joint_pos": joints[:, :7],
            "right_arm_joint_pos": joints[:, 7:],
        }, joints)
        if batched and index == 0:
            rec.flush_replay_frames(env_ids=[1])


@pytest.mark.parametrize("w,h,factor", [(45, 34, 1), (46, 33, 1), (0, 2, 1),
                                        (2, 0, 1), (2, 2, 0), (2, 2, -1)])
def test_video_size(tmp_path: Path, w: int, h: int, factor: int) -> None:
    root = tmp_path / "recording"
    error = f"{w}x{h}" if factor > 0 else "image_downsample_factor"
    with pytest.raises(ValueError, match=error):
        Recorder("local/test", str(root), base_width=w,
                 base_height=h, image_downsample_factor=factor).close()
    assert not root.exists()


@pytest.mark.parametrize("dtype", ["image", "video"])
@pytest.mark.parametrize("shape", [[12, 16], [12, 16, 4], [12, 16, 3, 1],
                                   [2.0, 2, 3], [2, 2.0, 3], [2, 2, 3.0]])
def test_camera_shape(
    tmp_path: Path, dtype: str, shape: list[float],
) -> None:
    root = tmp_path / "recording"
    features = {REAR_KEY: {"dtype": dtype, "shape": shape}}
    with pytest.raises(ValueError, match=r"rgb2.*height, width, 3"):
        Recorder("local/test", str(root), features=features).close()
    assert not root.exists()


@pytest.mark.parametrize("dtype,value", [("bool", torch.nan), ("float", 1e40)])
def test_nonfinite_action(tmp_path: Path, dtype: str, value: float) -> None:
    features = {"action": {"shape": (14,), "dtype": dtype, "names": None}}
    rec = Recorder("local/test", str(tmp_path / "run"), features=features)
    with closing(rec), pytest.raises(ValueError, match=r"Nonfinite.*action"):
        rec.start_recording()
        rec.record_frame({}, torch.full((1, 14), value, dtype=torch.float64))
        rec.save_streamed_replay_episode()


@pytest.mark.parametrize("batched", [False, True])
def test_retry_blocked_replay_frame(tmp_path: Path, batched: bool) -> None:
    root = tmp_path / "recording"
    with closing(_recorder(root, resume=False)) as recorder:
        _record_frames(recorder, batched=batched)
        for target in ("pathlib.Path.mkdir", "tempfile.NamedTemporaryFile"):
            denied = patch(target, side_effect=PermissionError)
            with denied, pytest.raises(PermissionError):
                recorder.save_streamed_replay_episode()
        blocked = root / REAR_IMAGES / "frame_000001.png"
        blocked.parent.mkdir(parents=True, exist_ok=True)
        blocked.write_bytes(b"occupied")
        with pytest.raises(ValueError, match=r"frame_000001\.png"):
            recorder.save_streamed_replay_episode()
        assert blocked.read_bytes() == b"occupied"
        assert not (root / "meta/episodes.jsonl").exists()
        blocked.rename(tmp_path / "previous.png")
        rows = [[10, 20], [70, 80]] if batched else [[10, 20]]
        for slot in range(len(rows)):
            assert recorder.save_streamed_replay_episode(env_id=slot)
    table = import_module("pyarrow.parquet").read_table(root / "data")
    assert table["action"].to_pylist() == [[v] * 14 for ep in rows for v in ep]
    lines = (root / "meta/episodes.jsonl").read_text().splitlines()
    assert [json.loads(line)["length"] for line in lines] == [2] * len(rows)
    for i, values in enumerate(rows):
        for path in (FRONT_VIDEO, REAR_VIDEO):
            with av.open(str(root / path.replace("000000", f"{i:06}"))) as v:
                means = [f.to_rgb().to_ndarray().mean() for f in v.decode()]
            rgb = values if path == FRONT_VIDEO else [255 - x for x in values]
            assert means == pytest.approx(rgb, abs=4)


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
    images = {path: _regular_bytes(path) for path in root.rglob("*.png")}
    assert images
    return images


def _regular_bytes(path: Path) -> bytes:
    assert path.resolve() == path and path.is_file(), path
    return path.read_bytes()


def _symlink_error(path: Path) -> str:
    return rf"goes through a symlink: {re.escape(str(path))}$"


def _assert_files_preserved(previous: dict[Path, bytes]) -> None:
    for path, content in previous.items():
        assert _regular_bytes(path) == content, path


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


def _shift_timestamps(path: Path) -> None:
    parquet = import_module("pyarrow.parquet")
    table = parquet.read_table(path)
    times = table["timestamp"]
    shifted = import_module("pyarrow.compute").add(times, 1).cast(times.type)
    column = table.column_names.index("timestamp")
    parquet.write_table(table.set_column(column, "timestamp", shifted), path)


@pytest.mark.parametrize("damage", ["swap", "shift", "link"])
def test_consolidation_keeps_unverified_sources(
    tmp_path: Path, damage: str,
) -> None:
    root = _saved_root(tmp_path, 2)
    first, second = sorted(root.rglob("*.parquet"))
    if damage == "swap":
        original = first.read_bytes()
        first.write_bytes(second.read_bytes())
        second.write_bytes(original)
    elif damage == "shift":
        _shift_timestamps(second)
    images = _png_contents(root)
    reasons = {
        "swap": r"row 0.*1.*expected 0.*Wrong episode_index for episode 0$",
        "shift": "timestamp",
        "link": "shares a file",
    }
    with (
        pytest.raises(ValueError, match=reasons[damage]),
        closing(_recorder(root, resume=True)) as recorder,
    ):
        if damage == "link":
            front, rear = root / FRONT_VIDEO, root / REAR_VIDEO
            _write_media(front, 2)
            rear.parent.mkdir(parents=True, exist_ok=True)
            rear.hardlink_to(front)
        recorder.consolidate(run_compute_stats=True)
    assert _png_contents(root) == images


@pytest.mark.parametrize("case", ["timestamp", "shared", "backup", "short"])
def test_streamed_replay_cleanup(tmp_path: Path, case: str) -> None:
    root = tmp_path / "recording"
    backup = tmp_path / "backup.mp4"
    front, rear = root / FRONT_VIDEO, root / REAR_VIDEO
    originals: dict[Path, bytes] = {}

    def encode(index: int) -> dict[str, str]:
        assert index == 0
        originals.update(_png_contents(root))
        _write_media(front, 2)
        if case == "shared":
            rear.parent.mkdir(parents=True, exist_ok=True)
            rear.hardlink_to(front)
        else:
            _write_media(rear, 1 if case == "short" else 2)
        if case == "timestamp":
            _shift_timestamps(next(root.rglob("*.parquet")))
        if case == "backup":
            backup.hardlink_to(front)
        return {"observation.images.rgb1": str(front), REAR_KEY: str(rear)}

    reasons = {"timestamp": "timestamp", "shared": "shares a file"}
    recorder = _recorder(root, resume=False)
    with (
        patch.object(recorder.dataset, "encode_episode_videos", encode),
        pytest.raises(ValueError, match=reasons[case])
        if case in reasons else nullcontext(),
        pytest.raises(RuntimeError, match="1/2 frames")
        if case == "short" else nullcontext(),
        closing(recorder),
    ):
        _record_frames(recorder)
        assert recorder.save_streamed_replay_episode()
    if case == "backup":
        assert backup.samefile(front) and not rear.samefile(front)
        assert not list(root.rglob("*.png"))
    else:
        assert _png_contents(root) == originals


def test_resume_names_missing_episode_table(tmp_path: Path) -> None:
    root = _saved_root(tmp_path)
    missing = root / "data/chunk-000/episode_000000.parquet"
    missing.unlink()

    with patch("simscale.utils.recorders.RecordingDataset") as loader:
        with pytest.raises(
            ValueError, match=r"Missing dataset media: .*000000\.parquet"
        ):
            _recorder(root, resume=True).close()
        loader.assert_not_called()
    assert len(list(root.rglob("*.png"))) == 4


def test_deferred_saves_do_not_recheck_earlier_media_paths(
    tmp_path: Path,
) -> None:
    root = tmp_path / "recording"
    with closing(_recorder(root, resume=False)) as recorder:
        meta = recorder.dataset.meta
        data = Mock(wraps=meta.get_data_file_path)
        video = Mock(wraps=meta.get_video_file_path)
        paths = {"get_data_file_path": data, "get_video_file_path": video}
        with patch.multiple(meta, **paths):
            for _ in range(10):
                _record_frames(recorder)
                assert recorder.save_episode()
            recorder.wait_for_pending_saves()
        assert data.call_count <= 30
        assert video.call_count <= 30
        assert recorder.episode_count == 10

        info = root / "meta/info.json"
        original = info.read_bytes()
        os.link(info, tmp_path / "backup")
        with pytest.raises(ValueError, match="without links"):
            recorder.consolidate()
        assert (tmp_path / "backup").read_bytes() == original
        assert len(list(root.rglob("*.png"))) == 40


@pytest.mark.parametrize("scope", ["same_episode", "later_episode"])
def test_resume_preserves_pngs_for_hardlinked_videos(
    tmp_path: Path, scope: str
) -> None:
    root = _saved_root(tmp_path, 2 if scope == "later_episode" else 1)
    first, other = root / FRONT_VIDEO, root / REAR_VIDEO
    if scope == "later_episode":
        other = first.with_name("episode_000001.mp4")
    _write_media(first, 2)
    other.parent.mkdir(parents=True, exist_ok=True)
    os.link(first, other)
    original_video = first.read_bytes()
    original = _png_contents(root)

    _assert_resume_rejected_before_load(root, "shares a file")

    assert _png_contents(root) == original
    assert other.resolve() == other
    assert os.path.samestat(first.lstat(), other.lstat())
    assert _regular_bytes(first) == original_video


def test_replay_accepts_external_video_hardlink(root: Path) -> None:
    first, second = root / FRONT_VIDEO, root / REAR_VIDEO
    _write_media(first, 2)
    _write_media(second, 2)
    backup = root.parent / "backup.mp4"
    os.link(first, backup)
    original = backup.read_bytes()
    original_rear = second.read_bytes()

    with closing(_recorder(root, resume=True)) as recorder:
        recorder.encode_replay_episode_and_cleanup(0)

    assert first.resolve() == first
    assert os.path.samestat(first.lstat(), backup.lstat())
    assert _regular_bytes(backup) == original
    assert _regular_bytes(second) == original_rear
    assert not first.samefile(second)
    assert not list(root.rglob("*.png"))


def test_resume_rejects_unsafe_camera_key(root: Path) -> None:
    info_path = root / "meta/info.json"
    info = json.loads(info_path.read_text())
    info["features"][".."] = dict(info["features"]["observation.images.rgb1"])
    info["total_videos"] += info["total_episodes"]
    info["video_path"] = "episode_{episode_index:06d}/cam-{video_key}.mp4"
    info_path.write_text(json.dumps(info))
    extra = root / "episode_000000"
    extra.mkdir()
    source = root / "images/observation.images.rgb1/episode_000000"
    for frame in source.glob("*.png"):
        (extra / frame.name).write_bytes(frame.read_bytes())
    original = _png_contents(root)

    _assert_resume_rejected_before_load(root, r"camera key: '\.\.'$")

    assert _png_contents(root) == original
    assert not list(root.rglob("*.mp4"))


def test_replay_rejects_late_table_symlink_into_images(root: Path) -> None:
    original = _png_contents(root)
    table = root / "data/chunk-000/episode_000000.parquet"
    with closing(_recorder(root, resume=True)) as recorder:
        moved = root / REAR_IMAGES / "episode.parquet"
        table.replace(moved)
        original_table = moved.read_bytes()
        table.symlink_to(moved)
        with pytest.raises(ValueError, match=_symlink_error(table)):
            recorder.encode_replay_episode_and_cleanup(0)

    assert table.readlink() == moved
    assert _regular_bytes(moved) == original_table
    assert _png_contents(root) == original


def test_replay_rejects_late_video_symlink(root: Path) -> None:
    original = _png_contents(root)
    with closing(_recorder(root, resume=True)) as recorder:
        front, rear = root / FRONT_VIDEO, root / REAR_VIDEO
        _write_media(front, 2)
        original_video = front.read_bytes()
        rear.parent.mkdir(parents=True, exist_ok=True)
        rear.symlink_to(front)
        with pytest.raises(ValueError, match=_symlink_error(rear)):
            recorder.encode_replay_episode_and_cleanup(0)

    assert rear.readlink() == front
    assert _regular_bytes(front) == original_video
    assert _png_contents(root) == original


@pytest.mark.parametrize("folder,linked,reason", [
    ("images", False, "reserved folder"),
    ("images", True, "reserved folder|symlink"),
    ("custom", True, "symlink"),
])
def test_resume_rejects_unsafe_video_parent(
    root: Path, folder: str, linked: bool, reason: str
) -> None:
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


@contextmanager
def _preserve_pngs(root: Path, count: int = 1) -> Generator[Recorder]:
    original = _png_contents(root)
    assert len(original) == 4 * count
    with closing(_recorder(root, resume=True)) as recorder:
        yield recorder
    assert _png_contents(root) == original


def test_replay_rejects_copied_next_table(root: Path) -> None:
    with _preserve_pngs(root) as recorder:
        table = root / "data/chunk-000/episode_000000.parquet"
        next_table = table.with_name("episode_000001.parquet")
        data = table.read_bytes()
        next_table.write_bytes(data)
        with pytest.raises(ValueError, match=re.escape(str(next_table))):
            recorder.encode_replay_episode_and_cleanup(0)
    assert next_table.read_bytes() == data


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

    with patch("simscale.utils.recorders.RecordingDataset") as loader:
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


def test_replay_rejects_late_video_parent_link(root: Path) -> None:
    original = _png_contents(root)
    with closing(_recorder(root, resume=True)) as recorder:
        outside = root.parent / "outside-videos"
        outside.mkdir()
        parent = (root / FRONT_VIDEO).parent
        parent.parent.mkdir(parents=True, exist_ok=True)
        parent.symlink_to(outside, target_is_directory=True)
        error = _symlink_error(root / FRONT_VIDEO)
        with pytest.raises(ValueError, match=error):
            recorder.encode_replay_episode_and_cleanup(0)

    assert parent.readlink() == outside
    assert not list(outside.iterdir())
    assert _png_contents(root) == original


def test_save_rejects_late_table_link_before_write(root: Path) -> None:
    previous = _png_contents(root)
    outside = root.parent / "outside.parquet"
    outside.write_bytes(b"keep")

    with closing(_recorder(root, resume=True)) as recorder:
        table = root / "data/chunk-000/episode_000001.parquet"
        table.symlink_to(outside)
        _record_frames(recorder)
        with pytest.raises(ValueError, match=_symlink_error(table)):
            assert recorder.save_episode()
            recorder.wait_for_pending_saves()

    _assert_files_preserved(previous)
    assert table.readlink() == outside
    assert _regular_bytes(outside) == b"keep"


@pytest.mark.parametrize("field", ["total_frames", "total_videos"])
def test_resume_rejects_wrong_total(tmp_path: Path, field: str) -> None:
    root = _saved_root(tmp_path)
    info_path = root / "meta/info.json"
    info = json.loads(info_path.read_text())
    info[field] = 1
    info_path.write_text(json.dumps(info))

    with pytest.raises(ValueError, match=field):
        _recorder(root, resume=True).close()
    assert len(list(root.rglob("*.png"))) == 4


@pytest.mark.parametrize("kind", ["table", "video"])
def test_rescan_rejects_other_episode_link(tmp_path: Path, kind: str) -> None:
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
        front, backup = root / FRONT_VIDEO, tmp_path / "backup.mp4"
        _write_media(front, 2)
        backup.hardlink_to(front)
        original_video = front.read_bytes()
        msg = re.escape(f"media path changed through a symlink: {media}") + "$"
        with pytest.raises(ValueError, match=msg):
            recorder.encode_replay_episode_and_cleanup(0)

    assert _png_contents(root) == original
    assert media.readlink() == outside
    assert _regular_bytes(outside) == original_media
    assert os.path.samestat(front.lstat(), backup.lstat())
    assert _regular_bytes(front) == original_video


@pytest.mark.parametrize("metadata_name", [
    "stats.json", "embodiment.json", "modality.json", "metadata.json",
])
def test_consolidation_keeps_video_and_sources_when_metadata_is_linked(
    root: Path, metadata_name: str
) -> None:
    original_pngs = _png_contents(root)
    with closing(_recorder(root, resume=True)) as recorder:
        videos = (root / FRONT_VIDEO, root / REAR_VIDEO)
        for video in videos:
            _write_media(video, 2)
        originals = {path: path.read_bytes() for path in videos}
        metadata = root / "meta" / metadata_name
        metadata.symlink_to(root / FRONT_VIDEO)
        with pytest.raises(ValueError, match=_symlink_error(metadata)):
            recorder.consolidate(run_compute_stats=True)

    assert metadata.readlink() == root / FRONT_VIDEO
    _assert_files_preserved(originals)
    assert _png_contents(root) == original_pngs


@pytest.mark.parametrize("mode", ["generation", "replay"])
def test_new_frame_link_cannot_redirect_image_write(
    root: Path, mode: str
) -> None:
    previous = _png_contents(root)
    outside = root.parent / "outside.png"
    outside.write_bytes(b"preserve this file")
    with closing(_recorder(root, resume=True)) as recorder:
        frame = root / "images" / REAR_KEY / "episode_000001/frame_000000.png"
        frame.parent.mkdir(parents=True)
        frame.symlink_to(outside)
        _record_frames(recorder)
        with pytest.raises(ValueError, match=_symlink_error(frame)):
            if mode == "replay":
                recorder.save_streamed_replay_episode()
            else:
                assert recorder.save_episode()
                recorder.wait_for_pending_saves()

    _assert_files_preserved(previous)
    assert frame.readlink() == outside
    assert _regular_bytes(outside) == b"preserve this file"


def test_inline_save_uses_configured_ffmpeg(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "recording"
    with closing(_recorder(root, resume=False)) as recorder:
        _record_frames(recorder)
        tools = find_working_video_tools()
        monkeypatch.setenv("SIMSCALE_FFMPEG_DIR", str(tools))
        monkeypatch.setenv("PATH", "")
        assert recorder.save_episode(encode_videos=True)
        recorder.wait_for_pending_saves()
        assert os.environ["PATH"] == ""
        assert all((root / p).is_file() for p in (FRONT_VIDEO, REAR_VIDEO))


def test_overlapping_ffmpeg_paths(monkeypatch: pytest.MonkeyPatch) -> None:
    tools = find_working_video_tools()
    original_path = "/bin"
    monkeypatch.setenv("SIMSCALE_FFMPEG_DIR", str(tools))
    monkeypatch.setenv("PATH", original_path)
    entered, release = Event(), Event()

    def encode() -> None:
        with on_path():
            entered.set()
            assert release.wait(5)
            assert os.environ["PATH"] == f"{tools}{os.pathsep}{original_path}"

    with ThreadPoolExecutor(max_workers=1) as pool:
        with on_path():
            worker = pool.submit(encode)
            assert entered.wait(5)
        finder = "simscale.utils.video_tools.find_working_video_tools"
        other = patch(finder, return_value=tools / "other")
        conflict = pytest.raises(RuntimeError, match="other")
        with other, conflict, on_path():
            pytest.fail("conflicting tool directory accepted")
        release.set()
        worker.result(timeout=5)

    assert os.environ["PATH"] == original_path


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


def test_long_interrupted_root(tmp_path: Path) -> None:
    root = tmp_path / ("é" * 125)
    _recorder(root, resume=False).close()
    (root / "marker").write_bytes(b"original")
    with closing(_recorder(root, resume=True)) as resumed:
        assert resumed.episode_count == 0
        assert not (root / "marker").exists()
    saved, = tmp_path.glob("*/dataset/marker")
    assert saved.read_bytes() == b"original"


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


def test_new_video_cannot_replace_deferred_encode(tmp_path: Path) -> None:
    root = tmp_path / "recording"
    with closing(_recorder(root, resume=False)) as recorder:
        _record_frames(recorder)
        assert recorder.save_episode()
        recorder.wait_for_pending_saves()
        images = _png_contents(root)
        _write_media(root / FRONT_VIDEO, 2)
        with pytest.raises(ValueError, match="already exists"):
            recorder.consolidate()
        assert _png_contents(root) == images
    with closing(_recorder(root, resume=True)) as resumed:
        resumed.consolidate()
        resumed.consolidate()
    assert (root / REAR_VIDEO).is_file()
    assert not list(root.rglob("*.png"))


def test_quarantine_cannot_create_cleanup_marker(tmp_path: Path) -> None:
    root = _saved_root(tmp_path)
    info = root / "meta/info.json"
    config = json.loads(info.read_text())
    template = "custom.mp_/{video_key}/clip_{episode_index:06d}.mp4"
    config["video_path"] = template
    info.write_text(json.dumps(config))
    video = root / template.format(video_key=REAR_KEY, episode_index=1)
    video.parent.mkdir(parents=True)
    video.write_bytes(b"interrupted")
    with closing(_recorder(root, resume=True)) as recorder:
        recorder.consolidate()
    with closing(_recorder(root, resume=True)) as resumed:
        assert resumed.episode_count == 1
    saved, = (root / ".resume_quarantine").rglob("*.interrupted")
    assert saved.read_bytes() == b"interrupted"


def _image_recorder(
    root: Path, *, mixed: bool, resume: bool = False,
    channel_name: str | None = None,
) -> Recorder:
    robot = Mock(camera_names=["rgb1", "rgb2"], camera_lerobot_key=str)
    features = {
        "action": {"dtype": "float32", "shape": (14,)},
        "observation.state": {"dtype": "float32", "shape": (14,)},
        REAR_KEY: {
            "dtype": "image", "shape": (3, 12, 16),
            "names": [channel_name, "height", "width"],
        } if channel_name else {"dtype": "image", "shape": (12, 16, 3)},
        "observation.images.rgb1": {
            "dtype": "video" if mixed else "image", "shape": (12, 16, 3),
        },
    }
    return Recorder(
        "local/test", str(root), robot_spec=robot, features=features,
        use_videos=mixed, resume=resume,
    )


@pytest.mark.parametrize("axis", ["channel", "channels"])
def test_channel_first_images(tmp_path: Path, axis: str) -> None:
    root = tmp_path / "recording"
    for resume in (False, True):
        with closing(_image_recorder(
            root, mixed=False, resume=resume, channel_name=axis,
        )) as recorder:
            assert recorder.episode_count == int(resume)
            _record_frames(recorder)
            assert recorder.save_episode()
            recorder.consolidate()
            assert not list(root.rglob("*.png"))


@pytest.mark.parametrize("mode, decode", [("L", True), ("RGB", False),
                                          ("RGB", True)])
def test_image_decoder_settings(
    tmp_path: Path, mode: str, decode: bool,
) -> None:
    root = tmp_path / "recording"
    with closing(_image_recorder(root, mixed=False)) as recorder:
        _record_frames(recorder)
        assert recorder.save_episode()
        recorder.wait_for_pending_saves()
        images = _png_contents(root)
        path = next(root.rglob("*.parquet"))
        parquet = import_module("pyarrow.parquet")
        table = parquet.read_table(path)
        metadata = table.schema.metadata
        cfg = json.loads(metadata[b"huggingface"])
        feature = cfg["info"]["features"][REAR_KEY]
        feature.update(mode=mode, decode=decode)
        metadata[b"huggingface"] = json.dumps(cfg).encode()
        parquet.write_table(table.replace_schema_metadata(metadata), path)
        if mode == "RGB" and decode:
            recorder.consolidate()
            assert not list(root.rglob("*.png"))
            return
        with pytest.raises(ValueError, match=r"rgb2.*RGB"):
            recorder.consolidate()
    with pytest.raises(ValueError, match=r"rgb2.*RGB"):
        _image_recorder(root, mixed=False, resume=True).close()
    assert _png_contents(root) == images


@pytest.mark.parametrize("mixed", [False, True])
@pytest.mark.parametrize("damage", [
    "", "size", "null", "missing_bytes", "size_without_png", "bad_payload",
    "rotated", "rotated_without_png",
])
def test_embedded_camera_cleanup(
    tmp_path: Path, mixed: bool, damage: str
) -> None:
    root = tmp_path / "recording"
    with closing(_image_recorder(root, mixed=mixed)) as recorder:
        _record_frames(recorder)
        assert recorder.save_episode()
        recorder.wait_for_pending_saves()
        original = _png_contents(root)
        path = next(root.rglob("*.parquet"))
        parquet = import_module("pyarrow.parquet")
        table = parquet.read_table(path)
        rows = table[REAR_KEY].to_pylist()
        frame = root / REAR_IMAGES / "frame_000001.png"
        assert rows[1]["bytes"] == original[frame]
        reason = r"rgb2.*frame_000001"
        if damage:
            if damage not in ("size", "rotated"):
                frame.unlink()
                del original[frame]
            if damage == "null":
                rows[1] = None
            elif damage == "missing_bytes":
                rows[1]["bytes"] = None
            elif damage == "bad_payload":
                rows[1]["bytes"] = b"invalid image"
            elif damage.startswith("rotated"):
                reason += ".*12x16.*16x12"
                source = io.BytesIO(rows[1]["bytes"])
                with import_module("PIL.Image").open(source) as image:
                    exif = image.getexif()
                    exif[274] = 6
                    output = io.BytesIO()
                    image.save(output, format="PNG", exif=exif)
                rows[1]["bytes"] = output.getvalue()
                if damage == "rotated":
                    original[frame] = output.getvalue()
                    frame.write_bytes(original[frame])
            else:
                replacement = tmp_path / "different.png"
                _write_media(replacement, 1, "size")
                rows[1]["bytes"] = replacement.read_bytes()
            values = import_module("pyarrow").array(rows, table[REAR_KEY].type)
            column = table.column_names.index(REAR_KEY)
            table = table.set_column(column, REAR_KEY, values)
            parquet.write_table(table, path)
            with pytest.raises(ValueError, match=reason):
                recorder.consolidate()
            assert _png_contents(root) == original
        else:
            recorder.consolidate()
            assert not list(root.rglob("*.png"))
            saved = parquet.read_table(path)[REAR_KEY].to_pylist()
            assert saved == rows
    error = pytest.raises(ValueError, match=reason)
    with error if damage else nullcontext(), closing(
        _image_recorder(root, mixed=mixed, resume=True)
    ) as resumed:
        assert resumed.episode_count == 1
        cv = import_module("cv2")
        with patch.object(cv, "imdecode", wraps=cv.imdecode) as decode:
            resumed.encode_replay_episode_and_cleanup(0)
            resumed.consolidate()
        decode.assert_not_called()
        rows[1]["bytes"] = None
        values = import_module("pyarrow").array(rows, table[REAR_KEY].type)
        column = table.column_names.index(REAR_KEY)
        parquet.write_table(table.set_column(column, REAR_KEY, values), path)
        with pytest.raises(ValueError, match=r"rgb2.*frame_000001"):
            resumed.consolidate()
    if damage:
        assert _png_contents(root) == original
    else:
        info = root / "meta/info.json"
        config = json.loads(info.read_text())
        config["features"][REAR_KEY]["shape"][-1] = 1
        info.write_text(json.dumps(config))
        reason = r"info\.json.*rgb2.*height, width, 3"
        with pytest.raises(ValueError, match=reason):
            _image_recorder(root, mixed=mixed, resume=True).close()


@pytest.mark.parametrize("damage", ["packet", "pts", "size"])
def test_reported_frame_count_cannot_prove_video_is_complete(
    tmp_path: Path, damage: str,
) -> None:
    root = _saved_root(tmp_path)
    images = _png_contents(root)
    video = root / REAR_VIDEO
    with closing(_recorder(root, resume=True)) as recorder:
        _write_media(video, 2, damage)
        if damage == "packet":
            with av.open(str(video)) as container:
                packets = [p for p in container.demux(video=0) if p.size]
            video.write_bytes(video.read_bytes()[:packets[-1].pos])
        with av.open(str(video)) as container:
            assert container.streams.video[0].frames == 2
        payload = video.read_bytes()
        with pytest.raises(RuntimeError, match=r"rgb2.*mp4"):
            recorder.consolidate()
    assert _png_contents(root) == images
    with closing(_recorder(root, resume=True)) as resumed:
        assert not video.exists()
        saved, = root.rglob("*.mp4.interrupted")
        assert saved.read_bytes() == payload
        resumed.consolidate()
    assert not list(root.rglob("*.png"))
    info = json.loads((root / "meta/info.json").read_text())
    camera = info["features"][REAR_KEY]["info"]
    assert (camera["video.width"], camera["video.height"]) == (16, 12)
    with av.open(str(video)) as rebuilt:
        assert len(list(rebuilt.decode(video=0))) == 2


@pytest.mark.parametrize("damage", [
    "mov", "audio", "multi", "fps", "size", "gray", "codec", "gbrp",
    "yuv444p", "header", "edge", "rounded",
])
def test_resume_checks_video_format_and_timing(
    tmp_path: Path, damage: str,
) -> None:
    root = tmp_path / "recording"
    count = 9 if damage == "edge" else 3
    with closing(_recorder(root, resume=False)) as recorder:
        _record_frames(recorder, count)
        assert recorder.save_episode()
    video = root / REAR_VIDEO
    _write_media(video, count, damage)
    original = video.read_bytes()
    images = _png_contents(root)
    if damage == "header":
        denied = patch("av.open", side_effect=PermissionError("denied"))
        with denied, pytest.raises(RuntimeError, match="Cannot read"):
            _recorder(root, resume=True).close()
        with patch("av.open") as opened:
            streams = opened.return_value.__enter__.return_value.streams
            streams.video = [Mock(codec_context=None)]
            with pytest.raises(RuntimeError, match="No decoder available"):
                _recorder(root, resume=True).close()
        assert video.read_bytes() == original
    _recorder(root, resume=True).close()
    assert _png_contents(root) == images
    if damage == "rounded":
        assert video.read_bytes() == original
    else:
        assert not video.exists()
        saved, = root.rglob("*.mp4.interrupted")
        assert saved.read_bytes() == original


@pytest.mark.parametrize("damage", ["info", "line", "length", "index"])
def test_resume_names_bad_metadata(tmp_path: Path, damage: str) -> None:
    root = _saved_root(tmp_path)
    name = "info.json" if damage == "info" else "episodes.jsonl"
    path = root / "meta" / name
    if damage in ("info", "line"):
        path.write_text("{")
    else:
        episode = json.loads(path.read_text())
        del episode["length" if damage == "length" else "episode_index"]
        path.write_text(json.dumps(episode) + "\n")
    images = _png_contents(root)
    with pytest.raises(ValueError, match=name):
        _recorder(root, resume=True).close()
    assert _png_contents(root) == images


def test_consolidation_releases_only_finished_sources(tmp_path: Path) -> None:
    root = _saved_root(tmp_path)
    with closing(_recorder(root, resume=True)) as recorder:
        recorder.consolidate()
    assert not (root / "images").exists()
    with closing(_recorder(root, resume=True)) as resumed:
        _record_frames(resumed)
        assert resumed.save_episode()
        resumed.wait_for_pending_saves()
        note = next(root.rglob("*.png")).with_name("notes.txt")
        note.write_bytes(b"keep")
        resumed.consolidate()
        assert note.read_bytes() == b"keep"
        assert not list(root.rglob("*.png"))


@pytest.mark.parametrize("name", ["mp_", "parque_", "pending-cleanup"])
def test_camera_name_cannot_create_cleanup_marker(
    tmp_path: Path, name: str
) -> None:
    root = tmp_path / "recording"
    robot = Mock(camera_names=[name], camera_lerobot_key=str)
    with pytest.raises(ValueError, match="Unsafe camera key"):
        Recorder("local/test", str(root), robot_spec=robot).close()
    assert not root.exists()


@pytest.mark.parametrize("field, value", [
    ("chunks_size", 0), ("video_path", None), ("data_path", None),
    ("total_frames", None), ("fps", None), ("fps", 0), ("fps", "30"),
    ("robot_type", None), ("codebase_version", None),
    ("total_chunks", None), ("total_videos", None), ("total_tasks", None),
    ("video_path", "{unknown}.mp4"), ("data_path", "data/x/{.parquet"),
])
def test_resume_names_invalid_info_field(
    tmp_path: Path, field: str, value: str | int | None,
) -> None:
    root = _saved_root(tmp_path)
    path = root / "meta/info.json"
    info = json.loads(path.read_text())
    if value is None and field not in ("video_path", "data_path"):
        del info[field]
    else:
        info[field] = value
    path.write_text(json.dumps(info))
    original = _png_contents(root)
    with pytest.raises(ValueError, match=rf"meta/info\.json.*{field}"):
        _recorder(root, resume=True).close()
    assert _png_contents(root) == original


@pytest.mark.parametrize("damage", ["shift", "size", "crc"])
@pytest.mark.parametrize("mode", ["replay", "batch", "stats"])
def test_recheck_rebuild_sources(
    tmp_path: Path, damage: str, mode: str,
) -> None:
    root = _saved_root(tmp_path)
    with closing(_recorder(root, resume=True)) as recorder:
        folder = root / REAR_IMAGES
        if damage == "shift":
            (folder / "frame_000000.png").rename(folder / "frame_000002.png")
        else:
            _write_media(folder / "frame_000001.png", 1, damage)
        before = _png_contents(root)
        assert len(before) == 4
        with (
            patch.object(recorder.dataset, "encode_episode_videos") as encode,
            pytest.raises(OSError, match=r"rgb2/episode_000000"),
        ):
            if mode == "replay":
                recorder.encode_replay_episode_and_cleanup(0)
            else:
                recorder.consolidate(run_compute_stats=mode == "stats")
        encode.assert_not_called()
    assert _png_contents(root) == before
    assert not list(root.rglob("*.mp4"))


@pytest.mark.parametrize("folder", ["images", ".resume_quarantine"])
@pytest.mark.parametrize("name", ["preview.mp4", "extra.parquet"])
def test_consolidation_names_extra_media(
    tmp_path: Path, folder: str, name: str,
) -> None:
    root = _saved_root(tmp_path)
    original = _png_contents(root)
    with closing(_recorder(root, resume=True)) as recorder:
        extra = root / folder / name
        extra.parent.mkdir(exist_ok=True)
        extra.write_bytes(b"keep")
        with pytest.raises(ValueError, match=name):
            recorder.consolidate()
    assert extra.read_bytes() == b"keep"
    assert _png_contents(root) == original
    assert not (root / FRONT_VIDEO).exists()


def test_resume_checks_video_after_pngs_are_gone(tmp_path: Path) -> None:
    root = _saved_root(tmp_path)
    with closing(_recorder(root, resume=True)) as recorder:
        recorder.consolidate()
    assert not list(root.rglob("*.png"))
    video = root / REAR_VIDEO
    _write_media(video, 2, "pts")
    original = video.read_bytes()
    with pytest.raises(ValueError, match=r"rgb2.*timestamp"):
        _recorder(root, resume=True).close()
    assert video.read_bytes() == original


@pytest.mark.parametrize("parent", ["archive.MP4", "archive.PARQUET"])
def test_uppercase_media_folder(tmp_path: Path, parent: str) -> None:
    root = _saved_root(tmp_path)
    path = root / "meta/info.json"
    info = json.loads(path.read_text())
    info["video_path"] = parent + "/{video_key}/{episode_index:06d}.mp4"
    path.write_text(json.dumps(info))
    with closing(_recorder(root, resume=True)) as recorder:
        recorder.consolidate()
    with closing(_recorder(root, resume=True)) as resumed:
        assert resumed.episode_count == 1
    assert len(list((root / parent).rglob("*.mp4"))) == 2


@pytest.mark.parametrize("name", ["front.mp4", "side.parquet", "front::left"])
def test_rejects_ambiguous_camera_key(tmp_path: Path, name: str) -> None:
    root = tmp_path / "recording"
    key = f"observation.images.{name}"
    features = {key: {"dtype": "image", "shape": (12, 16, 3)}}
    with pytest.raises(ValueError, match="Unsafe camera key"):
        Recorder("local/test", str(root), features=features).close()
    assert not root.exists()


@pytest.mark.parametrize("field", ["dtype", "shape"])
def test_resume_names_bad_camera_field(tmp_path: Path, field: str) -> None:
    root = _saved_root(tmp_path)
    path = root / "meta/info.json"
    info = json.loads(path.read_text())
    del info["features"][REAR_KEY][field]
    path.write_text(json.dumps(info))
    original = _png_contents(root)
    with pytest.raises(ValueError, match=rf"info\.json.*rgb2.*{field}"):
        _recorder(root, resume=True).close()
    assert _png_contents(root) == original


@pytest.mark.parametrize("parent", ["archive.mp4", "archive.parquet"])
def test_reject_media_named_folder(tmp_path: Path, parent: str) -> None:
    root = _saved_root(tmp_path)
    path = root / "meta/info.json"
    info = json.loads(path.read_text())
    info["video_path"] = parent + "/{video_key}/{episode_index:06d}.mp4"
    path.write_text(json.dumps(info))
    with pytest.raises(ValueError, match=parent):
        _recorder(root, resume=True).close()
    assert not (root / parent).exists()


@pytest.mark.parametrize("dtype", ["vidoe", "float32"])
def test_bad_camera_dtype(tmp_path: Path, dtype: str) -> None:
    root = _saved_root(tmp_path)
    path = root / "meta/info.json"
    info = json.loads(path.read_text())
    info["features"][REAR_KEY]["dtype"] = dtype
    path.write_text(json.dumps(info))
    with pytest.raises(ValueError, match=rf"info\.json.*rgb2.*{dtype}"):
        _recorder(root, resume=True).close()


def test_append_after_complete_record_without_newline(tmp_path: Path) -> None:
    root = _saved_root(tmp_path)
    path = root / "meta/episodes.jsonl"
    first = path.read_bytes().rstrip(b"\n")
    path.write_bytes(first)
    with closing(_recorder(root, resume=True)) as recorder:
        _record_frames(recorder)
        assert recorder.save_episode()
        recorder.consolidate()
    assert path.read_bytes().startswith(first + b"\n")
    with closing(_recorder(root, resume=True)) as resumed:
        assert resumed.episode_count == 2


def test_append_checks_custom_training_split(tmp_path: Path) -> None:
    root = _saved_root(tmp_path, 10)
    info = root / "meta/info.json"
    config = json.loads(info.read_text())
    config["data_path"] = "data/custom/train{episode_index:x}.parquet"
    info.write_text(json.dumps(config))
    folder = root / "data/custom"
    folder.mkdir()
    for index, path in enumerate(sorted(root.rglob("*.parquet"))):
        path.rename(folder / f"train{index}.parquet")
    episodes = root / "meta/episodes.jsonl"
    original = episodes.read_bytes()
    with closing(_recorder(root, resume=True)) as recorder:
        _record_frames(recorder)
        with pytest.raises(ValueError, match=r"traina\.parquet"):
            recorder.save_streamed_replay_episode()
    assert episodes.read_bytes() == original
    assert json.loads(info.read_text())["total_episodes"] == 10
    assert len(_png_contents(root)) == 44


def test_consolidation_uses_only_saved_table_order(tmp_path: Path) -> None:
    root = _saved_root(tmp_path, 9)
    info = root / "meta/info.json"
    config = json.loads(info.read_text())
    config["data_path"] = "data/custom/row_{episode_index}.parquet"
    info.write_text(json.dumps(config))
    folder = root / "data/custom"
    folder.mkdir()
    for index, path in enumerate(sorted(root.rglob("*.parquet"))):
        path.rename(folder / f"row_{index}.parquet")
    with closing(_recorder(root, resume=True)) as recorder:
        _record_frames(recorder)
        df = import_module("datasets.data_files")
        lookup = df._get_origin_metadata
        discover = df.get_data_patterns
        with (
            patch.object(df, "_get_origin_metadata", wraps=lookup) as calls,
            patch.object(df, "get_data_patterns", wraps=discover) as scans,
        ):
            assert recorder.save_episode()
            recorder.wait_for_pending_saves()
        calls.assert_not_called()
        scans.assert_not_called()
        recorder.consolidate()
    assert len(list(root.rglob("*.mp4"))) == 20
    assert not list(root.rglob("*.png"))
    with pytest.raises(ValueError, match="episode 10 breaks episode order"):
        _recorder(root, resume=True).close()


def test_resume_matches_saved_timestamps_without_pngs(tmp_path: Path) -> None:
    root = _saved_root(tmp_path)
    with closing(_recorder(root, resume=True)) as recorder:
        recorder.consolidate()
    assert not list(root.rglob("*.png"))
    _shift_timestamps(next(root.rglob("*.parquet")))
    videos = {p: p.read_bytes() for p in root.rglob("*.mp4")}
    reason = r"row 0.*1\.0.*expected 0.*Wrong timestamp for episode 0$"
    with pytest.raises(ValueError, match=reason):
        _recorder(root, resume=True).close()
    assert {p: p.read_bytes() for p in root.rglob("*.mp4")} == videos


def test_resume_preserves_uppercase_extras(tmp_path: Path) -> None:
    root = _saved_root(tmp_path)
    extras = [root / "preview.MP4", root / "extra.PARQUET"]
    for path in extras:
        path.write_bytes(b"keep")
    with closing(_recorder(root, resume=True)) as recorder:
        recorder.consolidate()
    assert all(path.read_bytes() == b"keep" for path in extras)


def test_retry_consolidation_after_table_repair(tmp_path: Path) -> None:
    root = tmp_path / "recording"
    with closing(_recorder(root, resume=False)) as recorder:
        for _ in range(2):
            _record_frames(recorder)
            assert recorder.save_episode()
        recorder.wait_for_pending_saves()
        images = _png_contents(root)
        first, second = sorted(root.rglob("*.parquet"))
        original = first.read_bytes()
        first.write_bytes(second.read_bytes())
        with pytest.raises(ValueError, match="episode_index"):
            recorder.consolidate()
        assert _png_contents(root) == images
        first.write_bytes(original)
        recorder.consolidate()
    assert len(list(root.rglob("*.mp4"))) == 4
    assert not list(root.rglob("*.png"))


def test_saved_backups_need_one_scan(tmp_path: Path) -> None:
    root = _saved_root(tmp_path, 3)
    for index in range(3):
        for camera in (FRONT_VIDEO, REAR_VIDEO):
            video = (root / camera).with_name(f"episode_{index:06d}.mp4")
            _write_media(video, 2)
            backup = tmp_path / f"{index}-{video.parent.name}.mp4"
            backup.hardlink_to(video)
    with closing(_recorder(root, resume=True)) as recorder:
        with patch("os.scandir", wraps=os.scandir) as scans:
            for index in range(3):
                recorder.encode_replay_episode_and_cleanup(index)
        assert not [c for c in scans.call_args_list if c.args[0] == root]
    assert not list(root.rglob("*.png"))


def test_retry_after_one_camera_encoded(tmp_path: Path) -> None:
    root = tmp_path / "recording"
    front, rear = root / FRONT_VIDEO, root / REAR_VIDEO

    def interrupted(index: int) -> None:
        assert index == 0
        _write_media(front, 2)
        raise OSError("interrupted")

    with closing(_recorder(root, resume=False)) as recorder:
        _record_frames(recorder)
        assert recorder.save_episode()
        with (
            patch.object(recorder.dataset, "encode_episode_videos",
                         interrupted),
            pytest.raises(OSError, match="interrupted"),
        ):
            recorder.consolidate()
        images = _png_contents(root)
        _write_media(rear, 2)
        with pytest.raises(ValueError, match=r"already exists.*rgb2"):
            recorder.consolidate()
        assert _png_contents(root) == images
        rear.rename(tmp_path / "unexpected.mp4")
        recorder.consolidate()
    assert front.is_file() and rear.is_file()
    assert not list(root.rglob("*.png"))


def test_replay_rechecks_changed_backup_links(tmp_path: Path) -> None:
    root = _saved_root(tmp_path)
    front, rear = root / FRONT_VIDEO, root / REAR_VIDEO
    for video in (front, rear):
        _write_media(video, 2)
        (tmp_path / video.parent.name).hardlink_to(video)
    images = _png_contents(root)
    with closing(_recorder(root, resume=True)) as recorder:
        rear.unlink()
        rear.hardlink_to(front)
        with pytest.raises(ValueError, match="shares a file"):
            recorder.encode_replay_episode_and_cleanup(0)
    assert _png_contents(root) == images


@pytest.mark.parametrize("suffix", [".jsonl", ".jsonl.tmp"])
def test_resume_rejects_linked_replay_manifest(
    tmp_path: Path, suffix: str,
) -> None:
    root = _saved_root(tmp_path, 2)
    with closing(_recorder(root, resume=True)) as recorder:
        recorder.consolidate()
    video = (root / REAR_VIDEO).with_name("episode_000001.mp4")
    original = video.read_bytes()
    (root / "meta" / f"replay_sources{suffix}").hardlink_to(video)
    with pytest.raises(ValueError, match="replay_sources"):
        _recorder(root, resume=True).close()
    assert video.read_bytes() == original


@pytest.mark.parametrize(
    "name", ["run::backup", "run[1]", "run*", "run?", "run-$TRIAL"],
)
@pytest.mark.parametrize("resume", [False, True])
def test_rejects_ambiguous_recording_root(
    tmp_path: Path, name: str, resume: bool,
) -> None:
    root = tmp_path / name
    if resume:
        _saved_root(tmp_path).rename(root)
    images = _png_contents(root) if resume else {}
    with pytest.raises(ValueError, match="recording root") as caught:
        _recorder(root, resume=resume).close()
    assert name in str(caught.value)
    assert root.exists() == resume
    if resume:
        assert _png_contents(root) == images


def test_relative_file_prefix_is_literal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    root = Path("file:run")
    with closing(_recorder(root, resume=False)) as recorder:
        _record_frames(recorder)
        assert recorder.save_episode()
    assert (root / "data/chunk-000/episode_000000.parquet").is_file()
    assert not (tmp_path / "run").exists()
    with closing(_recorder(root, resume=True)) as recorder:
        assert recorder.episode_count == 1


@pytest.mark.parametrize(
    "folder", ["test", "dev", ".hidden", "__tmp", "run::backup", "run-$TRIAL",
               "train-training-duplicate"],
)
def test_resume_requires_training_tables(tmp_path: Path, folder: str) -> None:
    root = _saved_root(tmp_path)
    info = root / "meta/info.json"
    config = json.loads(info.read_text())
    config["data_path"] = f"data/{folder}/row_{{episode_index:06d}}.parquet"
    info.write_text(json.dumps(config))
    table = root / "data" / folder / "row_000000.parquet"
    table.parent.mkdir()
    next(root.rglob("*.parquet")).rename(table)
    orphan = table.with_name("row_000001.parquet")
    orphan.write_bytes(b"partial")
    with pytest.raises(ValueError) as caught:
        _recorder(root, resume=True).close()
    assert folder in str(caught.value)
    assert orphan.read_bytes() == b"partial"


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


def _descriptor_matches(descriptor: int, target: Path) -> bool:
    try:
        expected = target.stat()
    except FileNotFoundError:
        return False
    return os.path.samestat(os.fstat(descriptor), expected)


@pytest.mark.parametrize("failure", ["flush", "late_change"])
def test_stats_failure_keeps_pngs(tmp_path: Path, failure: str) -> None:
    root = _saved_root(tmp_path, 2)
    original = _png_contents(root)
    stats = root / "meta/stats.json"
    real_fsync = os.fsync
    target = stats if failure == "flush" else stats.parent

    def fail_flush(descriptor: int) -> None:
        matched = _descriptor_matches(descriptor, target)
        if failure == "flush" and matched:
            raise OSError("stats flush failed")
        real_fsync(descriptor)
        if failure == "late_change" and matched:
            stats.write_text("{}")

    error = OSError if failure == "flush" else ValueError
    message = "stats flush failed" if failure == "flush" else r"stats\.json$"
    with (
        closing(_recorder(root, resume=True)) as recorder,
        patch("os.fsync", side_effect=fail_flush),
        pytest.raises(error, match=message),
    ):
        recorder.consolidate(run_compute_stats=True)
    assert _png_contents(root) == original


def test_missing_table_stops_replay_before_encoding(tmp_path: Path) -> None:
    root = _saved_root(tmp_path)
    table = root / "data/chunk-000/episode_000000.parquet"
    original = _png_contents(root)
    assert len(original) == 4

    with closing(_recorder(root, resume=True)) as recorder:
        table.unlink()
        missing = re.escape(f"Missing dataset media: {table}")
        with (
            patch.object(
                recorder.dataset,
                "encode_episode_videos",
                wraps=_bind_video_encoder(recorder.dataset),
            ) as encode,
            pytest.raises(ValueError, match=rf"^{missing}$"),
        ):
            recorder.encode_replay_episode_and_cleanup(0)
        encode.assert_not_called()

    assert _png_contents(root) == original
    assert not list(root.rglob("*.mp4"))


@pytest.mark.parametrize("damage", ["truncated", "corrupt_page"])
def test_unreadable_table_keeps_sources(tmp_path: Path, damage: str) -> None:
    root = _saved_root(tmp_path)
    table = root / "data/chunk-000/episode_000000.parquet"
    original = _png_contents(root)
    assert len(original) == 4

    parquet = import_module("pyarrow.parquet")
    with closing(_recorder(root, resume=True)) as recorder:
        data = bytearray(table.read_bytes())
        if damage == "truncated":
            table.write_bytes(data[:12])
            with pytest.raises(import_module("pyarrow").ArrowInvalid):
                parquet.read_metadata(table)
        else:
            metadata = parquet.read_metadata(table)
            offset = metadata.row_group(0).column(0).data_page_offset
            data[offset : offset + 20] = bytes(20)
            table.write_bytes(data)
            assert parquet.read_metadata(table).equals(metadata)
            with pytest.raises(OSError):
                parquet.read_table(table)
        unreadable = re.escape(f"Cannot read dataset media {table}:")
        with pytest.raises(ValueError, match=rf"^{unreadable}"):
            recorder.encode_replay_episode_and_cleanup(0)

    assert _png_contents(root) == original


@pytest.mark.parametrize("rows", [1, 3], ids=["short", "long"])
def test_wrong_table_length_keeps_sources(tmp_path: Path, rows: int) -> None:
    root = _saved_root(tmp_path)
    relative = Path("data/chunk-000/episode_000000.parquet")
    table = root / relative
    path = re.escape(str(table))
    count_error = rf"{path} has {rows} rows?, expected 2$"
    replay_error = count_error
    if rows == 3:
        replay_error += (
            rf"|{path}: 2 timestamps for 3 rows\. "
            r"Video timestamp mismatch for episode 0 camera "
            r"observation\.images\.rgb[12]$"
        )
    original = _png_contents(root)
    assert len(original) == 4
    other = tmp_path / "other"
    with closing(_recorder(other, resume=False)) as second:
        _record_frames(second, rows)
        assert second.save_episode()

    with closing(_recorder(root, resume=True)) as recorder:
        table.write_bytes((other / relative).read_bytes())
        with pytest.raises(ValueError, match=replay_error):
            recorder.encode_replay_episode_and_cleanup(0)

    assert _png_contents(root) == original
    _assert_resume_rejected_before_load(root, count_error)
    assert _png_contents(root) == original


def test_replay_preserves_sources_when_table_lost_before_cleanup(
    tmp_path: Path,
) -> None:
    root = _saved_root(tmp_path)
    table = root / "data/chunk-000/episode_000000.parquet"
    original = _png_contents(root)

    with closing(_recorder(root, resume=True)) as recorder:
        encode = _bind_video_encoder(recorder.dataset)

        def lose_table(index: int) -> object:
            videos = encode(index)
            table.unlink()
            return videos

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

    assert not table.exists()
    assert _png_contents(root) == original


def _assert_index_rejected(root: Path, match: str) -> None:
    with (
        ExitStack() as cleanup,
        pytest.raises(ValueError, match=match) as error,
    ):
        recorder = _recorder(root, resume=True)
        cleanup.callback(recorder.close)
        recorder.encode_replay_episode_and_cleanup(0)
    table = root / "data/chunk-000/episode_000000.parquet"
    assert str(table) in str(error.value)


def test_replay_rejects_wrong_episode_table(tmp_path: Path) -> None:
    root = _saved_root(tmp_path, count=2)
    first = root / "data/chunk-000/episode_000000.parquet"
    second = root / "data/chunk-000/episode_000001.parquet"
    first.write_bytes(second.read_bytes())
    original = _png_contents(root)
    assert len(original) == len(set(original.values())) == 8

    _assert_index_rejected(root, r"Wrong (?:episode_)?index for episode 0$")
    assert _png_contents(root) == original


INVALID_INDICES = (
    ("frame_index", [0, 0]),
    ("index", [2, 3]),
    ("episode_index", [0, 1]),
)


@pytest.mark.parametrize("column,values", INVALID_INDICES)
def test_replay_rejects_indices_changed_before_resume(
    tmp_path: Path, column: str, values: list[int]
) -> None:
    root = _saved_root(tmp_path)
    with _edit_episode_table(root) as columns:
        columns[column] = values
    original = _png_contents(root)

    _assert_index_rejected(root, rf"Wrong {column} for episode 0$")
    assert _png_contents(root) == original


@pytest.mark.parametrize(
    "column,values",
    [*INVALID_INDICES, ("timestamp", None), ("task_index", [999, 999])],
)
def test_replay_rejects_values_changed_after_resume(
    tmp_path: Path, column: str, values: list[int] | None
) -> None:
    root = _saved_root(tmp_path)
    original = _png_contents(root)
    with closing(_recorder(root, resume=True)) as recorder:
        with _edit_episode_table(root) as columns:
            columns[column] = (
                [time_s + 1 for time_s in columns[column]]
                if values is None else values
            )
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
        _assert_resume_rejected_before_load(root, schema_error)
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
        ((-83,) * 3, "rounded", "rounded", None),
    ],
    ids=["spacing", "absolute", "front", "rear", "both", "valid", "rounded"],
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
            for path in (root / FRONT_VIDEO, root / REAR_VIDEO):
                with av.open(str(path)) as video:
                    assert sum(1 for _ in video.decode(video=0)) == frames
            return

        with pytest.raises(ValueError, match=rf"{error}$"):
            recorder.encode_replay_episode_and_cleanup(0)

    assert _png_contents(root) == original


VECTOR_POSITIONS = ((0, 0), (1, -1))


@pytest.mark.parametrize("frame,component", VECTOR_POSITIONS)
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
    tmp_path: Path,
    column: str,
    bad: float | None,
    reason: str,
    frame: int,
    component: int,
) -> None:
    root = _saved_root(tmp_path)
    original = _png_contents(root)
    with closing(_recorder(root, resume=True)) as recorder:
        with _edit_episode_table(root) as columns:
            columns[column][frame][component] = bad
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


def _record_vector_frame(
    recorder: Recorder, key: str, value: float, component: int
) -> None:
    state = torch.arange(14, dtype=torch.float32).unsqueeze(0)
    action = state.clone()
    if key == "action":
        action[0, component] = value
    else:
        state[0, component] = value
    pixels = torch.zeros((1, 12, 16, 3), dtype=torch.uint8)
    observation = {
        "rgb1_camera_rgb": pixels,
        "rgb2_camera_rgb": pixels,
        "left_arm_joint_pos": state[:, :7],
        "right_arm_joint_pos": state[:, 7:],
    }
    recorder.record_frame(observation, action)


@pytest.mark.parametrize("trailing_frame", [False, True])
@pytest.mark.parametrize("frame,component", VECTOR_POSITIONS)
@pytest.mark.parametrize("mode", ["generation", "replay"])
@pytest.mark.parametrize("key", ["action", "observation.state"])
@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_nonfinite_vector_is_not_published(
    tmp_path: Path,
    mode: str,
    key: str,
    bad: float,
    frame: int,
    component: int,
    trailing_frame: bool,
) -> None:
    root = tmp_path / "recording"
    recorder = _recorder(root, resume=False)
    with patch.object(
        recorder.dataset,
        "save_episode",
        wraps=_bind_episode_publisher(recorder.dataset),
    ) as publish, closing(recorder):
        _record_frames(recorder, n=frame)
        error = f"Nonfinite value in {key} for episode 0 frame {frame}"
        with pytest.raises(ValueError, match=rf"^{re.escape(error)}$"):
            _record_vector_frame(recorder, key, bad, component)
            if trailing_frame:
                _record_vector_frame(recorder, key, 0.0, component)
            if mode == "replay":
                recorder.save_streamed_replay_episode()
            else:
                assert recorder.save_episode()
                recorder.wait_for_pending_saves()

    publish.assert_not_called()
    episodes = root / "meta/episodes.jsonl"
    assert not episodes.exists() or _regular_bytes(episodes) == b""
    info = json.loads((root / "meta/info.json").read_text())
    assert info["total_episodes"] == 0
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
            if not changed and _descriptor_matches(descriptor, table):
                changed = True
                if change == "truncate":
                    table.write_bytes(table.read_bytes()[:12])
                else:
                    replacement = table.with_name("replacement.tmp")
                    replacement.write_bytes(table.read_bytes())
                    replacement.replace(table)

        changed_table = re.escape(
            f"Dataset file changed after validation: {table}"
        )
        with (
            patch("os.fsync", side_effect=alter_after_table_sync),
            pytest.raises(ValueError, match=rf"{changed_table}$"),
        ):
            recorder.encode_replay_episode_and_cleanup(0)
        assert changed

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


def test_late_video_change_preserves_entire_batch(tmp_path: Path) -> None:
    root = _saved_root(tmp_path, 2)
    original = _png_contents(root)
    last = (root / REAR_VIDEO).with_name("episode_000001.mp4")
    real_fsync = os.fsync

    def damage_first_video(descriptor: int) -> None:
        real_fsync(descriptor)
        if _descriptor_matches(descriptor, last):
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


@pytest.mark.parametrize(
    ("file", "damage", "reason"),
    [
        ("episodes.jsonl", b'{}\n{', r"episodes\.jsonl.*2"),
        ("tasks.jsonl", b'{"task":"broken"}', r"tasks\.jsonl.*1"),
        ("info.json", b"{", r"info\.json"),
        ("info.json", b"float", r"info\.json"),
        ("episodes.jsonl", b"bool", r"episodes\.jsonl"),
        ("stats.json", b"{", r"stats\.json"),
    ],
)
def test_replay_names_damaged_metadata(
    tmp_path: Path, file: str, damage: bytes, reason: str,
) -> None:
    root = _saved_root(tmp_path, 2)
    original = _png_contents(root)
    with closing(_recorder(root, resume=True)) as rec:
        path = root / "meta" / file
        if damage == b"float":
            info = json.loads(path.read_text())
            info["total_episodes"] = 2.0
            path.write_text(json.dumps(info))
        elif damage == b"bool":
            first, second = path.read_text().splitlines()
            row = json.loads(first)
            row["episode_index"] = False
            path.write_text(f"{json.dumps(row)}\n{second}\n")
        else:
            path.write_bytes(damage)
        with pytest.raises(ValueError, match=reason):
            rec.encode_replay_episode_and_cleanup(0)
    assert _png_contents(root) == original


def test_replay_rejects_unpublished_next_table(tmp_path: Path) -> None:
    root = _saved_root(tmp_path)
    original = _png_contents(root)
    next_table = root / "data/chunk-000/episode_000001.parquet"
    with closing(_recorder(root, resume=True)) as rec:
        next_table.write_bytes(b"interrupted")
        with pytest.raises(ValueError, match=r"episode_000001\.parquet"):
            rec.encode_replay_episode_and_cleanup(0)
    assert _png_contents(root) == original
    assert next_table.read_bytes() == b"interrupted"


def test_cleanup_waits_for_next_save(tmp_path: Path) -> None:
    root = _saved_root(tmp_path)
    table = root / "data/chunk-000/episode_000000.parquet"
    writing, waiting = Event(), Event()
    lock = Lock()
    with closing(_recorder(root, resume=True)) as rec:
        publish = Mock(wraps=rec.dataset.meta.save_episode)
        sync = os.fsync

        def save(*args: object) -> None:
            writing.set()
            assert waiting.wait(10)
            publish(*args)

        def start_save(fd: int) -> None:
            sync(fd)
            if _descriptor_matches(fd, table):
                _record_frames(rec)
                assert rec.save_episode()
                assert writing.wait(10)

        def acquire() -> None:
            if not lock.acquire(blocking=False):
                waiting.set()
                lock.acquire()

        with (
            patch.object(rec, "_metadata_write_lock") as guard,
            patch.object(rec.dataset.meta, "save_episode", save),
            patch("os.fsync", start_save),
        ):
            guard.__enter__.side_effect = acquire
            guard.__exit__.side_effect = lock.__exit__
            rec.encode_replay_episode_and_cleanup(0)
            rec.wait_for_pending_saves()
        assert not (root / REAR_IMAGES).exists()
        assert len(_png_contents(root)) == 4


@pytest.mark.parametrize("mode", ["inline", "consolidate", "replay"])
def test_literal_percent_in_recording_path(tmp_path: Path, mode: str) -> None:
    other = _saved_root(tmp_path).rename(tmp_path / "100%")
    folder = other / REAR_IMAGES
    first, second = sorted(folder.glob("*.png"))
    first.write_bytes(second.read_bytes())
    original = _png_contents(other)
    root = tmp_path / "100%%"
    with closing(_recorder(root, resume=False)) as recorder:
        _record_frames(recorder)
        assert recorder.save_episode(encode_videos=mode == "inline")
    if mode != "inline":
        with closing(_recorder(root, resume=True)) as resumed:
            if mode == "replay":
                resumed.encode_replay_episode_and_cleanup(0)
            else:
                resumed.consolidate()
            assert resumed.dataset.repo_id == "local/100%%"
    with av.open(str(root / REAR_VIDEO)) as video:
        means = [f.to_rgb().to_ndarray().mean() for f in video.decode()]
    assert means == pytest.approx([245, 235], abs=4)
    assert _png_contents(other) == original


def test_recording_dataset_can_be_pickled(tmp_path: Path) -> None:
    with closing(_recorder(tmp_path / "recording", resume=False)) as rec:
        _record_frames(rec)
        assert rec.save_episode()
        rec.consolidate()
        rec.dataset.stop_image_writer()
        restored = pickle.loads(pickle.dumps(rec.dataset))
        assert restored.num_episodes == 1


def test_wrong_table_type_names_column(tmp_path: Path) -> None:
    root = _saved_root(tmp_path)
    path = next(root.rglob("*.parquet"))
    parquet = import_module("pyarrow.parquet")
    table = parquet.read_table(path)
    index = table.column_names.index("frame_index")
    values = table["frame_index"].cast("int32")
    parquet.write_table(table.set_column(index, "frame_index", values), path)
    reason = r"int32.*expected column frame_index.*int64"
    with pytest.raises(ValueError, match=reason):
        _recorder(root, resume=True).close()


def _assert_camera_videos(
    front: Path, rear: Path, *, reused_front: bool = False
) -> None:
    front_levels = (0, 0) if reused_front else (10, 20)
    cameras = ((front, front_levels), (rear, (245, 235)))
    for path, levels in cameras:
        with av.open(str(path)) as video:
            assert video.metadata["major_brand"] in {"isom", "mp41", "mp42"}
            assert not video.streams.audio
            (stream,) = video.streams.video
            assert (stream.frames, stream.average_rate) == (2, 30)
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
                assert level - 4 <= rgb.min() <= rgb.max() <= level + 4


saved_recording = pytest.fixture(name="root")(_saved_root)


def test_resume_preserves_unreadable_video_on_retry(root: Path) -> None:
    rear = root / REAR_VIDEO
    _write_media(rear, 2, "header")
    original = rear.read_bytes()
    images = _png_contents(root)
    archive = root / ".resume_quarantine" / (REAR_VIDEO + ".interrupted")
    denied = AVPermissionError(errno.EACCES, "access denied")
    for failure in (denied, PermissionError("access denied"), None):
        error = "access denied" if failure else "No decoder available"
        with patch("av.open", side_effect=failure) as opened:
            if failure is None:
                stream = Mock(frames=2, average_rate=30, codec_context=None)
                video = opened.return_value.__enter__.return_value
                video.format.name = "mp4"
                video.metadata = {"major_brand": "isom"}
                video.streams.audio = []
                video.streams.video = [stream]
            with pytest.raises(RuntimeError, match=error):
                _recorder(root, resume=True).close()
        opened.assert_called_once_with(str(rear))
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
@pytest.mark.parametrize("mode", ["batch", "replay", "note"])
def test_resume_rebuilds_invalid_video(
    root: Path, tmp_path: Path, damage: str, cleaned_front: bool, mode: str
) -> None:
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
    names = ("frame_preview.png", "frame_000002.png", "frame_0000001.png")
    extras = {root / REAR_IMAGES / n for n in names if mode == "note"}
    with closing(_recorder(root, resume=True)) as resumed:
        assert resumed.episode_count == 1
        assert not rear.exists()
        assert archived.read_bytes() == original
        assert _png_contents(root) == images
        if mode != "batch":
            note = root / REAR_IMAGES / "notes.txt"
            if mode == "note":
                note.write_bytes(b"keep")
            resumed.encode_replay_episode_and_cleanup(0)
            assert rear.is_file() and front.is_file()
            assert not list(root.rglob("*.png"))
            for path in extras:
                path.write_bytes(b"unrelated")
            with (
                patch("av.open", side_effect=AssertionError) as opened,
                patch.object(resumed.dataset, "encode_episode_videos") as enc,
            ):
                resumed.encode_replay_episode_and_cleanup(0)
            opened.assert_not_called()
            enc.assert_not_called()
            if mode == "note":
                assert note.read_bytes() == b"keep"
                assert all(p.read_bytes() == b"unrelated" for p in extras)
        resumed.consolidate(run_compute_stats=True)
    assert archived.read_bytes() == original
    if cleaned_front:
        assert front.read_bytes() == original_front
    assert set(root.rglob("*.png")) == extras
    assert set(root.rglob("*.mp4")) == {front, rear}
    _assert_camera_videos(front, rear, reused_front=cleaned_front)


@pytest.mark.parametrize("name", ["preview.mp4", "sidecar.parquet", LONG_MP4])
@pytest.mark.parametrize("directory", [False, True])
@pytest.mark.parametrize("extra_dir", EXTRA_DIRS)
def test_cleanup_extra_camera_files(
    root: Path, tmp_path: Path, name: str, extra_dir: str, directory: bool
) -> None:
    relative = Path(name) / ("sentinel" if directory else "")
    folder = root / extra_dir
    (folder / relative).parent.mkdir(parents=True, exist_ok=True)
    (folder / relative).write_bytes(b"extra")
    with closing(_recorder(root, resume=True)) as recorder:
        if extra_dir.endswith("episode_000001"):
            assert not folder.exists()
            folder = root / ".resume_quarantine/images/other"
            folder /= "episode_000001.interrupted"
        images = _png_contents(root)
        with pytest.raises(ValueError, match=re.escape(name)):
            recorder.consolidate(run_compute_stats=True)
        assert (folder / relative).read_bytes() == b"extra"
        assert _png_contents(root) == images
        assert not list((root / "videos").rglob("*.mp4"))
        (folder / name).rename(tmp_path / "moved")
        recorder.consolidate(run_compute_stats=True)
    assert not list(root.rglob("*.png"))
    _assert_camera_videos(root / FRONT_VIDEO, root / REAR_VIDEO)


@pytest.mark.parametrize("relative", [
    "data/chunk-000/preview.parquet",
    "data/chunk-000/train.parquet.bak",
    "videos/chunk-000/other/preview.mp4",
    *(f"{REAR_IMAGES}/{name}{suffix}"
      for name in ("a.mp4.pending-cleanup", "preview.mp_", "sidecar.parque_")
      for suffix in ("", "/sentinel")),
])
def test_extra_media_blocks_load(root: Path, relative: str) -> None:
    extra = root / relative
    extra.parent.mkdir(parents=True, exist_ok=True)
    source = root / "data/chunk-000/episode_000000.parquet"
    table = source.read_bytes()
    payload = table if relative.startswith("data/") else b"extra"
    extra.write_bytes(payload)
    images = _png_contents(root)
    assert len(images) == 4
    marker = relative.startswith("images/")
    reason = "Interrupted cleanup" if marker else "Unexpected dataset"
    name = extra.parent.name if extra.name == "sentinel" else extra.name
    error = rf"{reason} media: .*{re.escape(name)}"
    with patch(DATASET_CLASS) as load, pytest.raises(ValueError, match=error):
        _recorder(root, resume=True).close()
    load.assert_not_called()
    assert extra.read_bytes() == payload
    assert source.read_bytes() == table
    assert _png_contents(root) == images


def _set_video_path(root: Path, template: str) -> None:
    info_path = root / "meta/info.json"
    info = json.loads(info_path.read_text())
    info["video_path"] = template
    info_path.write_text(json.dumps(info))


def _assert_resume_rejected_before_load(root: Path, match: str) -> None:
    with ExitStack() as cleanup, patch(DATASET_CLASS) as loader:
        with pytest.raises(ValueError, match=match):
            cleanup.callback(_recorder(root, resume=True).close)
        loader.assert_not_called()


@pytest.mark.parametrize("template,episodes", [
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
])
def test_resume_rejects_unsafe_video_destinations(
    tmp_path: Path, template: str, episodes: int
) -> None:
    root = _saved_root(tmp_path, episodes)
    _set_video_path(root, template)
    original = _png_contents(root)

    _assert_resume_rejected_before_load(root, "video_path")

    assert _png_contents(root) == original
    assert not list(root.rglob("*.mp4"))


def test_replay_accepts_custom_video_paths(root: Path) -> None:
    _set_video_path(root, "custom/{video_key}/episode_{episode_index:06d}.mp4")

    with closing(_recorder(root, resume=True)) as recorder:
        recorder.encode_replay_episode_and_cleanup(0)

    front = root / "custom/observation.images.rgb1/episode_000000.mp4"
    rear = root / "custom" / REAR_KEY / "episode_000000.mp4"
    assert set(root.rglob("*.mp4")) == {front, rear}
    assert not front.samefile(rear)
    for path in (front, rear):
        assert path.resolve() == path
    _assert_camera_videos(front, rear)
    assert not list(root.rglob("*.png"))


@pytest.mark.parametrize("location", ["images", f"images/{REAR_KEY}"])
def test_linked_images_block_resume(root: Path, location: str) -> None:
    other = _saved_root(root.parent / "other", count=2)
    original = _png_contents(other)
    assert len(original) == 8
    linked = root / location
    linked.rename(root.parent / "saved_images")
    linked.symlink_to(other / location, target_is_directory=True)
    with pytest.raises(ValueError, match="symlink"):
        _recorder(root, resume=True).close()
    assert _png_contents(other) == original
    assert not (root / ".resume_quarantine").exists()


def test_replay_rejects_linked_png_source(root: Path) -> None:
    images = _png_contents(root)
    source = root / REAR_IMAGES / "frame_000001.png"
    backup = root.parent / "backup.png"
    with closing(_recorder(root, resume=True)) as recorder:
        source.replace(backup)
        source.symlink_to(backup)
        error = rf"Unsafe camera image symlink: {re.escape(str(source))}$"
        with pytest.raises(OSError, match=error):
            recorder.encode_replay_episode_and_cleanup(0)

    assert source.is_symlink()
    assert source.readlink() == backup
    assert set(root.rglob("*.png")) == images.keys()
    images[backup] = images.pop(source)
    _assert_files_preserved(images)
    assert len(list((root / REAR_IMAGES).glob("*.png"))) == 2


def test_resume_preserves_committed_numeric_video_name(root: Path) -> None:
    info_path = root / "meta/info.json"
    info = json.loads(info_path.read_text())
    info["video_path"] = info["video_path"].replace("/episode_", "/episode_1")
    info_path.write_text(json.dumps(info))
    videos: dict[Path, bytes] = {}
    for key, mode in (("observation.images.rgb1", "mp41"), (REAR_KEY, "none")):
        video = root / "videos/chunk-000" / key / "episode_1000000.mp4"
        _write_media(video, 2, mode)
        videos[video] = video.read_bytes()
    with closing(_recorder(root, resume=True)) as recorder:
        assert recorder.episode_count == 1
    assert {path: path.read_bytes() for path in videos} == videos
    assert not list((root / ".resume_quarantine").rglob("*.mp4*"))


@pytest.mark.parametrize("partial", [False, True])
def test_shared_video_after_cleanup(root: Path, partial: bool) -> None:
    front, rear = root / FRONT_VIDEO, root / REAR_VIDEO
    _write_media(front, 2)
    _write_media(rear, 2)
    original = front.read_bytes()
    with closing(_recorder(root, resume=True)) as recorder:
        if partial:
            folder = root / "images/observation.images.rgb1/episode_000000"
            for frame in folder.glob("*.png"):
                frame.unlink()
            (folder / "notes.txt").touch()
            (root / REAR_IMAGES / "frame_000000.png").unlink()
        note = root / REAR_IMAGES / "notes.txt"
        note.touch()
        recorder.encode_replay_episode_and_cleanup(0)
        assert not list(root.rglob("*.png"))
        marker = note.rename(note.with_suffix(".mp_"))
        with pytest.raises(ValueError, match="Interrupted cleanup"):
            recorder.encode_replay_episode_and_cleanup(0)
        marker.rename(note)
        rear.unlink()
        os.link(front, rear)
        with pytest.raises(ValueError, match="shares a file"):
            recorder.encode_replay_episode_and_cleanup(0)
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
        _assert_files_preserved(videos)
        rear1.unlink()
        os.link(front0, rear1)
        videos[rear1] = videos[front0]
        with pytest.raises(ValueError, match="shares a file"):
            recorder.encode_replay_episode_and_cleanup(0)

    assert _png_contents(root) == original
    assert os.path.samestat(rear1.lstat(), front0.lstat())
    _assert_files_preserved(videos)


@pytest.mark.parametrize("timing", ["resume", "save"])
def test_linked_info_cannot_redirect_metadata_write(
    root: Path, timing: str
) -> None:
    previous = _png_contents(root)
    info = root / "meta/info.json"
    outside = root.parent / "outside-info.json"
    original = info.read_bytes()
    error = _symlink_error(info)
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

    _assert_files_preserved(previous)
    assert info.readlink() == outside
    assert _regular_bytes(outside) == original


@pytest.mark.parametrize("kind", ["image", "table", "hardlink"])
def test_new_episode_does_not_overwrite_existing_media(
    root: Path, kind: str
) -> None:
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
        error = rf"already exists: {re.escape(str(target))}$"
        with pytest.raises(ValueError, match=error):
            assert recorder.save_episode()
            recorder.wait_for_pending_saves()

    _assert_files_preserved(previous)
    assert _regular_bytes(first) == original
    if kind == "hardlink":
        assert os.path.samestat(first.lstat(), target.lstat())
    else:
        assert _regular_bytes(target) == b"unpublished data"


@pytest.mark.parametrize("template, count, error", [
    ("data/episode_{episode_index:06d}.parquet", 1, TABLE_LAYOUT_ERROR),
    ("data/a/b/row_{episode_index:06d}.parquet", 1, TABLE_LAYOUT_ERROR),
    ("data/a/b/episode_{episode_index:06d}.parquet", 1, TABLE_LAYOUT_ERROR),
    (
        "images/observation.images.rgb1/"
        "episode_{episode_index:06d}/episode.parquet",
        1,
        f"({TABLE_LAYOUT_ERROR}|is inside a reserved folder)",
    ),
    ("data/chunk-000/episode_{episode_index}.parquet", 10,
     "episode 10 breaks episode order"),
    ("videos/{video_key}/{episode_index}.MP4", 1, "video_path.*must end in"),
])
def test_invalid_media_layout(
    tmp_path: Path, template: str, count: int, error: str
) -> None:
    root = _saved_root(tmp_path, count)
    path = root / "meta/info.json"
    info = json.loads(path.read_text())
    field = "data_path" if template.endswith(".parquet") else "video_path"
    info[field] = template
    path.write_text(json.dumps(info))
    tables: dict[Path, bytes] = {}
    if field == "data_path":
        for index in range(count):
            source = root / f"data/chunk-000/episode_{index:06d}.parquet"
            moved = root / template.format(episode_index=index)
            moved.parent.mkdir(parents=True, exist_ok=True)
            tables[moved] = source.read_bytes()
            source.rename(moved)
    original = _png_contents(root)
    if len(tables) == 1:
        (table,) = tables
        error = rf"data_path for episode 0 {error}: {re.escape(str(table))}$"
    _assert_resume_rejected_before_load(root, error)
    assert _png_contents(root) == original
    _assert_files_preserved(tables)
    assert not list(root.rglob("*.mp4"))


@pytest.mark.parametrize("encode_videos", [False, True])
def test_unsaved_episode_rejects_existing_video(
    root: Path, encode_videos: bool
) -> None:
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
        error = rf"already exists: {re.escape(str(future))}$"
        with pytest.raises(ValueError, match=error):
            assert recorder.save_episode(encode_videos=encode_videos)
            recorder.wait_for_pending_saves()

    assert _regular_bytes(future) == original
    images = _png_contents(root)
    assert previous.items() <= images.items()
    assert images.keys() - previous.keys() == expected.keys()
    for path, color in expected.items():
        assert images[path].startswith(b"\x89PNG\r\n\x1a\n")
        assert images[path].endswith(b"\0\0\0\0IEND\xae\x42\x60\x82")
        with av.open(io.BytesIO(images[path]), mode="r") as image:
            codec = image.streams.video[0].codec_context
            assert codec is not None
            codec.options = {"err_detect": "crccheck+explode"}
            (frame,) = image.decode(video=0)
            assert frame.format.name == "rgb24"
            assert (frame.width, frame.height) == (16, 12)
            assert frame.to_ndarray().tobytes() == bytes(color) * (16 * 12)


def test_deferred_save_rejects_late_video(root: Path) -> None:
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
    assert set(root.rglob("*.mp4")) == {future}
    assert future.read_bytes() == original_video
    assert _png_contents(root) == images


@pytest.mark.parametrize("case, denied", [
    ("parent", 0), ("symlink", 0), ("quarantine", 0), ("replay-ancestor", 0),
    ("replay-parent", 0), ("replay-symlink", 0), ("later-parent", 0),
    *((case, bit) for case in DENIED_CASES for bit in (os.W_OK, os.X_OK)),
])
def test_blocked_video(tmp_path: Path, case: str, denied: int) -> None:
    count = 2 if case == "later-parent" else 1
    root = _saved_root(tmp_path, count)
    video = root / REAR_VIDEO
    if count == 2:
        info = root / "meta/info.json"
        config = json.loads(info.read_text())
        config["video_path"] = "videos/{episode_index}/{video_key}/clip.mp4"
        info.write_text(json.dumps(config))
        video = root / "videos/1" / REAR_KEY / "clip.mp4"
    images = _png_contents(root)
    assert len(images) == 4 * count
    extra = tmp_path / "outside/extra.mp4"
    extra.parent.mkdir()
    extra.write_bytes(b"keep")
    os.utime(extra.parent, ns=(0, 0))
    access = os.access

    def allowed(path: Path, mode: int) -> bool:
        if path == video.parent and mode & denied:
            return False
        return access(path, mode)

    with closing(_recorder(root, resume=True)) as rec:
        parent = case.endswith("parent")
        folder = video.parent.parent if parent else video.parent
        if not case.endswith(("new-denied", "ancestor")):
            folder.mkdir(parents=True, exist_ok=True)
        if parent:
            video.parent.write_bytes(b"keep")
            error = pytest.raises(NotADirectoryError, match=REAR_KEY)
        elif denied:
            error = pytest.raises(PermissionError, match=REAR_KEY)
        else:
            name = ".resume_quarantine" if case == "quarantine" else "videos"
            if case.endswith("symlink"):
                video.symlink_to(extra)
            else:
                (root / name).symlink_to(extra.parent)
            error = pytest.raises(ValueError, match="symlink")
        with (
            patch("os.access", allowed) if denied else nullcontext(),
            patch.object(rec.dataset, "encode_episode_videos") as enc,
            error,
        ):
            if case.startswith("replay"):
                rec.encode_replay_episode_and_cleanup(0)
            else:
                rec.consolidate(run_compute_stats=True)
        enc.assert_not_called()
    expected = {video} if case.endswith("symlink") else set[Path]()
    assert set(root.rglob("*.mp4")) == expected
    if case.endswith("symlink"):
        assert video.readlink() == extra
    if parent:
        assert video.parent.read_bytes() == b"keep"
    assert extra.parent.stat().st_mtime_ns == 0
    assert list(extra.parent.iterdir()) == [extra]
    assert extra.read_bytes() == b"keep"
    assert _png_contents(root) == images


@pytest.mark.parametrize("kind", ["table", "image", "video"])
def test_cleanup_in_child_process(tmp_path: Path, kind: str) -> None:
    root = tmp_path / "recording"
    with closing(_recorder(root, resume=False)) as rec:
        for length in ((2, 3) if kind == "table" else (2,)):
            _record_frames(rec, length)
            assert rec.save_episode()
    original = _png_contents(root)
    assert len(original) == (10 if kind == "table" else 4)
    flags = ["-O"] if kind == "table" else []
    child = f"""
from pathlib import Path
from runpy import run_path
from sys import argv
run_path(argv[1])[{_check_cleanup.__name__!r}](Path(argv[2]), argv[3])
print("Cleanup rejected")
"""
    result = subprocess.run(
        [sys.executable, *flags, "-c", child, __file__, str(root), kind],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True, text=True, timeout=30, check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "Cleanup rejected" in result.stdout
    if kind == "table":
        assert _png_contents(root) == original
        assert not list(root.rglob("*.mp4"))


def _check_cleanup(root: Path, kind: str) -> None:
    with closing(_recorder(root, resume=True)) as rec:
        if kind == "table":
            (root / "data/chunk-000/episode_000000.parquet").unlink()
            reason = r"Missing dataset media: .*episode_000000[.]parquet"
            with pytest.raises(ValueError, match=reason):
                rec.consolidate(run_compute_stats=False)
            return
        if kind == "image":
            path = root / REAR_IMAGES / "frame_000001.png"
            path.unlink()
            error = pytest.raises(OSError, match="Expected a regular file")
        else:
            path = root / REAR_VIDEO
            error = pytest.raises(ValueError, match="must be a regular file")
            path.parent.mkdir(parents=True, exist_ok=True)
        images = _png_contents(root)
        os.mkfifo(path)
        with patch.object(rec.dataset, "encode_episode_videos") as enc, error:
            rec.encode_replay_episode_and_cleanup(0)
        enc.assert_not_called()
    assert path.is_fifo()
    assert not any(p != path for p in root.rglob("*.mp4"))
    assert {p for p in root.rglob("*.png") if p != path} == images.keys()
    assert {p: p.read_bytes() for p in images} == images


@pytest.mark.parametrize("key", ["info.json", "episodes.jsonl", "tasks.jsonl"])
def test_metadata_change_during_sync_keeps_pngs(root: Path, key: str) -> None:
    original = _png_contents(root)
    metadata = root / "meta" / key
    changed = Event()
    real_fsync = os.fsync

    def truncate_after_sync(descriptor: int) -> None:
        real_fsync(descriptor)
        if _descriptor_matches(descriptor, metadata):
            metadata.write_bytes(b"{}")
            changed.set()

    with (
        closing(_recorder(root, resume=True)) as recorder,
        patch("os.fsync", side_effect=truncate_after_sync),
        pytest.raises(ValueError, match=rf"validation: .*{re.escape(key)}"),
    ):
        recorder.encode_replay_episode_and_cleanup(0)
    assert changed.is_set()
    assert _png_contents(root) == original


def _link_front_video_backup(root: Path) -> None:
    _write_media(root / FRONT_VIDEO, 2)
    (root.parent / "backup.mp4").hardlink_to(root / FRONT_VIDEO)


@pytest.mark.parametrize("replay", [False, True])
@pytest.mark.parametrize("relative", [
    "videos/chunk-000/other/preview.mp4", "data/chunk-000/train.parquet.bak",
    "videos/chunk-000/other/preview.parquet", "videos/preview.mp4",
])
def test_reject_extra_media(root: Path, relative: str, replay: bool) -> None:
    with _preserve_pngs(root) as recorder:
        extra = root / relative
        extra.parent.mkdir(parents=True, exist_ok=True)
        extra.write_bytes(b"extra")
        if replay:
            _link_front_video_backup(root)
        message = "Unexpected dataset media: " + re.escape(str(extra))
        with pytest.raises(ValueError, match=message):
            if replay:
                recorder.encode_replay_episode_and_cleanup(0)
            else:
                recorder.consolidate(run_compute_stats=True)

    assert extra.read_bytes() == b"extra"
    if not replay:
        assert not any((root / v).exists() for v in (FRONT_VIDEO, REAR_VIDEO))


@pytest.mark.parametrize("target", [
    "data/chunk-000/episode_000000.parquet", FRONT_VIDEO,
    "meta/info.json", "meta/episodes.jsonl", "meta",
])
def test_sync_failure_preserves_pngs(root: Path, target: str) -> None:
    real_fsync = os.fsync

    def fail_sync(descriptor: int) -> None:
        if _descriptor_matches(descriptor, root / target):
            raise OSError(f"cannot flush {root / target}")
        real_fsync(descriptor)

    with _preserve_pngs(root) as recorder:
        for video in (root / FRONT_VIDEO, root / REAR_VIDEO):
            _write_media(video, 2)
        error = pytest.raises(OSError, match="cannot flush")
        with patch("os.fsync", fail_sync), error:
            recorder.encode_replay_episode_and_cleanup(0)


def _cleanup_relative_root(root: Path) -> None:
    os.chdir(root.parent)
    _clean_recording(Path(root.name))


def _clean_recording(root: Path) -> None:
    with closing(_recorder(root, resume=True)) as recorder:
        recorder.encode_replay_episode_and_cleanup(0)
    assert not list(root.rglob("*.png"))
    assert len(list(root.rglob("*.mp4"))) == 2


def test_replay_accepts_integral_float_fps(root: Path) -> None:
    info_path = root / "meta/info.json"
    info = json.loads(info_path.read_text())
    info["fps"] = 30.0
    info_path.write_text(json.dumps(info))
    for video in (root / FRONT_VIDEO, root / REAR_VIDEO):
        _write_media(video, 2)
    _clean_recording(root)


def _save_during_sync(root: Path) -> None:
    next_table = root / "data/chunk-000/episode_000001.parquet"
    sync = os.fsync
    with closing(_recorder(root, resume=True)) as recorder:
        def save_next(fd: int) -> None:
            sync(fd)
            if _descriptor_matches(fd, root / FRONT_VIDEO):
                _record_frames(recorder)
                assert recorder.save_episode()
                recorder.wait_for_pending_saves()

        with patch("os.fsync", save_next):
            recorder.encode_replay_episode_and_cleanup(0)
        assert next_table.is_file()
        assert len(_png_contents(root)) == 4
        recorder.encode_replay_episode_and_cleanup(1)

    assert next_table.is_file()
    assert not list(root.rglob("*.png"))


def _save_during_cleanup(root: Path) -> None:
    waiting = Event()
    lock = Lock()
    rmdir = Path.rmdir
    with closing(_recorder(root, resume=True)) as recorder:
        publish = Mock(wraps=_bind_episode_publisher(recorder.dataset))

        def acquire() -> None:
            if not lock.acquire(blocking=False):
                waiting.set()
                lock.acquire()

        def remove(folder: Path) -> None:
            if folder == root / REAR_IMAGES:
                _record_frames(recorder)
                assert recorder.save_episode()
                assert waiting.wait(10)
                publish.assert_not_called()
            rmdir(folder)

        with (
            patch.object(recorder, "_metadata_write_lock") as guard,
            patch.object(recorder.dataset, "save_episode", publish),
            patch.object(Path, "rmdir", remove),
        ):
            guard.__enter__.side_effect = acquire
            guard.__exit__.side_effect = lock.__exit__
            recorder.encode_replay_episode_and_cleanup(0)
            recorder.wait_for_pending_saves()
        publish.assert_called_once()
        assert not (root / REAR_IMAGES).exists()
        assert len(_png_contents(root)) == 4


def _manifest_fifo_at_open(root: Path) -> None:
    manifest = root / "meta/replay_sources.jsonl"
    real_open = os.open

    def swap(path: str, flags: int, mode: int) -> int:
        os.mkfifo(path)
        return real_open(path, flags, mode)

    with patch("os.open", swap), pytest.raises(OSError) as error:
        _replay_manifest(manifest, 1, [0])
    assert error.value.errno == errno.ENXIO


def _video_fifo_during_sync(root: Path) -> None:
    with _preserve_pngs(root) as recorder:
        front = root / FRONT_VIDEO
        for video in (front, root / REAR_VIDEO):
            _write_media(video, 2)
        real_fsync = os.fsync

        def replace_after_metadata_sync(descriptor: int) -> None:
            real_fsync(descriptor)
            synced = _descriptor_matches(descriptor, root / "meta/info.json")
            if synced and not front.is_fifo():
                front.unlink()
                os.mkfifo(front)
                signal.alarm(3)

        error = f"Camera video changed after validation: {front}"
        change = patch("os.fsync", replace_after_metadata_sync)
        with change, pytest.raises(ValueError, match=re.escape(error)):
            recorder.encode_replay_episode_and_cleanup(0)
        signal.alarm(0)
        assert front.is_fifo()


@pytest.mark.parametrize("check,timeout", [
    (_cleanup_relative_root, 30), (_save_during_sync, 45),
    (_save_during_cleanup, 45), (_video_fifo_during_sync, 30),
    (_manifest_fifo_at_open, 30),
])
def test_replay_cleanup_in_subprocess(
    root: Path, check: Callable[[Path], None], timeout: int
) -> None:
    process = get_context("spawn").Process(target=check, args=(root,))
    process.start()
    process.join(timeout)
    if process.is_alive():
        process.kill()
        process.join()
        pytest.fail(f"Blocked in {check.__name__}")
    assert process.exitcode == 0


def test_replay_rejects_changed_episode_metadata(root: Path) -> None:
    with _preserve_pngs(root) as recorder:
        info_path = root / "meta/info.json"
        info = json.loads(info_path.read_text())
        info["total_episodes"] = 2
        info_path.write_text(json.dumps(info))
        with pytest.raises(ValueError, match=r"info.json|episodes.jsonl"):
            recorder.encode_replay_episode_and_cleanup(0)


@pytest.mark.parametrize("directory", [False, True])
def test_rescan_needs_other_table(tmp_path: Path, directory: bool) -> None:
    root = _saved_root(tmp_path, 2)
    with _preserve_pngs(root, 2) as recorder:
        other = root / "data/chunk-000/episode_000001.parquet"
        other.unlink()
        _link_front_video_backup(root)
        if directory:
            other.mkdir()
            _write_media(root / REAR_VIDEO, 2)
        error = "not a regular file" if directory else "Missing dataset media"
        message = f"{error}: {re.escape(str(other))}"
        with pytest.raises(ValueError, match=message):
            recorder.encode_replay_episode_and_cleanup(0)


def test_changed_video_blocks_consolidation(root: Path) -> None:
    with _preserve_pngs(root) as recorder:
        real_consolidate = recorder.dataset.consolidate
        video = root / FRONT_VIDEO
        message = f"Dataset media changed after validation: {video}"

        def corrupt_video(**options: bool) -> None:
            real_consolidate(**options)
            video.write_bytes(b"video changed")

        change = patch.object(recorder.dataset, "consolidate", corrupt_video)
        with change, pytest.raises(ValueError, match=re.escape(message)):
            recorder.consolidate(run_compute_stats=True)


def _replay_manifest(path: Path, count: int, ids: list[int]) -> int:
    env = Mock(num_envs=2, device="cpu")
    env.observation_manager.compute.return_value = {"policy": {}}
    recorder = env.lerobot_recorder
    recorder._discard_first_n_frames = recorder._discard_last_n_frames = 0
    source = Mock()
    episode = source.load_episode.return_value
    episode.data = {"actions": torch.zeros(1, 14)}
    episode.get_action.return_value = episode.data["actions"][0]
    episode.get_initial_state.return_value = {}
    recorder.episode_count = count
    return replay_state_batches(
        env, Mock(), source, DEMOS, ids, [], Mock(), manifest_path=path
    )


def _validate_saved_replay(root: Path, count: int = 1) -> None:
    actions = torch.tensor([[10.0], [20.0]]).expand(2, 14)
    source = Mock()
    source.load_episode.return_value.data = {"actions": actions}
    ids = list(range(count))
    validate_replay_prefix(root, source, DEMOS, ids, count, 0, 0)


@pytest.mark.parametrize("link", [os.symlink, os.link])
@pytest.mark.parametrize("operation", ["repair", "create", "resume", "append"])
def test_manifest_preserves_linked_video(
    root: Path, link: Callable[[Path, Path], None], operation: str
) -> None:
    _clean_recording(root)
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
        ids = [0] if operation == "append" else []
        with pytest.raises(ValueError, match=error):
            _replay_manifest(manifest, int(operation != "create"), ids)
    assert front.read_bytes() == original


@pytest.mark.parametrize("count", [0, 1])
def test_manifest_linked_at_open(tmp_path: Path, count: int) -> None:
    manifest = tmp_path / "replay_sources.jsonl"
    manifest.write_bytes(b"keep")
    backup = tmp_path / "backup"
    real_open = os.open

    def link_at_open(path: str, flags: int, mode: int) -> int:
        backup.hardlink_to(path)
        return real_open(path, flags, mode)

    error = pytest.raises(ValueError, match="private regular file")
    with patch("os.open", link_at_open), error:
        _replay_manifest(manifest, count, [0])
    assert backup.read_bytes() == manifest.read_bytes() == b"keep"


@pytest.mark.parametrize("failure", [
    "getxattr", "fchown", "fchmod", "mode", "file", "replace", "dir",
])
def test_retry_manifest_repair(root: Path, failure: str) -> None:
    manifest = root / "meta/replay_sources.jsonl"
    row = MANIFEST_ROW.encode()
    complete = row + b"\n"
    manifest.write_bytes(row)
    manifest.chmod(0o640)
    stale = root / "meta/.replay_sources.jsonl.stale.tmp"
    stale.write_bytes(b"keep")
    sync = os.fsync
    name = str(manifest) if failure == "getxattr" else None
    fault_error = OSError(errno.EIO, "interrupted", name)

    def interrupt(fd: int) -> None:
        directory = _descriptor_matches(fd, manifest.parent)
        if failure == ("dir" if directory else "file"):
            raise fault_error
        sync(fd)

    if failure == "mode":
        fault = patch("os.fchmod")
    elif failure in {"dir", "file"}:
        fault = patch("os.fsync", interrupt)
    else:
        fault = patch(f"os.{failure}", side_effect=fault_error)
    error = PermissionError if failure == "mode" else OSError
    message = "Cannot preserve" if failure == "mode" else "interrupted"
    with fault, pytest.raises(error, match=message) as caught:
        _validate_saved_replay(root)
    expected = errno.EPERM if failure == "mode" else errno.EIO
    assert caught.value.errno == expected
    target = Path(caught.value.filename)
    if failure == "dir":
        assert target == manifest.parent
    elif failure in {"getxattr", "mode"}:
        assert target == manifest
    else:
        assert target.parent == manifest.parent
        assert target.match(".replay_sources.jsonl.*.tmp")
    assert manifest.read_bytes() == (complete if failure == "dir" else row)
    assert manifest.stat().st_mode & 0o777 == 0o640
    assert list(stale.parent.glob(".replay_sources.jsonl.*.tmp")) == [stale]
    _validate_saved_replay(root)
    assert manifest.read_bytes() == complete
    assert manifest.stat().st_mode & 0o777 == 0o640
    assert stale.read_bytes() == b"keep"


@pytest.mark.parametrize("inherit", [False, True])
def test_manifest_acl(root: Path, inherit: bool) -> None:
    path = root / "meta/replay_sources.jsonl"
    path.write_text(MANIFEST_ROW)
    access = "system.posix_acl_access"
    key = "system.posix_acl_default" if inherit else access
    entries = [(1, 6, -1), (2, 4, 42), (4, 0, -1), (16, 4, -1), (32, 0, -1)]
    acl = pack("<I", 2) + b"".join(pack("<HHi", *e) for e in entries)
    try:
        if inherit and access in os.listxattr(path):
            os.removexattr(path, access)
        os.setxattr(path.parent if inherit else path, key, acl)
    except OSError as exc:
        if exc.errno != errno.ENOTSUP:
            raise
        pytest.skip("Filesystem does not support POSIX ACLs")
    operation = "os.removexattr" if inherit else "os.setxattr"
    fault = patch(operation, side_effect=OSError(errno.EIO, "ACL", 7))
    with fault, pytest.raises(OSError) as caught:
        _validate_saved_replay(root)
    assert Path(caught.value.filename).match(".replay_sources.jsonl.*.tmp")
    _validate_saved_replay(root)
    if inherit:
        assert access not in os.listxattr(path)
    else:
        assert os.getxattr(path, access) == acl


def test_manifest_without_acl_support(root: Path) -> None:
    path = root / "meta/replay_sources.jsonl"
    path.write_text(MANIFEST_ROW)
    error = OSError(errno.ENOTSUP, "unsupported")
    with patch("os.getxattr", side_effect=error):
        _validate_saved_replay(root)
    assert path.read_text() == MANIFEST_ROW + "\n"


def test_repair_preserves_occupied_temporary_path(root: Path) -> None:
    existing = root / "meta/.replay_sources.jsonl.old.tmp"
    existing.write_bytes(b"keep")
    fault = patch("simscale.utils.replay.uuid4", return_value=Mock(hex="old"))
    with fault, pytest.raises(FileExistsError):
        _validate_saved_replay(root)
    assert existing.read_bytes() == b"keep"


def test_manifest_rejects_linked_parent(tmp_path: Path) -> None:
    directory = tmp_path / "linked"
    directory.symlink_to(tmp_path)
    manifest = directory / "replay_sources.jsonl"
    with pytest.raises(ValueError, match="manifest is linked"):
        _replay_manifest(manifest, 0, [])
    assert not manifest.exists()


@pytest.mark.parametrize("state", ["complete", "empty", "no_newline", "short"])
@pytest.mark.parametrize("mode", [0o400, 0o600, 0o660])
def test_resume_manifest(tmp_path: Path, state: str, mode: int) -> None:
    count = 2 if state == "short" else 1
    root = _saved_root(tmp_path, count)
    manifest = root / "meta/replay_sources.jsonl"
    row = "" if state == "empty" else MANIFEST_ROW
    manifest.write_text(row + "\n" if state in {"complete", "short"} else row)
    manifest.chmod(mode)
    before = manifest.stat()
    _validate_saved_replay(root, count)
    deny = Mock(side_effect=PermissionError)
    with patch("os.open", deny), patch.object(Path, "open", deny):
        assert _replay_manifest(manifest, count, []) == 0
    if state == "complete":
        assert os.path.samestat(before, manifest.stat())
    assert manifest.stat().st_mode == before.st_mode
    assert manifest.read_bytes().endswith(b"\n")
    rows = [json.loads(line) for line in manifest.read_text().splitlines()]
    assert [r["episode_index"] for r in rows] == list(range(count))
    assert [r["source_episode_id"] for r in rows] == list(range(count))
    assert [r["source_episode_name"] for r in rows] == DEMOS[:count]


def test_replay_writes_then_appends_manifest(tmp_path: Path) -> None:
    manifest = tmp_path / "replay_sources.jsonl"
    manifest.write_text("stale\n")
    assert _replay_manifest(manifest, 0, [1]) == 1
    assert _replay_manifest(manifest, 1, [0]) == 1
    rows = [json.loads(line) for line in manifest.read_text().splitlines()]
    assert [row["episode_index"] for row in rows] == [0, 1]
    assert [row["source_episode_id"] for row in rows] == [1, 0]
    assert [row["source_episode_name"] for row in rows] == ["demo_1", "demo_0"]
