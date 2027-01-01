import errno
import io
import json
import os
import pickle
import re
import select
import signal
import subprocess
import sys
import traceback
import weakref
from collections.abc import Callable, Generator
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing, contextmanager, nullcontext
from fractions import Fraction
from functools import partial, partialmethod
from importlib import import_module
from multiprocessing import get_context
from pathlib import Path
from shutil import copytree
from struct import pack
from threading import Event, Lock
from types import SimpleNamespace
from typing import Any
from unittest.mock import DEFAULT, Mock, patch

import av
import numpy as np
import pytest
import torch
from av.error import PermissionError as AVPermissionError
from PIL import Image
from torch.utils.data import DataLoader

from simscale.datasets.lerobot import LeRobotDataset
from simscale.utils.recorders import LeRobotRecorderManager as Recorder
from simscale.utils.recorders import RecordingDataset
from simscale.utils.replay import replay_state_batches, validate_replay_prefix
from simscale.utils.video_tools import find_working_video_tools as find_tools
from simscale.utils.video_tools import working_video_tools_on_path as on_path

BASE_STATS: dict[str, dict[str, list[float]]] = {
    key: dict.fromkeys(("mean", "std", "min", "max"), [1.0] * n)
    for key, n in [("action", 14), ("observation.state", 14), ("timestamp", 1)]
}
ACTION_STATS = json.dumps(BASE_STATS)
NEXT_TABLE = "data/chunk-000/episode_000001.parquet"
DEMOS = ["demo_0", "demo_1"]
MANIFEST_ROW = json.dumps({
    "episode_index": 0, "source_episode_id": 0, "rendered_frames": 3,
    "source_episode_name": "demo_0", "retained_frames": 2,
})
SECOND_ROW = dict(json.loads(MANIFEST_ROW), episode_index=1,
                  source_episode_id=1, source_episode_name="demo_1")
LINE_1 = MANIFEST_ROW.encode() + b"\n"
LINE_2 = json.dumps(SECOND_ROW).encode()
INVALID_PNG_FORMATS = ("gray", "rgba", "rgb48be", "pal8")
BAD_IMAGES = ("payload", "crc", "size", *INVALID_PNG_FORMATS)
DATASET_CLASS = "simscale.utils.recorders.RecordingDataset"
LONG_MP4 = "a" * 236 + ".mp4"
SOURCES = ("truncated", "gap", "extra", "none", "missing", *BAD_IMAGES)
ENC = {"gray": "jpeg2000", "codec": "jpeg2000", "gbrp": "libx264rgb"}
BAD_TASK_IDS = [[-1], [1], [False], [0.0], [0, 0], [0, False], [0, 0.0]]
VIDEO_ERRORS = {
    "audio": "stream counts", "multi": "stream counts",
    "packet": "Decoded|Cannot decode|Corrupt", "short": "reports",
    "corrupt": "Decoded|Cannot decode|Corrupt", "edge": "timestamp",
    "size": "32x24", "fps": "fps", "pts": "timestamp", "mov": "qt",
    "gray": "gray", "gbrp": "gbrp", "codec": "jpeg2000", "yuv444p": "yuv444p",
}
FIRST_TABLE = "data/chunk-000/episode_000000.parquet"
REAR_KEY = "observation.images.rgb2"
REAR_VIDEO = f"videos/chunk-000/{REAR_KEY}/episode_000000.mp4"
REAR_IMAGES = f"images/{REAR_KEY}/episode_000000"
REAR_FRAME = f"{REAR_IMAGES}/frame_000001.png"
FRONT_VIDEO = "videos/chunk-000/observation.images.rgb1/episode_000000.mp4"
TABLE_LAYOUT_ERROR = re.escape("must match data/*/*.parquet")
DENIED_CASES = ("denied", "new-denied", "replay-denied", "replay-new-denied")
EXTRA_DIRS = (REAR_IMAGES, "images/other", "images/other/episode_000001")


def _recorder(root: Path, *, resume: bool, fps: float = 30) -> Recorder:
    robot = Mock(camera_names=["rgb1", "rgb2"], camera_lerobot_key=str)
    return Recorder(
        f"local/{root.name}", str(root), robot_spec=robot, resume=resume,
        base_width=16, base_height=12, fps=fps,
    )


def _record_frames(
    rec: Recorder, n: int = 2, *, batched: bool = False
) -> None:
    if batched:
        rec.start_streamed_replay_batch([0, 1])
    else:
        rec.start_recording()
    for index in range(n):
        values = torch.arange(2 if batched else 1) * 60 + 10 * (index + 1)
        joints = values.float().view(-1, 1).repeat(1, 14)
        levels = values.byte() + 16 * rec.episode_count
        pixels = levels.view(-1, 1, 1, 1).expand(-1, 12, 16, 3)
        rec.record_frame({
            "rgb1_camera_rgb": pixels, "rgb2_camera_rgb": 255 - pixels,
            "left_arm_joint_pos": joints[:, :7],
            "right_arm_joint_pos": joints[:, 7:],
        }, joints)
        if batched and index == 0:
            rec.flush_replay_frames(env_ids=[1])


def _record_second_environment(rec: Recorder) -> None:
    arm = torch.full((2, 7), 49.0)
    rgb = torch.full((2, 12, 16, 3), 49, dtype=torch.uint8)
    rec.record_frame({"rgb1_camera_rgb": rgb, "rgb2_camera_rgb": rgb,
                      "left_arm_joint_pos": arm, "right_arm_joint_pos": arm},
                     arm.repeat(1, 2), env_ids=[1])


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


@pytest.mark.parametrize("dtype,value,reason", [
    ("bool", torch.nan, "Nonfinite"), ("float", 1e40, "Nonfinite"),
    ("int32", 3e9, "Invalid integer"), ("uint8", -1, "Invalid integer"),
    ("int64", 1.5, "Invalid integer"), ("bool", 0.5, "Invalid boolean")])
def test_bad_action(
    tmp_path: Path, dtype: str, value: float, reason: str) -> None:
    features = {"action": {"shape": (14,), "dtype": dtype, "names": None}}
    rec = Recorder("local/test", str(tmp_path / "run"), features=features)
    with closing(rec), pytest.raises(ValueError, match=rf"{reason}.*action"):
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
        blocked = root / REAR_FRAME
        blocked.parent.mkdir(parents=True, exist_ok=True)
        blocked.write_bytes(b"occupied")
        with pytest.raises(ValueError, match=r"frame_000001\.png"):
            recorder.save_streamed_replay_episode()
        assert blocked.read_bytes() == b"occupied"
        assert not (root / "meta/episodes.jsonl").exists()
        blocked.rename(tmp_path / "previous.png")
        probe = "tempfile.NamedTemporaryFile"
        denied = patch(probe, side_effect=PermissionError)
        with denied, pytest.raises(PermissionError):
            recorder.flush_replay_frames(env_ids=[0])
        if not batched:
            _record_second_environment(recorder)
            with pytest.raises(ValueError, match="one environment"):
                recorder.save_streamed_replay_episode()
            assert len(vars(recorder)["_episode_frames"][1]) == 1
            recorder.discard_episode(1)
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
    fps = {"fps": "60", "ntsc": "30000/1001"}.get(damage, "30")
    ffmpeg = find_tools() / "ffmpeg"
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
    elif damage in ("packet", "corrupt"):
        with av.open(str(path)) as video:
            last = [p for p in video.demux(video=0) if p.size][-1]
        assert last.pos is not None
        tail = b"" if damage == "packet" else bytes(last.size)
        path.write_bytes(path.read_bytes()[:last.pos] + tail)


@contextmanager
def _edit_episode_table(
    root: Path, table_path: str = FIRST_TABLE,
) -> Generator[dict[str, list[Any]]]:
    arrow = import_module("pyarrow")
    parquet = import_module("pyarrow.parquet")
    path = root / table_path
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


def _saved_episode_files(root: Path) -> dict[Path, bytes]:
    table = root / FIRST_TABLE
    metadata = ("info.json", "episodes.jsonl", "tasks.jsonl")
    files = (table, *(root / "meta" / name for name in metadata))
    return _png_contents(root) | {path: _regular_bytes(path) for path in files}


def _symlink_error(path: Path) -> str:
    return rf"goes through a symlink: {re.escape(str(path))}$"


def _hardlink_error(first: Path, other: Path) -> str:
    a, b = re.escape(str(first)), re.escape(str(other))
    pair = f"{a} shares a file with {b}|{b} shares a file with {a}"
    return rf"^Camera video ({pair})\Z"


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


@pytest.fixture
def playback_root(tmp_path: Path) -> Path:
    root = tmp_path / "recording"
    with closing(_recorder(root, resume=False)) as recorder:
        _record_frames(recorder)
        assert recorder.save_streamed_replay_episode()
    return root


def test_lerobot_camera_playback(playback_root: Path) -> None:
    dataset = RecordingDataset(
        "local/recording", playback_root, local_files_only=True,
    )
    assert len(dataset) == 2
    for index, level in enumerate((10, 20)):
        sample = dataset[index]
        levels = {"observation.images.rgb1": level, REAR_KEY: 255 - level}
        for key, expected in levels.items():
            frame = sample[key]
            assert frame.shape == (3, 12, 16)
            assert frame.dtype == torch.float32
            assert frame.mean().item() * 255 == pytest.approx(expected, abs=4)


@pytest.mark.skipif(not hasattr(os, "fork"), reason="requires fork")
def test_lerobot_camera_fork_after_preview(playback_root: Path) -> None:
    dataset = LeRobotDataset(
        "local/recording", playback_root, local_files_only=True,
    )
    with av.open(str(playback_root / REAR_VIDEO)) as video:
        preview = next(video.decode(video=0)).to_ndarray(format="rgb24")
    loader = DataLoader[dict[str, Any]](
        dataset, num_workers=1, multiprocessing_context="fork", timeout=10,
        generator=torch.Generator().manual_seed(0),
    )
    frame = next(iter(loader))[REAR_KEY][0]
    expected = torch.as_tensor(preview).permute(2, 0, 1).float() / 255
    assert torch.equal(frame, expected)


@pytest.mark.parametrize("index,offset_s", [(0, 0.00005), (1, -0.00005)])
def test_lerobot_camera_nearest_frame(
    playback_root: Path, index: int, offset_s: float,
) -> None:
    with _edit_episode_table(playback_root) as columns:
        columns["timestamp"][index] += offset_s
    dataset = LeRobotDataset(
        "local/recording", playback_root, local_files_only=True,
    )
    frame = dataset[index][REAR_KEY]
    assert frame.mean().item() * 255 == pytest.approx((245, 235)[index], abs=4)


def test_lerobot_camera_tolerance_boundary(playback_root: Path) -> None:
    with _edit_episode_table(playback_root) as columns:
        columns["timestamp"] = [0.0001, 1 / 30 + 0.0001]
    dataset = LeRobotDataset(
        "local/recording", playback_root, local_files_only=True,
    )
    with pytest.raises(ValueError, match=r"0\.0001 s"):
        dataset[0]


def test_lerobot_camera_timestamps(playback_root: Path) -> None:
    offsets_s = [1 / 30, 0.0, -1 / 30]
    dataset = LeRobotDataset(
        "local/recording", playback_root, local_files_only=True,
        delta_timestamps={
            REAR_KEY: offsets_s, "action": offsets_s, "timestamp": offsets_s,
            "observation.state": [0.0, 1 / 30],
        },
    )
    sample = dataset[0]
    assert sample["task"] == "PutPotOnCooktop-v0"
    for key in (REAR_KEY, "action", "timestamp"):
        assert sample[f"{key}_is_pad"].tolist() == [False, False, True]
    assert sample["timestamp"].tolist() == pytest.approx([1 / 30, 0, 0])
    front = sample["observation.images.rgb1"]
    assert front.mean().item() * 255 == pytest.approx(10, abs=4)
    assert sample["action"][:, 0].tolist() == [20, 10, 10]
    assert sample["observation.state"][:, 0].tolist() == [10, 20]
    frames = sample[REAR_KEY]
    assert frames.shape == (3, 3, 12, 16)
    means = frames.mean(dim=(1, 2, 3)) * 255
    assert means.tolist() == pytest.approx([235, 245, 245], abs=4)


def test_lerobot_camera_subset(tmp_path: Path) -> None:
    def invert(frame: torch.Tensor) -> torch.Tensor:
        return 1 - frame

    root = tmp_path / "recording"
    with closing(_recorder(root, resume=False)) as recorder:
        for _ in range(2):
            _record_frames(recorder)
            assert recorder.save_streamed_replay_episode()
    offsets_s = [-1 / 30, 0.0]
    dataset = LeRobotDataset(
        "local/recording", root, local_files_only=True, episodes=[1],
        delta_timestamps={REAR_KEY: offsets_s, "action": offsets_s},
        image_transforms=invert,
    )
    for index in (-1, 1):
        sample = dataset[index]
        assert sample["episode_index"].item() == 1
        assert sample["action"][:, 0].tolist() == [10, 20]
        assert sample[f"{REAR_KEY}_is_pad"].tolist() == [False, False]
        means = sample[REAR_KEY].mean(dim=(1, 2, 3)) * 255
        assert means.tolist() == pytest.approx([26, 36], abs=4)
    with pytest.raises(IndexError):
        dataset[-3]


def test_lerobot_camera_empty_window(playback_root: Path) -> None:
    with pytest.raises(ValueError, match=REAR_KEY):
        LeRobotDataset(
            "local/recording", playback_root, local_files_only=True,
            delta_timestamps={REAR_KEY: []},
        )


def test_lerobot_camera_seek_rgb(tmp_path: Path) -> None:
    root = tmp_path / "recording"
    with closing(_recorder(root, resume=False)) as recorder:
        _record_frames(recorder, 12)
        assert recorder.save_streamed_replay_episode()
    subprocess.run([
        find_tools() / "ffmpeg", "-nostdin", "-v", "error", "-y",
        "-f", "lavfi", "-i", "color=blue:s=16x12:r=30",
        "-vf", "drawbox=color=red:t=fill:enable='eq(n,10)'",
        "-frames:v", "12", "-c:v", "libx264", "-g", "3", root / REAR_VIDEO,
    ], check=True)
    dataset = LeRobotDataset("local/recording", root, local_files_only=True)
    sample = dataset[10]
    rgb = sample[REAR_KEY].mean(dim=(1, 2)) * 255
    assert rgb.tolist() == pytest.approx([255, 0, 0], abs=4)
    front = sample["observation.images.rgb1"]
    assert front.mean().item() * 255 == pytest.approx(110, abs=4)


def test_lerobot_camera_backend(playback_root: Path) -> None:
    with pytest.raises(ValueError, match="invalid"):
        LeRobotDataset(
            "local/recording", playback_root, local_files_only=True,
            video_backend="invalid",
        )


@pytest.mark.parametrize("positional", [False, True])
def test_lerobot_camera_create_backend(
    tmp_path: Path, positional: bool,
) -> None:
    root = tmp_path / "recording"
    with pytest.raises(ValueError, match="invalid"):
        if positional:
            LeRobotDataset.create(
                "local/recording", 30, root, None, None, {}, True, 1e-4,
                0, 0, "invalid",
            )
        else:
            LeRobotDataset.create(
                "local/recording", 30, root=root, features={},
                video_backend="invalid",
            )
    assert not root.exists()


def test_lerobot_camera_window_after_append(tmp_path: Path) -> None:
    root = tmp_path / "recording"
    features = {"action": {"dtype": "float32", "shape": (2,), "names": None}}
    writer = LeRobotDataset.create(
        "local/recording", 30, root=root, features=features, use_videos=False,
    )
    for level in (1.0, 2.0):
        writer.add_frame({"action": torch.full((2,), level)})
    writer.save_episode(task="test")
    dataset = LeRobotDataset(
        "local/recording", root, local_files_only=True,
        delta_timestamps={"action": [-1 / 30, 0.0]},
    )
    assert dataset[1]["action"][:, 0].tolist() == [1, 2]
    for level in (3.0, 4.0):
        dataset.add_frame({"action": torch.full((2,), level)})
    dataset.save_episode(task="test")
    dataset.consolidate(run_compute_stats=False)
    assert dataset[3]["action"][:, 0].tolist() == [3, 4]


@pytest.mark.parametrize("has_stream,pts,message", [
    (False, None, "No video stream"),
    (True, None, "Missing frame timestamp"),
    (True, 0, "Corrupt frame"),
])
def test_lerobot_camera_corruption(
    playback_root: Path, has_stream: bool, pts: int | None, message: str,
) -> None:
    dataset = LeRobotDataset(
        "local/recording", playback_root, local_files_only=True,
    )
    with patch("av.open") as opened:
        video = opened.return_value.__enter__.return_value
        video.streams.video = [Mock(time_base=1 / 30)] if has_stream else []
        frame = Mock(pts=pts, time=0, is_corrupt=pts is not None)
        video.decode.return_value = iter([frame])
        with pytest.raises(ValueError, match=message):
            dataset[0]


def test_lerobot_camera_missing_frame(playback_root: Path) -> None:
    _write_media(playback_root / REAR_VIDEO, 1)
    dataset = LeRobotDataset(
        "local/recording", playback_root, local_files_only=True,
    )
    with pytest.raises(ValueError, match=re.escape(REAR_VIDEO)):
        dataset[1]


def test_lerobot_camera_damaged_packet(playback_root: Path) -> None:
    _write_media(playback_root / REAR_VIDEO, 2, "corrupt")
    dataset = LeRobotDataset(
        "local/recording", playback_root, local_files_only=True,
    )
    with pytest.raises(ValueError, match=re.escape(REAR_VIDEO)):
        dataset[1]


def test_resume_keeps_cameras_outside_requested_subset(tmp_path: Path) -> None:
    root = _saved_root(tmp_path)
    robot = Mock(camera_names=["rgb1", "rgb2"], camera_lerobot_key=str)
    with closing(Recorder(
        "local/recording", str(root), features={}, robot_spec=robot,
        resume=True,
    )) as recorder:
        _record_frames(recorder)
        assert recorder.save_streamed_replay_episode()
        recorder.consolidate()
    with closing(_recorder(root, resume=True)) as reopened:
        assert reopened.episode_count == 2
    for path, pixels in [(FRONT_VIDEO, [26, 36]), (REAR_VIDEO, [229, 219])]:
        with av.open(str(root / path.replace("000000", "000001"))) as video:
            means = [f.to_rgb().to_ndarray().mean() for f in video.decode()]
        assert means == pytest.approx(pixels, abs=4)


@pytest.mark.parametrize("mode", ["deferred", "replay", "inline"])
@pytest.mark.parametrize("damage", ["size", "payload"])
def test_bad_png_on_save(tmp_path: Path, mode: str, damage: str) -> None:
    root = tmp_path / "recording"
    original = Image.Image.save

    def save(image: Image.Image, path: Path) -> None:
        if damage == "size" and path == root / REAR_FRAME:
            image = image.resize((32, 24))
        original(image, path)
        if damage == "payload" and path == root / REAR_FRAME:
            data = bytearray(path.read_bytes())
            data[data.index(b"IDAT") + 4] ^= 255
            path.write_bytes(data)

    with (
        patch.object(Image.Image, "save", save),
        pytest.raises(OSError, match=r"rgb2/episode_000000/frame_000001\.png"),
        closing(_recorder(root, resume=False)) as recorder,
    ):
        _record_frames(recorder)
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


@pytest.mark.parametrize("damage", ["swap", "shift", "frame", "link"])
def test_consolidation_keeps_unverified_sources(
    tmp_path: Path, damage: str,
) -> None:
    root = _saved_root(tmp_path, 2)
    images = _png_contents(root)
    reasons = {
        "swap": r"row 0.*1.*expected 0.*Wrong episode_index for episode 0$",
        "shift": "timestamp",
        "frame": "Wrong frame_index for episode 1",
        "link": "shares a file",
    }
    with closing(_recorder(root, resume=True)) as recorder:
        first, second = sorted(root.rglob("*.parquet"))
        if damage == "swap":
            original = first.read_bytes()
            first.write_bytes(second.read_bytes())
            second.write_bytes(original)
        elif damage == "shift":
            _shift_timestamps(second)
        elif damage == "frame":
            parquet = import_module("pyarrow.parquet")
            table = parquet.read_table(second)
            index = table.column_names.index("frame_index")
            values = table["frame_index"].take([1, 0])
            table = table.set_column(index, "frame_index", values)
            parquet.write_table(table, second)
        else:
            front, rear = root / FRONT_VIDEO, root / REAR_VIDEO
            _write_media(front, 2)
            rear.parent.mkdir(parents=True, exist_ok=True)
            rear.hardlink_to(front)
        with pytest.raises(ValueError, match=reasons[damage]):
            recorder.consolidate(run_compute_stats=True)
    assert _png_contents(root) == images
    if damage != "link":
        with pytest.raises(ValueError, match=reasons[damage]):
            _recorder(root, resume=True).close()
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
    missing = root / FIRST_TABLE
    missing.unlink()

    with patch("simscale.utils.recorders.RecordingDataset") as loader:
        with pytest.raises(
            ValueError, match=r"Missing dataset media: .*000000\.parquet"
        ):
            _recorder(root, resume=True).close()
        loader.assert_not_called()
    assert len(list(root.rglob("*.png"))) == 4


def test_deferred_path_checks_are_linear(tmp_path: Path) -> None:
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
        assert max(data.call_count, video.call_count) <= 30
        assert recorder.episode_count == 10

        info = root / "meta/info.json"
        original = info.read_bytes()
        os.link(info, tmp_path / "backup")
        with pytest.raises(ValueError, match="without links"):
            recorder.consolidate()
        assert (tmp_path / "backup").read_bytes() == original
        assert len(list(root.rglob("*.png"))) == 40

        (tmp_path / "backup").unlink()
        last = (root / REAR_VIDEO).with_name("episode_000009.mp4")
        _write_media(last, 2)
        with pytest.raises(ValueError, match="already exists"):
            recorder.consolidate()
        assert list(root.rglob("*.mp4")) == [last]
        assert len(list(root.rglob("*.png"))) == 40
        (root / "images").rename(tmp_path / "sources")
        _write_media((root / FRONT_VIDEO).with_name(last.name), 2)
        with pytest.raises(ValueError, match="already exists"):
            recorder.encode_replay_episode_and_cleanup(9)


@pytest.mark.parametrize("scope", ["same_episode", "later_episode"])
def test_hardlinked_videos_keep_pngs(tmp_path: Path, scope: str) -> None:
    root = _saved_root(tmp_path, 2 if scope == "later_episode" else 1)
    first, other = root / FRONT_VIDEO, root / REAR_VIDEO
    if scope == "later_episode":
        other = first.with_name("episode_000001.mp4")
    _write_media(first, 2)
    other.parent.mkdir(parents=True, exist_ok=True)
    os.link(first, other)
    original_video = first.read_bytes()
    original = _png_contents(root)

    _assert_resume_rejected_before_load(root, _hardlink_error(first, other))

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
    original, original_rear = backup.read_bytes(), second.read_bytes()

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
    assert not list(root.rglob("*.mp4", case_sensitive=False))


def test_replay_rejects_late_table_symlink_into_images(root: Path) -> None:
    original = _png_contents(root)
    table = root / FIRST_TABLE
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


@contextmanager
def _preserve_pngs(root: Path, count: int = 1) -> Generator[Recorder]:
    original = _png_contents(root)
    assert len(original) == 4 * count
    with closing(_recorder(root, resume=True)) as recorder:
        yield recorder
    assert _png_contents(root) == original


def test_resume_quarantines_unpublished_next_table(tmp_path: Path) -> None:
    root = _saved_root(tmp_path)
    table = root / FIRST_TABLE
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
    previous = _saved_episode_files(root)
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
def test_linked_metadata_keeps_media(root: Path, metadata_name: str) -> None:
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
def test_frame_link_blocks_write(root: Path, mode: str) -> None:
    previous = _saved_episode_files(root)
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


def test_save_ffmpeg(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = tmp_path / "recording"
    with closing(_recorder(root, resume=False)) as recorder:
        _record_frames(recorder)
        monkeypatch.setenv("SIMSCALE_FFMPEG_DIR", str(find_tools()))
        monkeypatch.setenv("PATH", "")
        assert recorder.save_episode(encode_videos=True)
        recorder.wait_for_pending_saves()
        assert os.environ["PATH"] == ""
        assert all((root / p).is_file() for p in (FRONT_VIDEO, REAR_VIDEO))


def test_overlapping_ffmpeg_paths(monkeypatch: pytest.MonkeyPatch) -> None:
    tools = find_tools()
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
        with other, pytest.raises(RuntimeError, match="other"), on_path():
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
    (root / FIRST_TABLE).rename(table)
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


def test_interrupted_root_symlink(tmp_path: Path) -> None:
    root = tmp_path / "job01"
    _recorder(root, resume=False).close()
    (root / "marker").write_bytes(b"original")
    link = tmp_path / "latest"
    link.symlink_to(root.name, target_is_directory=True)
    with pytest.raises(ValueError, match="latest"):
        _recorder(link, resume=True).close()
    assert link.is_symlink()
    assert (link / "marker").read_bytes() == b"original"
    assert not list(tmp_path.glob(".interrupted-*"))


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


@pytest.mark.parametrize("folder", ["images", ".resume_quarantine"])
@pytest.mark.parametrize("suffix", [".pending-cleanup", ".mp_", ".parque_"])
def test_resume_checks_cleanup_before_quarantine(
    tmp_path: Path, folder: str, suffix: str,
) -> None:
    root = _saved_root(tmp_path)
    marker = root / folder / "nested" / f"saved{suffix}"
    marker.parent.mkdir(parents=True)
    marker.write_bytes(b"recover")
    table = next(root.rglob("*.parquet"))
    orphan = table.with_name("episode_000001.parquet")
    orphan.write_bytes(b"partial")
    with pytest.raises(ValueError, match="Interrupted cleanup media"):
        _recorder(root, resume=True).close()
    assert marker.read_bytes() == b"recover"
    assert orphan.read_bytes() == b"partial"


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


@pytest.mark.parametrize("replay", [False, True])
@pytest.mark.parametrize("kind", ["directory", "fifo"])
def test_cleanup_checks_every_target_before_deletion(
    tmp_path: Path, replay: bool, kind: str,
) -> None:
    root = tmp_path / "recording"
    with closing(_recorder(root, resume=False)) as recorder:
        _record_frames(recorder)
        assert recorder.save_episode(encode_videos=True)
    last = root / REAR_FRAME
    last.rename(tmp_path / "original.png")
    images = _png_contents(root)
    if kind == "directory":
        last.mkdir()
    else:
        os.mkfifo(last)
    with closing(_recorder(root, resume=True)) as resumed:
        def clean() -> None:
            if replay:
                resumed.encode_replay_episode_and_cleanup(0)
            else:
                resumed.consolidate()

        with pytest.raises(ValueError, match=r"frame_000001\.png"):
            clean()
        assert all(p.read_bytes() == data for p, data in images.items())
        last.rename(tmp_path / "unexpected")
        clean()
    assert not list(root.rglob("*.png"))


def test_resume_after_partial_video_quarantine(tmp_path: Path) -> None:
    root = _saved_root(tmp_path)
    images = _png_contents(root)
    videos = {root / FRONT_VIDEO: b"front", root / REAR_VIDEO: b"rear"}
    for video, data in videos.items():
        video.parent.mkdir(parents=True, exist_ok=True)
        video.write_bytes(data)
    rename = Path.rename

    def interrupt(path: Path, target: Path) -> Path:
        if path in videos and any(not p.exists() for p in videos):
            raise PermissionError("interrupted quarantine")
        return rename(path, target)

    with (
        patch.object(Path, "rename", interrupt),
        pytest.raises(PermissionError, match="interrupted quarantine"),
    ):
        _recorder(root, resume=True).close()
    remaining, = (p for p in videos if p.exists())
    moved, = (p for p in videos if not p.exists())
    saved, = root.rglob("*.mp4.interrupted")
    assert remaining.read_bytes() == videos[remaining]
    assert saved.read_bytes() == videos[moved]
    assert _png_contents(root) == images

    with closing(_recorder(root, resume=True)) as resumed:
        resumed.consolidate()
    backups = sorted(p.read_bytes() for p in root.rglob("*.mp4.interrupted"))
    assert backups == sorted(videos.values())
    for video in videos:
        with av.open(str(video)) as stream:
            assert len(list(stream.decode())) == 2
    assert not list(root.rglob("*.png"))


@pytest.mark.parametrize("mode", ["batch", "replay", "note"])
def test_resume_after_partial_png_cleanup(
    tmp_path: Path, mode: str,
) -> None:
    root = _saved_root(tmp_path)
    if mode == "note":
        (root / REAR_IMAGES / "notes.txt").touch()
    replay = mode != "batch"
    images = _png_contents(root)
    unlink = Path.unlink

    def interrupt(path: Path, missing_ok: bool = False) -> None:
        if path in images and any(not p.exists() for p in images):
            raise PermissionError("interrupted cleanup")
        unlink(path, missing_ok=missing_ok)

    with (
        closing(_recorder(root, resume=True)) as recorder,
        patch.object(Path, "unlink", interrupt),
        pytest.raises(PermissionError, match="interrupted cleanup"),
    ):
        if replay:
            recorder.encode_replay_episode_and_cleanup(0)
        else:
            recorder.consolidate()
    remaining = _png_contents(root)
    assert len(remaining) == len(images) - 1
    assert remaining.items() <= images.items()
    videos = [root / FRONT_VIDEO, root / REAR_VIDEO]
    encoded = [p.read_bytes() for p in videos]
    with closing(_recorder(root, resume=True)) as resumed:
        if replay:
            resumed.encode_replay_episode_and_cleanup(0)
            table = next(root.rglob("*.parquet"))
            with patch("av.open", side_effect=AssertionError):
                resumed.encode_replay_episode_and_cleanup(0)
            next_table = root / NEXT_TABLE
            next_table.touch()
            with pytest.raises(ValueError, match=re.escape(str(next_table))):
                resumed.encode_replay_episode_and_cleanup(0)
            next_table.unlink()
            _shift_timestamps(table)
            with pytest.raises(ValueError, match="Wrong timestamp"):
                resumed.encode_replay_episode_and_cleanup(0)
        else:
            resumed.consolidate()
    assert not list(root.rglob("*.png"))
    assert [p.read_bytes() for p in videos] == encoded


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


@pytest.mark.parametrize("reopen", [False, True])
def test_swapped_image_tables_after_cleanup(
    tmp_path: Path, reopen: bool,
) -> None:
    root = tmp_path / "recording"
    with closing(_image_recorder(root, mixed=False)) as rec:
        for _ in range(2):
            _record_frames(rec)
            assert rec.save_episode()
        rec.consolidate()
        assert not list(root.rglob("*.png"))
        first, second = sorted(root.rglob("*.parquet"))
        original = first.read_bytes()
        first.write_bytes(second.read_bytes())
        second.write_bytes(original)
        if not reopen:
            with pytest.raises(ValueError, match="Wrong episode_index"):
                rec.consolidate()
    if reopen:
        with pytest.raises(ValueError, match="Wrong episode_index"):
            _image_recorder(root, mixed=False, resume=True).close()


def test_video_sources_do_not_force_embedded_redecode(tmp_path: Path) -> None:
    root = tmp_path / "recording"
    with closing(_image_recorder(root, mixed=True)) as recorder:
        _record_frames(recorder)
        assert recorder.save_episode()
    (root / REAR_IMAGES).rename(tmp_path / "backup")
    with closing(_image_recorder(root, mixed=True, resume=True)) as rec:
        image = import_module("datasets").Image
        with patch.object(
            image, "decode_example", autospec=True,
            side_effect=image.decode_example,
        ) as decode:
            rec.encode_replay_episode_and_cleanup(0)
        decode.assert_not_called()
    assert (root / FRONT_VIDEO).is_file()
    assert not list(root.rglob("*.png"))


def test_resume_checks_only_remaining_png_sources(tmp_path: Path) -> None:
    root = tmp_path / "recording"
    with closing(_image_recorder(root, mixed=False)) as recorder:
        _record_frames(recorder)
        assert recorder.save_episode()
        recorder.wait_for_pending_saves()
        first = root / REAR_IMAGES / "frame_000000.png"
        original = first.read_bytes()
        recorder.consolidate()
    assert not list(root.rglob("*.png"))
    with patch.object(os, "open", wraps=os.open) as opens:
        _image_recorder(root, mixed=False, resume=True).close()
    paths = [str(call.args[0]) for call in opens.call_args_list]
    assert not any(path.endswith(".png") for path in paths)
    remaining = root / REAR_FRAME
    remaining.parent.mkdir(parents=True)
    remaining.write_bytes(original)
    with pytest.raises(ValueError, match="Embedded image differs"):
        _image_recorder(root, mixed=False, resume=True).close()
    assert remaining.read_bytes() == original


def test_resume_rejects_linked_image_folder(tmp_path: Path) -> None:
    root = tmp_path / "recording"
    with closing(_image_recorder(root, mixed=False)) as recorder:
        _record_frames(recorder)
        assert recorder.save_episode()
    folder = root / REAR_IMAGES
    outside = folder.rename(tmp_path / "other")
    folder.symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError, match=r"symlink.*rgb2/episode_000000"):
        _image_recorder(root, mixed=False, resume=True).close()


def _save_small_rgb(root: Path, height: int, width: int) -> bytes:
    robot = Mock(camera_names=["rgb2"], camera_lerobot_key=str)
    features = {
        "action": {"dtype": "float32", "shape": (14,)},
        REAR_KEY: {"dtype": "image", "shape": (height, width, 3)},
    }
    rgb = torch.arange(height * width * 3, dtype=torch.uint8)
    pixels = rgb.reshape(1, height, width, 3)
    with closing(Recorder(
        "local/test", str(root), features=features, robot_spec=robot,
        use_videos=False,
    )) as recorder:
        recorder.start_recording()
        recorder.record_frame({"rgb2_camera_rgb": pixels}, torch.zeros(1, 14))
        assert recorder.save_episode()
        recorder.consolidate()
    return rgb.numpy().tobytes()


@pytest.mark.parametrize("height,width", [(1, 16), (3, 16), (3, 3)])
def test_small_rgb_pixels(tmp_path: Path, height: int, width: int) -> None:
    root = tmp_path / "recording"
    expected = _save_small_rgb(root, height, width)
    parquet = import_module("pyarrow.parquet")
    table = parquet.read_table(next(root.rglob("*.parquet")))
    source = io.BytesIO(table[REAR_KEY][0].as_py()["bytes"])
    with Image.open(source) as decoded:
        assert decoded.size == (width, height)
        assert decoded.tobytes() == expected


def test_resume_rejects_changed_channel_order(tmp_path: Path) -> None:
    root = tmp_path / "recording"
    _save_small_rgb(root, 3, 16)
    features = {REAR_KEY: {
        "dtype": "image", "shape": (3, 16, 3),
        "names": ["channels", "height", "width"],
    }}

    def files() -> dict[Path, bytes]:
        return {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}

    before = files()
    with pytest.raises(ValueError, match=r"rgb2.*different channel order"):
        Recorder(
            "local/test", str(root), features=features, use_videos=False,
            resume=True,
        ).close()
    assert files() == before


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
        frame = root / REAR_FRAME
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
                with Image.open(source) as image:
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


@pytest.mark.parametrize("fps", [
    100 / 3, 30000 / 1001, 29.97, 30.000000000000004, 29.97003, 30.1234567,
])
def test_fractional_video_rate(tmp_path: Path, fps: float) -> None:
    root = tmp_path / "recording"
    with closing(_recorder(root, resume=False, fps=fps)) as recorder:
        _record_frames(recorder, 4)
        assert recorder.save_episode()
        recorder.consolidate()
    assert not list(root.rglob("*.png"))
    with closing(_recorder(root, resume=True, fps=fps)) as resumed:
        assert resumed.episode_count == 1


@pytest.mark.parametrize("fps", [0, -30, True, float("inf"), float("nan")])
def test_invalid_rate_precedes_creation_and_recovery(
    tmp_path: Path, fps: float,
) -> None:
    root = tmp_path / "recording"
    robot = Mock(camera_names=[])
    with pytest.raises(ValueError, match="invalid fps"):
        Recorder("local/test", str(root), robot_spec=robot, fps=fps).close()
    assert not root.exists()
    with closing(_recorder(root, resume=False)):
        info = root / "meta/info.json"
        original = info.read_bytes()
    with pytest.raises(ValueError, match="invalid fps"):
        _recorder(root, resume=True, fps=fps).close()
    assert info.read_bytes() == original
    assert not list(tmp_path.glob(".interrupted-*"))


def test_camera_free_rate(tmp_path: Path) -> None:
    root = tmp_path / "recording"
    fps = 30.00001
    for resume in (False, True):
        with closing(Recorder(
            "local/test", str(root), robot_spec=Mock(camera_names=[]),
            fps=fps, use_videos=False, resume=resume,
        )) as recorder:
            assert recorder.fps == fps
            assert recorder.episode_count == int(resume)
            if not resume:
                _record_frames(recorder)
                assert recorder.save_episode()
                recorder.consolidate()


@pytest.mark.parametrize("video,fps,frames,reason", [
    (True, 0.0003, 4, r"row 3.*timestamp spacing"),
    (True, np.float64(3 / 3073), 4, r"row 3.*timestamp spacing"),
    (False, 0.0003, 4, r"row 3.*timestamp spacing"),
    (False, 1 / 3000.00008, 3, r"row 2.*Wrong timestamp"),
    (True, 16384 / 517753, 34, "drift"),
    (True, 114688 / 969405, 232, "drift"),
])
def test_unreadable_timing_stops_publication(
    tmp_path: Path, video: bool, fps: float, frames: int, reason: str,
) -> None:
    root = tmp_path / "recording"
    recorder = _recorder(root, resume=False, fps=fps) if video else Recorder(
        "local/test", str(root), robot_spec=Mock(camera_names=[]),
        fps=fps, use_videos=False,
    )
    with closing(recorder):
        _record_frames(recorder, frames)
        with pytest.raises(ValueError, match=reason):
            recorder.save_streamed_replay_episode()
    info = json.loads((root / "meta/info.json").read_text())
    assert info["total_episodes"] == 0
    assert not list(root.rglob("*.parquet"))
    assert not list(root.rglob("*.mp4"))
    if video:
        assert len(_png_contents(root)) == 2 * frames


def test_video_clock(tmp_path: Path) -> None:
    root = tmp_path / "recording"
    fps = 30.00001
    with closing(_recorder(root, resume=False, fps=fps)) as recorder:
        _record_frames(recorder)
        assert recorder.save_episode()
        recorder.consolidate()
    info = json.loads((root / "meta/info.json").read_text())
    with av.open(str(root / REAR_VIDEO)) as video:
        assert video.streams.video[0].average_rate == info["fps"] == 30
    with closing(_recorder(root, resume=True, fps=fps)) as resumed:
        assert resumed.fps == 30


def test_legacy_rate(tmp_path: Path) -> None:
    root = _saved_root(tmp_path)
    path = root / "meta/info.json"
    info = json.loads(path.read_text())
    info["fps"] = 30.00001
    path.write_text(json.dumps(info))
    with closing(_recorder(root, resume=True, fps=info["fps"])) as resumed:
        assert resumed.fps == info["fps"]
    assert json.loads(path.read_text()) == info
    with pytest.raises(ValueError, match="fps"):
        _recorder(root, resume=True, fps=30).close()


def _set_legacy_clock(root: Path, step_s: float, stored_s: float) -> None:
    path = root / "meta/info.json"
    info = json.loads(path.read_text())
    info["fps"] = 1 / step_s
    path.write_text(json.dumps(info))
    parquet = import_module("pyarrow.parquet")
    data = next(root.rglob("*.parquet"))
    table = parquet.read_table(data)
    column = table.column_names.index("timestamp")
    times = import_module("pyarrow").array([0, stored_s], table[column].type)
    parquet.write_table(table.set_column(column, "timestamp", times), data)


@pytest.mark.parametrize("step_s,stored_s", [
    (1000.00004, 1000.00012), (1 / 30.00001, 0.03323333),
])
def test_rebuild_matches_saved_rows_before_quarantine(
    tmp_path: Path, step_s: float, stored_s: float,
) -> None:
    root = _saved_root(tmp_path)
    _set_legacy_clock(root, step_s, stored_s)
    damaged = root / REAR_VIDEO
    damaged.parent.mkdir(parents=True, exist_ok=True)
    damaged.write_bytes(b"damaged")
    images = _png_contents(root)
    with pytest.raises(ValueError, match=r"timestamp.*episode 0"):
        _recorder(root, resume=True, fps=1 / step_s).close()
    assert damaged.read_bytes() == b"damaged"
    assert _png_contents(root) == images


@pytest.mark.parametrize("step_s,append_frames", [
    (1000.0002, 0), (1000.00005, 4), (1000.00004, 3),
    (1030.001, 3),
])
def test_legacy_clock_drift(
    tmp_path: Path, step_s: float, append_frames: int,
) -> None:
    root = _saved_root(tmp_path)
    _set_legacy_clock(root, step_s, step_s)
    path = root / "meta/info.json"
    info = json.loads(path.read_text())
    episodes = root / "meta/episodes.jsonl"
    before = episodes.read_bytes()
    images = _png_contents(root)
    if append_frames:
        with closing(_recorder(root, resume=True, fps=info["fps"])) as rec:
            _record_frames(rec, append_frames)
            with pytest.raises(ValueError, match="drift"):
                rec.save_streamed_replay_episode()
    else:
        with pytest.raises(ValueError, match="drift"):
            _recorder(root, resume=True, fps=info["fps"]).close()
        assert _png_contents(root) == images
    assert episodes.read_bytes() == before
    assert json.loads(path.read_text()) == info
    assert all(p.read_bytes() == data for p, data in images.items())


def test_close_but_different_rate(tmp_path: Path) -> None:
    root = tmp_path / "recording"
    with closing(_recorder(root, resume=False, fps=29.97)) as recorder:
        _record_frames(recorder, 4)
        assert recorder.save_episode(encode_videos=True)
    path = root / "meta/info.json"
    info = json.loads(path.read_text())
    info["fps"] = 30000 / 1001
    path.write_text(json.dumps(info))
    with closing(_recorder(root, resume=True, fps=info["fps"])):
        assert not (root / REAR_VIDEO).exists()
        assert len(list(root.rglob("*.mp4.interrupted"))) == 2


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


@pytest.mark.parametrize("ids", [*BAD_TASK_IDS, [], [0, 1]])
def test_resume_invalid_tasks(tmp_path: Path, ids: list[object]) -> None:
    root = _saved_root(tmp_path)
    original = _png_contents(root)
    tasks = root / "meta/tasks.jsonl"
    task = json.loads(tasks.read_text())
    rows = [json.dumps(task | {"task_index": i}) + "\n" for i in ids]
    tasks.write_text("".join(rows))
    info = root / "meta/info.json"
    data = json.loads(info.read_text())
    info.write_text(json.dumps(data | {"total_tasks": len(ids)}))
    orphan = root / "data/chunk-000/episode_000001.parquet"
    orphan.write_bytes(b"partial")
    with pytest.raises(ValueError, match=r"tasks\.jsonl.*task_index"):
        _recorder(root, resume=True).close()
    assert orphan.read_bytes() == b"partial"
    assert _png_contents(root) == original


@pytest.mark.parametrize("field, value", [
    ("chunks_size", 0), ("video_path", None), ("data_path", None),
    ("total_frames", None), ("fps", None), ("fps", 0), ("fps", "30"),
    ("robot_type", None), ("codebase_version", None),
    ("total_chunks", None), ("total_videos", None), ("total_tasks", None),
    ("total_tasks", 0), ("total_tasks", 2),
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


@pytest.mark.parametrize("name", [
    "front.mp4", "side.parquet", "front::left", "front\x00left",
])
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


@pytest.mark.parametrize("blocked", ["clips", f"clips/{REAR_KEY}"])
def test_blocked_video_path_stops_resume_before_quarantine(
    tmp_path: Path, blocked: str,
) -> None:
    root = _saved_root(tmp_path)
    info = root / "meta/info.json"
    config = json.loads(info.read_text())
    config["video_path"] = "clips/{video_key}/episode_{episode_index:06d}.mp4"
    info.write_text(json.dumps(config))
    parent = root / blocked
    parent.parent.mkdir(parents=True, exist_ok=True)
    parent.write_bytes(b"keep")
    table = next(root.rglob("*.parquet"))
    orphan = table.with_name("episode_000001.parquet")
    orphan.write_bytes(b"partial")
    with pytest.raises(ValueError, match=r"non-directory.*clips"):
        _recorder(root, resume=True).close()
    assert parent.read_bytes() == b"keep"
    assert orphan.read_bytes() == b"partial"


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


def test_append_hex_table_without_rescanning(tmp_path: Path) -> None:
    root = _saved_root(tmp_path, 10)
    info = root / "meta/info.json"
    config = json.loads(info.read_text())
    config["data_path"] = "data/custom/row_{episode_index:06x}.parquet"
    info.write_text(json.dumps(config))
    folder = root / "data/custom"
    folder.mkdir()
    for index, path in enumerate(sorted(root.rglob("*.parquet"))):
        path.rename(folder / f"row_{index:06x}.parquet")
    with closing(_recorder(root, resume=True)) as recorder:
        _record_frames(recorder)
        df = import_module("datasets.data_files")
        discover = df.get_data_patterns
        with patch.object(df, "get_data_patterns", wraps=discover) as scans:
            assert recorder.save_streamed_replay_episode()
        scans.assert_not_called()
    assert (folder / "row_00000a.parquet").is_file()
    with closing(_recorder(root, resume=True)) as resumed:
        assert resumed.episode_count == 11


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
    session = closing(_recorder(root, resume=True))
    failure = None
    with pytest.raises(ValueError) as closed, session as recorder:
        _record_frames(recorder)
        with pytest.raises(ValueError, match=r"traina\.parquet") as failure:
            recorder.save_streamed_replay_episode()
    assert failure is not None and closed.value is failure.value
    assert episodes.read_bytes() == original
    assert json.loads(info.read_text())["total_episodes"] == 10
    assert len(_png_contents(root)) == 44

    (folder / "traina.parquet").rename(tmp_path / "unpublished.parquet")
    repaired = root / "data/repaired"
    repaired.mkdir()
    for index in range(10):
        (folder / f"train{index}.parquet").rename(
            repaired / f"row_{index:06d}.parquet"
        )
    config["data_path"] = "data/repaired/row_{episode_index:06d}.parquet"
    info.write_text(json.dumps(config))
    with closing(_recorder(root, resume=True)) as resumed:
        assert resumed.episode_count == 10
        _record_frames(resumed)
        assert resumed.save_streamed_replay_episode()
    assert (repaired / "row_000010.parquet").is_file()
    with closing(_recorder(root, resume=True)) as reopened:
        assert reopened.episode_count == 11


def test_resume_after_split_change(tmp_path: Path) -> None:
    root = _saved_root(tmp_path, 13)
    info = root / "meta/info.json"
    config = json.loads(info.read_text())
    config["data_path"] = "data/{episode_index:x}ev/row.parquet"
    info.write_text(json.dumps(config))
    for index, path in enumerate(sorted(root.rglob("*.parquet"))):
        folder = root / "data" / f"{index:x}ev"
        folder.mkdir()
        path.rename(folder / "row.parquet")
    session = closing(_recorder(root, resume=True))
    failure = None
    with pytest.raises(ValueError) as closed, session as recorder:
        _record_frames(recorder)
        with pytest.raises(ValueError, match="train split") as failure:
            recorder.save_streamed_replay_episode()
    assert failure is not None and closed.value is failure.value
    orphan = root / "data/dev/row.parquet"
    saved = orphan.read_bytes()
    with closing(_recorder(root, resume=True)) as recorder:
        assert recorder.episode_count == 13
        recorder.consolidate()
    assert not orphan.exists()
    backup = root / ".resume_quarantine/data/dev/row.parquet.interrupted"
    assert backup.read_bytes() == saved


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


@pytest.mark.parametrize("suffix", ["²", "١٢"])
def test_resume_leaves_unrelated_image_folders(
    tmp_path: Path, suffix: str,
) -> None:
    root = _saved_root(tmp_path)
    other = (root / REAR_IMAGES).with_name(f"episode_{suffix}")
    other.mkdir()
    note = other / "notes.txt"
    note.write_bytes(b"keep")
    with closing(_recorder(root, resume=True)) as resumed:
        assert resumed.episode_count == 1
    assert note.read_bytes() == b"keep"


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


@pytest.mark.parametrize("no_links", [False, True])
@pytest.mark.parametrize("clash,index", [(False, 0), (True, 0), (False, 1)])
@pytest.mark.parametrize("restart", [False, True])
def test_retry_after_one_camera(
    tmp_path: Path, clash: bool, index: int, restart: bool, no_links: bool,
) -> None:
    root = tmp_path / "recording"
    front, rear = root / FRONT_VIDEO, root / REAR_VIDEO
    if index:
        name = f"episode_{index:06d}.mp4"
        front, rear = front.with_name(name), rear.with_name(name)
    foreign = tmp_path / "other.mp4"
    _write_media(foreign, 2, "mp41")
    expected = foreign.stat().st_ino, foreign.read_bytes()

    def interrupted(src: Path, path: Path, *_a: object, **_kw: object) -> None:
        if REAR_KEY in src.parts and src.name == rear.stem:
            if not clash:
                raise OSError("interrupted")
            foreign.rename(rear)
        _write_media(path, 2)

    with closing(_recorder(root, resume=False)) as recorder:
        if index:
            _record_frames(recorder)
            assert recorder.save_episode()
        _record_frames(recorder)
        assert recorder.save_episode()
        recorder.wait_for_pending_saves()
        original = _png_contents(root)
        link_error = OSError(errno.ENOTSUP, "link")
        unsupported = patch.object(Path, "hardlink_to", side_effect=link_error)
        with (
            unsupported if no_links else nullcontext(),
            patch("simscale.utils.recorders.encode_video_frames", interrupted),
            pytest.raises(FileExistsError) if clash
            else pytest.raises(OSError, match="interrupted"),
        ):
            recorder.consolidate()
        images = _png_contents(root)
        assert len(images) == 4 * (index + 1) and images == original
        videos = (p for p in root.rglob("*.mp4") if p != rear)
        published = {p: (p.stat().st_ino, p.read_bytes()) for p in videos}
        assert len(published) == 2 * index + 1
        if not clash:
            foreign.rename(rear)
        with pytest.raises(ValueError, match=r"publication.*rgb2"):
            _recorder(root, resume=True).close()
        assert _png_contents(root) == images
        assert (rear.stat().st_ino, rear.read_bytes()) == expected
        with pytest.raises(ValueError, match=r"already exists.*rgb2"):
            recorder.consolidate()
        assert _png_contents(root) == images
        assert (rear.stat().st_ino, rear.read_bytes()) == expected
        rear.rename(tmp_path / "unexpected.mp4")
        if not restart:
            recorder.consolidate()
    if restart:
        with closing(_recorder(root, resume=True)) as resumed:
            resumed.consolidate()
    _assert_camera_videos(front, rear, reused_front=True, episode=index)
    assert front.is_file() and rear.is_file()
    for path, expected_video in published.items():
        assert (path.stat().st_ino, path.read_bytes()) == expected_video
    assert not list(root.rglob(".publishing-*"))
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
    assert (root / FIRST_TABLE).is_file()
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
@pytest.mark.parametrize("damage", ["none", "ntsc", "rounded", *VIDEO_ERRORS])
def test_video_cleanup(tmp_path: Path, mode: str, damage: str) -> None:
    root = tmp_path / "recording"
    invalid = pytest.raises(RuntimeError, match=r"rgb2/episode_000000\.mp4")
    valid = damage not in VIDEO_ERRORS
    fps = 30000 / 1001 if damage == "ntsc" else 30
    n = {"rounded": 3, "edge": 9, "ntsc": 4}.get(damage, 2)
    check = nullcontext() if valid else invalid
    with check as err, closing(_recorder(root, resume=False, fps=fps)) as rec:
        _record_frames(rec, n)
        length = 1 if damage == "short" else n
        assert isinstance(rec.dataset, RecordingDataset)
        real_encode = rec.dataset.encode_episode_videos

        def encode(index: int) -> object:
            missing = not (root / REAR_VIDEO).exists()
            paths = real_encode(index)
            if missing and mode != "after_cleanup" and damage != "ntsc":
                _write_media(root / REAR_VIDEO, length, damage)
            return paths

        with patch.object(rec.dataset, "encode_episode_videos", encode):
            if mode == "generation":
                assert rec.save_episode()
            else:
                assert rec.save_streamed_replay_episode()
                rec.wait_for_pending_replay_encodes()
                assert not list(root.rglob("*.png"))
            if mode == "after_cleanup":
                _write_media(root / REAR_VIDEO, length, damage)
            rec.consolidate(run_compute_stats=True)
    if err is not None:
        detail = str(err.value).replace(str(tmp_path), "")
        assert re.search(VIDEO_ERRORS[damage], detail)
    if damage in ("packet", "corrupt"):
        with av.open(str(root / REAR_VIDEO)) as video:
            assert video.streams.video[0].frames == n
    removed = valid or mode == "after_cleanup"
    assert len(list(root.rglob("*.png"))) == (0 if removed else 2 * n)
    info_path = root / "meta/info.json"
    if mode == "generation" and damage in ("size", "fps"):
        previous = json.loads(info_path.read_text())
        feature = previous["features"][REAR_KEY]
        assert not feature.get("info")
        previous["fps"] = feature["video_info"]["video.fps"] = 30.00001
        feature["info"] = {"video.fps": 60}
        info_path.write_text(json.dumps(previous))
        with closing(_recorder(root, resume=True, fps=30.00001)) as resumed:
            extra = root / "images/other/episode_000001/frame_000000.png"
            _write_media(extra, 1)
            resumed.consolidate(run_compute_stats=True)
            assert extra.is_file()
        assert json.loads(info_path.read_text())["fps"] == 30.00001
    elif not valid:
        return
    feature = json.loads(info_path.read_text())["features"][REAR_KEY]
    info = feature["info"]
    assert (info["video.width"], info["video.height"]) == (16, 12)
    custom = json.loads((root / "meta/metadata.json").read_text())
    video = custom["modalities"]["video"]["rgb2"]
    with av.open(str(root / REAR_VIDEO)) as v:
        assert float(v.streams.video[0].average_rate) == video["fps"] == fps
    assert info["video.fps"] == feature["video_info"]["video.fps"] == fps
    assert info["video.codec"] == video["codec"] == "h264"
    assert info["video.pix_fmt"] == video["pixel_format"] == "yuv420p"


@pytest.mark.parametrize("replay", [False, True])
def test_preserve_replaced_folder(tmp_path: Path, replay: bool) -> None:
    root = _saved_root(tmp_path)
    images = root / REAR_IMAGES
    with closing(_recorder(root, resume=True)) as rec:
        assert isinstance(rec.dataset, RecordingDataset)
        encode = rec.dataset.encode_episode_videos

        def swap(index: int) -> object:
            result = encode(index)
            if not (tmp_path / "original").exists():
                images.rename(tmp_path / "original")
                images.mkdir()
            return result

        error = pytest.raises(ValueError, match="image directory changed")
        with patch.object(rec.dataset, "encode_episode_videos", swap), error:
            if replay:
                rec.encode_replay_episode_and_cleanup(0)
            else:
                rec.consolidate()
    assert images.is_dir()
    assert len(_png_contents(tmp_path)) == 4


@pytest.mark.parametrize("method", [
    "load_hf_dataset", "stop_image_writer", "write_video_info",
])
def test_retry_video_info(tmp_path: Path, method: str) -> None:
    root = _saved_root(tmp_path)
    original = _png_contents(root)
    with closing(_recorder(root, resume=True)) as rec:
        info = root / "meta/info.json"
        before = info.read_bytes()

        def interrupt() -> None:
            if method == "write_video_info":
                (rec.dataset.meta.root / "meta/info.json").write_text("{")
            raise OSError("stop")

        data = rec.dataset
        target = data.meta if method == "write_video_info" else data
        fail = patch.object(target, method, interrupt)
        with fail, pytest.raises(OSError, match="stop"):
            rec.consolidate(run_compute_stats=True)
        assert info.read_bytes() == before
        assert _png_contents(root) == original
        rec.consolidate(run_compute_stats=True)
    assert not list(root.rglob("*.png"))


def _descriptor_matches(descriptor: int, target: Path) -> bool:
    try:
        expected = target.stat()
    except FileNotFoundError:
        return False
    return os.path.samestat(os.fstat(descriptor), expected)


@pytest.fixture(name="rec")
def _replay_recorder(tmp_path: Path) -> Recorder:
    return _recorder(tmp_path / "run", resume=False)


def _assert_stopped(rec: Recorder, error: BaseException) -> None:
    for op in (
        rec.save_streamed_replay_episode, rec.wait_for_pending_replay_encodes,
        rec.save_episode, rec.flush_replay_frames, rec.consolidate, rec.close,
    ):
        with pytest.raises(type(error), match="failed for episode 0") as exc:
            op()
        assert re.search(r" at .+:\d+$", error.__notes__[0])
        assert exc.value is error
        assert [f.name for f in exc.traceback].count("_assert_stopped") == 1


@pytest.mark.parametrize(("failure", "exc_type"), [
    ("setup", TimeoutError), ("rejected", TimeoutError),
    ("accepted", TimeoutError), ("accepted", KeyboardInterrupt),
    ("committed", KeyboardInterrupt),
    ("status", KeyboardInterrupt), ("status", BrokenPipeError),
])
@pytest.mark.parametrize("batched", [False, True])
def test_replay_submit_interrupted(
    rec: Recorder, failure: str, exc_type: type[BaseException], batched: bool,
) -> None:
    _record_frames(rec, batched=batched)
    pool = ThreadPoolExecutor(max_workers=1)
    target, method = ((rec.dataset, "save_episode") if failure == "committed"
                      else (pool, "submit"))
    original = getattr(target, method)
    error = exc_type("submission interrupted")

    def interrupt(*args: object, **kwargs: object) -> None:
        if failure == "status" and "Saved streamed" not in str(args[0]):
            return
        if failure in ("committed", "accepted"):
            original(*args, **kwargs)
        raise error

    vars(rec)["_replay_encode_executor"] = pool
    fault = patch.object(target, method, interrupt)
    if failure == "setup":
        fault = patch("simscale.utils.recorders.Lock", side_effect=error)
    if failure == "status":
        fault = patch("simscale.utils.recorders.print", interrupt, create=True)
    with fault, pytest.raises(exc_type, match="submission interrupted"):
        rec.save_streamed_replay_episode()
    assert rec.episode_count == 1
    if not batched:
        _record_frames(rec)
    before = _png_contents(rec.root) if failure != "status" else {}
    _assert_stopped(rec, error)
    assert rec.dataset.image_writer is None
    assert rec.episode_count == len(list(rec.root.rglob("*.parquet"))) == 1
    if failure == "status":
        assert len(list(rec.root.rglob("*.png"))) == (2 if batched else 0)
    else:
        assert len(before) == (6 if batched else 4)
        assert _png_contents(rec.root) == before
        assert not list(rec.root.rglob("*.mp4"))
        with closing(_recorder(rec.root, resume=True)) as resumed:
            assert resumed.episode_count == 1
            resumed.consolidate()
    _assert_camera_videos(rec.root / FRONT_VIDEO, rec.root / REAR_VIDEO)


@pytest.mark.parametrize("ordinary", [False, True])
def test_replay_table_write_failed(rec: Recorder, ordinary: bool) -> None:
    _record_frames(rec)
    error = OSError(errno.ENOSPC, "disk full", str(rec.root / FIRST_TABLE))
    fault = patch.object(rec.dataset, "_save_episode_table", side_effect=error)
    if ordinary:
        with fault, closing(rec):
            assert rec.save_episode()
            for error_type in (OSError, RuntimeError):
                with pytest.raises(error_type, match="disk full"):
                    rec.flush_replay_frames()
        return
    with fault, pytest.raises(OSError, match="disk full") as exc, closing(rec):
        rec.save_streamed_replay_episode()
    assert "save_streamed_replay_episode" in [f.name for f in exc.traceback]
    with patch.object(rec, "_check_metadata_targets", side_effect=OSError):
        _assert_stopped(rec, error)
    assert rec.episode_count == 0
    assert len(_png_contents(rec.root)) == 4
    assert not (rec.root / FIRST_TABLE).exists()


@pytest.mark.parametrize("published", [False, True])
def test_interrupted_replay_manifest(rec: Recorder, published: bool) -> None:
    _record_frames(rec)
    manifest = rec.root / "meta/episodes.jsonl"
    module = import_module("lerobot.common.datasets.lerobot_dataset")
    append = module.append_jsonlines

    def interrupt(row: dict[str, object], path: Path) -> None:
        if path != manifest or published:
            append(row, path)
        if path == manifest:
            raise OSError(errno.ENOSPC, "disk full", str(path))

    fault = patch.object(module, "append_jsonlines", interrupt)
    with fault, pytest.raises(OSError, match=r"episodes\.jsonl"):
        rec.save_streamed_replay_episode()
    with pytest.raises(OSError, match=r"episodes\.jsonl") as caught:
        rec.close()
    assert caught.value.errno == errno.ENOSPC
    if not published:
        assert str(manifest) in caught.value.__notes__[-1]
    assert rec.episode_count == int(published)
    assert manifest.exists() == published
    assert len(_png_contents(rec.root)) == 4
    assert not list(rec.root.rglob("*.mp4"))


def test_incomplete_replay_metadata_blocks_cleanup(rec: Recorder) -> None:
    module = import_module("lerobot.common.datasets.lerobot_dataset")
    write = module.write_json

    def interrupt(data: dict[str, object], path: Path) -> None:
        write(data, path)
        if path == rec.root / "meta/info.json":
            release.set()
            raise OSError(errno.EIO, "interrupted", str(path))

    with _hold_encode(rec, 2, fail=False) as release:
        fault = patch.object(module, "write_json", interrupt)
        with fault, pytest.raises(OSError, match="interrupted") as caught:
            rec.save_streamed_replay_episode(2)
    with pytest.raises(ValueError, match=r"episodes\.jsonl"):
        rec.close()
    assert any("episodes.jsonl" in note for note in caught.value.__notes__)
    assert rec.episode_count == 1
    assert len(_png_contents(rec.root)) == 8


@contextmanager
def _hold_encode(rec: Recorder, limit: int, *, fail: bool) -> Generator[Event]:
    started, release = Event(), Event()
    encode = rec.encode_replay_episode_and_cleanup

    def delay(index: int) -> None:
        started.set()
        assert release.wait(20)
        if fail:
            assert isinstance(rec.dataset, RecordingDataset)
            with rec.dataset.flushing():
                raise OSError(errno.EIO, "disk error", f"camera-{index}")
        encode(index)

    hook = patch.object(rec, "encode_replay_episode_and_cleanup", wraps=delay)
    with hook as encoder, ExitStack() as stack:
        stack.callback(release.set)
        _record_frames(rec)
        assert rec.save_streamed_replay_episode(limit)
        assert started.wait(20)
        _record_frames(rec)
        yield release
        encoder.assert_called_once_with(0)


@pytest.mark.parametrize("method", ["exception", "_wait_image_writer"])
def test_interrupted_queue_wait(rec: Recorder, method: str) -> None:
    with _hold_encode(rec, 1, fail=False):
        job = vars(rec)["_pending_replay_encodes"][0]
        target = job if method == "exception" else rec.dataset
        fault = patch.object(target, method, side_effect=KeyboardInterrupt)
        with fault, pytest.raises(KeyboardInterrupt):
            rec.save_streamed_replay_episode()
    for op in (rec.start_recording, rec.discard_episode):
        with pytest.raises(RuntimeError, match="unfinished"):
            op()
    rec.wait_for_pending_replay_encodes()
    rec.flush_replay_frames()
    assert rec.episode_count == 1 and len(_png_contents(rec.root)) == 4
    _record_second_environment(rec)
    with pytest.raises(RuntimeError, match="unfinished"):
        rec.save_episode(1)
    assert rec.save_streamed_replay_episode()
    with pytest.raises(ValueError, match="one environment"):
        rec.save_streamed_replay_episode()
    assert rec.save_episode(1)
    rec.consolidate()
    rec.close()
    assert rec.episode_count == 3
    rows = (rec.root / "meta/episodes.jsonl").read_text().splitlines()
    assert [json.loads(row)["length"] for row in rows] == [2, 2, 1]


@pytest.mark.parametrize("interrupt", [False, True])
def test_replay_failure_during_wait(rec: Recorder, interrupt: bool) -> None:
    with _hold_encode(rec, 1, fail=True) as release:
        wait = rec.wait_for_pending_replay_encodes

        def unblock() -> None:
            release.set()
            if interrupt:
                raise KeyboardInterrupt
            wait()

        error = KeyboardInterrupt if interrupt else OSError
        hook = patch.object(rec, "wait_for_pending_replay_encodes", unblock)
        with hook, pytest.raises(error, match="camera-0"):
            (rec.close if interrupt else rec.save_episode)()
    with pytest.raises(OSError, match="camera-0"):
        rec.close()
    assert rec.episode_count == 1
    assert len(_png_contents(rec.root)) == 4


@pytest.mark.parametrize("early", [False, True])
def test_replay_dual_failure(rec: Recorder, early: bool) -> None:
    with _hold_encode(rec, 2, fail=True) as release:
        pool = vars(rec)["_replay_encode_executor"]
        job = vars(rec)["_pending_replay_encodes"][0]
        exception = job.exception

        def finish() -> BaseException | None:
            release.set()
            return exception(timeout=20)

        def interrupt(*_args: object) -> None:
            if early:
                assert isinstance(finish(), OSError)
                raise KeyboardInterrupt("submission interrupted")
            raise OSError(errno.EIO, "submission interrupted", "job.log")

        error = KeyboardInterrupt if early else OSError
        with (
            patch.object(job, "exception", finish),
            patch.object(pool, "submit", interrupt),
            pytest.raises(error, match="submission interrupted") as exc,
        ):
            rec.save_streamed_replay_episode(2)
        assert "camera-0" in "".join(traceback.format_exception(exc.value))
    for op in (rec.wait_for_pending_replay_encodes, rec.close):
        with pytest.raises(OSError, match="camera-0") as caught:
            op()
        notes = getattr(caught.value, "__notes__", [])
        assert sum("submission interrupted" in note for note in notes) == 1
        if not early:
            assert any("job.log" in note for note in notes)
    assert len(_png_contents(rec.root)) == 8


@pytest.mark.parametrize("stage", [
    "exception", "_check_metadata_targets",
    "_validate_media_paths", "_add_checked_frame",
])
def test_queued_replay_keeps_first_error(rec: Recorder, stage: str) -> None:
    def finish_worker(*args: object, **kwargs: object) -> object:
        if full:
            assert len(_png_contents(rec.root)) == 16
        release.set()
        if not full:
            with pytest.raises(OSError, match="camera-0"):
                rec.wait_for_pending_replay_encodes()
        return original(*args, **kwargs)

    with _hold_encode(rec, 3, fail=True) as release:
        for _ in range(2):
            assert rec.save_streamed_replay_episode(3)
            _record_frames(rec)
        assert len(_png_contents(rec.root)) == 12
        buffers = vars(rec)["_episode_frames"]
        images = [weakref.ref(frame[REAR_KEY]) for frame in buffers[0]]
        full = stage == "exception"
        target = vars(rec)["_pending_replay_encodes"][0] if full else rec
        original = getattr(target, stage)
        hook = patch.object(target, stage, finish_worker)
        with hook, pytest.raises(OSError, match="camera-0"):
            rec.save_streamed_replay_episode(3 if full else 4)
        if stage != "_add_checked_frame":
            with pytest.raises(OSError, match="camera-0"):
                rec.start_recording()
        _record_vector_frame(rec, "action", 0, 0, torch.float32)
        with pytest.raises(OSError, match="camera-0"):
            rec.save_streamed_replay_episode(3)
        assert rec.episode_count == len(list(rec.root.rglob("*.parquet"))) == 3
        images.append(weakref.ref(buffers[0][-1][REAR_KEY]))
        err = OSError(errno.EIO, "shutdown failed", "writer.log")
        stop = patch.object(rec.dataset, "stop_image_writer", side_effect=err)
        with stop, pytest.raises(OSError, match="camera-0") as caught:
            rec.close()
        rec.dataset.stop_image_writer()
        assert all(ref() is None for ref in images)
        assert str(err) in caught.value.__notes__[-1]
        assert sum(f.name == "run" for f in caught.traceback) == 1
    expected = 12 if stage == "_add_checked_frame" else 16
    assert len(_png_contents(rec.root)) == expected
    assert not list(rec.root.rglob("*.mp4"))


@pytest.mark.parametrize("replay", [False, True])
@pytest.mark.parametrize("case", [
    "meta/stats.json", "meta/info.json", "meta/episodes.jsonl",
    "meta/tasks.jsonl", "meta", "videos", "videos/chunk-000", REAR_VIDEO,
    f"videos/chunk-000/{REAR_KEY}", "data", "data/chunk-000", ".", "..",
    FIRST_TABLE, "alter_stats", "alter_mp4",
    "interrupt", "cleanup", "final", "removed", "encode", "published",
    "other_video",
])
def test_flush_failure(tmp_path: Path, replay: bool, case: str) -> None:
    root = _saved_root(tmp_path, 2)
    original = _png_contents(root)
    stats = root / "meta/stats.json"
    if replay and case in ("meta/stats.json", "alter_stats"):
        stats.write_text(ACTION_STATS)
    late = {"alter_stats": stats, "alter_mp4": root / FRONT_VIDEO}
    target = late.get(case, (root / case).resolve())
    if case == "other_video":
        target = (root / FRONT_VIDEO).with_name("episode_000001.mp4")
        _write_media(target, 2)
    if case == "interrupt":
        target = root / FIRST_TABLE
    if case in ("cleanup", "final", "removed"):
        target = stats.parent
    if case in ("encode", "published"):
        target = (root / REAR_IMAGES).parent
    marker = root / "meta/.pending-flush"
    warning = "Verify.*interrupted flush.*" + re.escape(str(marker))
    last = "episode_000000.mp4" if replay else "episode_000001.mp4"
    last_video = (root / REAR_VIDEO).with_name(last)
    sync = os.fsync
    stats_done = metadata_synced = False

    def fail(fd: int) -> None:
        nonlocal stats_done, metadata_synced
        armed = case not in ("final", "published") or metadata_synced
        if case == "cleanup":
            armed = last_video.is_file() and (
                replay or (root / "meta/metadata.json").is_file()
            )
        if case == "removed":
            armed = not marker.exists()
        if armed and case not in late and _descriptor_matches(fd, target):
            if case == "other_video":
                assert not metadata_synced
            if case == "interrupt":
                assert marker.is_file()
                raise KeyboardInterrupt(str(target))
            if case == "encode":
                assert (target / ".publishing-0").is_dir()
                assert not (root / REAR_VIDEO).exists()
            if case == "published":
                assert not (target / ".publishing-0").exists()
            raise OSError(5, "Input/output error")
        sync(fd)
        metadata_synced |= _descriptor_matches(fd, root / "meta/tasks.jsonl")
        stats_done |= case == "alter_stats" and _descriptor_matches(fd, stats)
        if stats_done and _descriptor_matches(fd, stats.parent):
            stats.write_text("{}")
        if case == "alter_mp4" and _descriptor_matches(fd, last_video):
            target.write_bytes(b"corrupt")

    error = ValueError if case in late else OSError
    reason = "video changed" if case == "alter_mp4" else re.escape(str(target))
    if case == "interrupt":
        error = KeyboardInterrupt
    if case == "alter_stats":
        reason = "changed after validation.*stats[.]json"
    recorder = closing(_recorder(root, resume=True))
    failure = pytest.raises(error, match=reason)

    def cleanup(rec: Recorder) -> None:
        if replay:
            rec.encode_replay_episode_and_cleanup(0)
        else:
            rec.consolidate(run_compute_stats=True)

    with recorder as rec:
        with patch("os.fsync", fail), failure:
            cleanup(rec)
        if case not in late:
            with pytest.raises(ValueError, match=warning):
                rec.encode_replay_episode_and_cleanup(0)
            with pytest.raises(ValueError, match=warning):
                rec.consolidate()
            with pytest.raises(ValueError, match=warning):
                _recorder(root, resume=True).close()
            assert _png_contents(root) == original
            marker.rename(tmp_path / "saved-marker")
            with pytest.raises(ValueError, match=warning):
                _record_frames(rec)
                rec.save_streamed_replay_episode()
    assert _png_contents(root) == original
    if case == "alter_mp4":
        with closing(_recorder(root, resume=True)) as resumed:
            resumed.consolidate(run_compute_stats=True)
        assert not list(root.rglob("*.png"))
        videos = list((root / "videos").rglob("*.mp4"))
        assert len(videos) == 4
        for video_path in videos:
            with av.open(str(video_path)) as video:
                assert len(list(video.decode(video=0))) == 2


@pytest.mark.parametrize("reader", [
    "hashlib.file_digest", "pyarrow.parquet.ParquetFile",
])
def test_missing_table_stops_replay_before_encoding(
    root: Path, reader: str,
) -> None:
    table = root / FIRST_TABLE
    original = _png_contents(root)
    assert len(original) == 4

    with closing(_recorder(root, resume=True)) as recorder:
        error = OSError(errno.EIO, "read failed")
        read = patch(reader, side_effect=error)
        with read, pytest.raises(OSError, match=re.escape(str(table))) as exc:
            recorder.encode_replay_episode_and_cleanup(0)
        assert exc.value is error
        assert exc.value.errno == errno.EIO
        assert _png_contents(root) == original
        table.unlink()
        missing = re.escape(f"Missing dataset media: {table}")
        with (
            patch.object(recorder.dataset, "encode_episode_videos") as encode,
            pytest.raises(ValueError, match=rf"^{missing}$"),
        ):
            recorder.encode_replay_episode_and_cleanup(0)
        encode.assert_not_called()

    assert _png_contents(root) == original
    assert not list(root.rglob("*.mp4"))


@pytest.mark.parametrize("damage", ["truncated", "corrupt_page", "snappy"])
def test_unreadable_table_keeps_sources(root: Path, damage: str) -> None:
    table = root / FIRST_TABLE
    original = _png_contents(root)
    assert len(original) == 4

    parquet = import_module("pyarrow.parquet")
    with closing(_recorder(root, resume=True)) as recorder:
        if damage == "snappy":
            parquet.write_table(parquet.read_table(table), table,
                                compression="snappy", use_dictionary=False)
        data = bytearray(table.read_bytes())
        if damage == "truncated":
            table.write_bytes(data[:12])
            with pytest.raises(import_module("pyarrow").ArrowInvalid):
                parquet.read_metadata(table)
        else:
            metadata = parquet.read_metadata(table)
            column = metadata.row_group(0).column(0)
            offset = column.data_page_offset
            if damage == "snappy":
                end = offset + column.total_compressed_size
                data[end - 6:end] = bytes([255]) * 6
            else:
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
    table = root / FIRST_TABLE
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
        table.write_bytes((other / FIRST_TABLE).read_bytes())
        with pytest.raises(ValueError, match=replay_error):
            recorder.encode_replay_episode_and_cleanup(0)

    assert _png_contents(root) == original
    _assert_resume_rejected_before_load(root, count_error)
    assert _png_contents(root) == original


def test_replay_keeps_sources_if_table_lost_after_encoding(root: Path) -> None:
    table = root / FIRST_TABLE
    original = _png_contents(root)

    with closing(_recorder(root, resume=True)) as recorder:
        dataset = recorder.dataset
        assert isinstance(dataset, RecordingDataset)
        encode = dataset.encode_episode_videos

        def lose_table(index: int) -> object:
            videos = encode(index)
            table.unlink()
            return videos

        missing = re.escape(f"Missing dataset media: {table}")
        with (
            patch.object(dataset, "encode_episode_videos", lose_table),
            pytest.raises(ValueError, match=rf"{missing}$"),
        ):
            recorder.encode_replay_episode_and_cleanup(0)

    assert not table.exists()
    assert _png_contents(root) == original


def _assert_index_rejected(root: Path, match: str) -> None:
    with pytest.raises(ValueError, match=match) as error:
        _recorder(root, resume=True).close()
    assert str(root / FIRST_TABLE) in str(error.value)


def test_resume_rejects_wrong_episode_table(tmp_path: Path) -> None:
    root = _saved_root(tmp_path, count=2)
    second = root / "data/chunk-000/episode_000001.parquet"
    (root / FIRST_TABLE).write_bytes(second.read_bytes())
    original = _png_contents(root)
    assert len(original) == len(set(original.values())) == 8

    _assert_index_rejected(root, r"Wrong episode_index for episode 0$")
    assert _png_contents(root) == original


@pytest.mark.parametrize("indices", [[0, 1], [1, 0], [1, 1]])
def test_rejects_other_episode_task(root: Path, indices: list[int]) -> None:
    with closing(_recorder(root, resume=True)) as recorder:
        recorder.task_name = "other"
        _record_frames(recorder)
        assert recorder.save_episode()
    original = _png_contents(root)
    tasks = (root / "meta/tasks.jsonl").read_text().splitlines()
    assert json.loads(tasks[1]) == {"task_index": 1, "task": "other"}
    error = "Wrong task_index for episode 0$"
    with closing(_recorder(root, resume=True)) as recorder:
        with _edit_episode_table(root) as columns:
            columns["task_index"] = indices
        with pytest.raises(ValueError, match=error):
            recorder.encode_replay_episode_and_cleanup(0)
    assert _png_contents(root) == original
    _assert_index_rejected(root, error)
    assert _png_contents(root) == original


@pytest.mark.parametrize("batch_size", [1, 2])
@pytest.mark.parametrize("column,values,message", [
    ("action", [[0] * 14, None], "Null value in action for episode 1"),
    (
        "action", [[0] * 14, [0] * 13 + [None]],
        "Null value in action for episode 1",
    ),
    (
        "observation.state", [[0] * 14, [0] * 13 + [float("inf")]],
        r"Nonfinite value in observation[.]state for episode 1: inf",
    ),
    (
        "timestamp", [0, float("nan")],
        "Nonfinite value in timestamp for episode 1: nan",
    ),
    ("timestamp", [0, None], "Null value in timestamp for episode 1"),
    ("task_index", [0, None], "Null value in task_index for episode 1"),
    (
        "task_index", [0, 99],
        r"99, expected one of \[0\][.] Wrong task_index for episode 1",
    ),
    (
        "frame_index", [0, 0],
        "0, expected 1[.] Wrong frame_index for episode 1",
    ),
    ("index", [2, 1], "1, expected 3[.] Wrong index for episode 1"),
    (
        "timestamp", [-0.00008, 1 / 30 + 0.00008],
        ".*Wrong timestamp spacing for episode 1",
    ),
])
def test_invalid_last_batch_preserves_all_sources(
    tmp_path: Path, column: str, values: list[object], message: str,
    batch_size: int,
) -> None:
    root = _saved_root(tmp_path, 2)
    original = _png_contents(root)
    reader = import_module("pyarrow.parquet").ParquetFile
    batches = partialmethod(reader.iter_batches, batch_size=batch_size)
    with closing(_recorder(root, resume=True)) as rec:
        for video in (root / FRONT_VIDEO, root / REAR_VIDEO):
            _write_media(video.with_name("episode_000001.mp4"), 2)
        with _edit_episode_table(root, NEXT_TABLE) as columns:
            columns[column] = values
        with (
            patch.object(reader, "iter_batches", batches),
            pytest.raises(ValueError, match=rf"row 1: {message}$"),
        ):
            rec.consolidate()
    assert _png_contents(root) == original


INVALID_INDICES = (
    ("frame_index", [0, 0]),
    ("index", [2, 3]),
    ("index", [0, 3]),
    ("episode_index", [0, 1]),
    ("task_index", [0, 999]),
)


@pytest.mark.parametrize("column,values", INVALID_INDICES)
def test_resume_rejects_invalid_indices(
    root: Path, column: str, values: list[int]
) -> None:
    with _edit_episode_table(root) as columns:
        columns[column] = values
    original = _png_contents(root)

    _assert_index_rejected(root, rf"Wrong {column} for episode 0$")
    assert _png_contents(root) == original


@pytest.mark.parametrize(
    "column,values",
    [*INVALID_INDICES, ("task_index", [999, 999])],
)
def test_replay_rejects_indices_changed_after_resume(
    root: Path, column: str, values: list[int]
) -> None:
    original = _png_contents(root)
    with closing(_recorder(root, resume=True)) as recorder:
        with _edit_episode_table(root) as columns:
            columns[column] = values
        for video in (root / FRONT_VIDEO, root / REAR_VIDEO):
            _write_media(video, 2)
        error = rf"Wrong {column} for episode 0$"
        with pytest.raises(ValueError, match=error):
            recorder.encode_replay_episode_and_cleanup(0)

    assert _png_contents(root) == original


@pytest.mark.parametrize("column", ["action", "observation.state"])
@pytest.mark.parametrize("timing", ["resume", "cleanup"])
def test_missing_declared_table_column_keeps_sources(
    root: Path, column: str, timing: str
) -> None:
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
        (
            (1_000_000,) * 2, "none", "none",
            "row 0: .*Wrong timestamp for episode 0",
        ),
        (
            (50, 101, 50), "rounded", "rounded",
            "row 1: .*Wrong timestamp for episode 0",
        ),
        ((100, 50), "none", "none", r"Video timestamp mismatch .*\.rgb[12]"),
        ((-100, -50), "none", "none", r"Video timestamp mismatch .*\.rgb[12]"),
        ((-84,) * 3, "rounded", "none", r"Video timestamp mismatch .*\.rgb1"),
        ((-84,) * 3, "none", "rounded", r"Video timestamp mismatch .*\.rgb2"),
        (
            (-84,) * 3, "rounded", "rounded",
            r"Video timestamp mismatch .*\.rgb[12]",
        ),
        ((-99, 0, -99), "none", "none", None),
        ((-83,) * 3, "rounded", "rounded", None),
        ((83,) * 3, "rounded", "rounded", None),
        ((84,) * 3, "missing", "rounded", "Video timestamp mismatch"),
        ((84,) * 3, "missing", "missing", "Video timestamp mismatch"),
        ((84,) * 3, "rounded", "none", r"Video timestamp mismatch .*\.rgb1"),
        ((84,) * 3, "none", "rounded", r"Video timestamp mismatch .*\.rgb2"),
    ],
    ids=[
        "gap", "shift", "absolute", "table-late-limit", "table-early-limit",
        "table-early-front", "table-early-rear", "table-early-both",
        "valid", "table-early-rounded", "table-late-rounded",
        "existing-rear", "staged-front",
        "table-late-front", "table-late-rear",
    ],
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
        if front == "missing":
            def fake(_: Path, out: Path, *_a: object, **_k: object) -> None:
                _write_media(out, frames, "rounded")

            path = root / REAR_VIDEO
            if rear == "rounded":
                _write_media(path, frames, rear)
                check = recorder.check_camera_video
                pts, t_s = check(recorder.dataset, path, REAR_KEY, frames)
                assert isinstance(t_s, Fraction) and t_s == Fraction(1, 20000)
                assert pts.tolist() == [0, 667, 1333]
            target = "simscale.utils.recorders.encode_video_frames"
            guard = patch(target, fake) if rear == "missing" else nullcontext()
            with guard, pytest.raises(ValueError, match=error):
                recorder.consolidate()
            assert not (root / FRONT_VIDEO).exists()
            assert _png_contents(root) == original
            path.unlink(missing_ok=True)
            recorder.consolidate()
            assert not list(root.rglob("*.png"))
            return
        _write_media(root / FRONT_VIDEO, frames, front)
        _write_media(root / REAR_VIDEO, frames, rear)
        outcome = (
            nullcontext() if error is None
            else pytest.raises(ValueError, match=rf"{error}$")
        )
        with outcome:
            recorder.encode_replay_episode_and_cleanup(0)

    if error is not None:
        assert _png_contents(root) == original
        return

    assert not list(root.rglob("*.png"))
    episode = json.loads(_regular_bytes(root / "meta/episodes.jsonl"))
    assert episode["length"] == frames
    for path in (root / FRONT_VIDEO, root / REAR_VIDEO):
        with av.open(str(path)) as video:
            decoded = list(video.decode(video=0))
            assert len(decoded) == episode["length"]
            assert not any(frame.is_corrupt for frame in decoded)


VECTOR_POSITIONS = ((0, 0), (1, 13))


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
    root: Path,
    column: str,
    bad: float | None,
    reason: str,
    frame: int,
    component: int,
) -> None:
    original = _png_contents(root)
    with closing(_recorder(root, resume=True)) as recorder:
        with _edit_episode_table(root) as columns:
            columns[column][frame][component] = bad
        if bad is None:
            parquet = import_module("pyarrow.parquet")
            with parquet.ParquetFile(root / FIRST_TABLE) as source:
                vector = source.read(columns=[column])[column].combine_chunks()
            assert vector.null_count == 0
            assert vector.values.null_count == 1
        for video in (root / FRONT_VIDEO, root / REAR_VIDEO):
            _write_media(video, 2)
        error = rf"{reason} value in {re.escape(column)}\b"
        with pytest.raises(ValueError, match=error):
            recorder.encode_replay_episode_and_cleanup(0)

    assert _png_contents(root) == original


def _record_vector_frame(
    recorder: Recorder, key: str, value: float, component: int,
    dtype: torch.dtype,
) -> None:
    state = torch.arange(14, dtype=dtype).unsqueeze(0)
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
@pytest.mark.parametrize("bad,dtype", [
    (torch.nan, torch.float32), (torch.inf, torch.float32),
    (-torch.inf, torch.float32), (1e40, torch.float64),
])
def test_nonfinite_vector_is_not_published(
    tmp_path: Path,
    mode: str,
    key: str,
    bad: float,
    dtype: torch.dtype,
    frame: int,
    component: int,
    trailing_frame: bool,
) -> None:
    root = tmp_path / "recording"
    rec = _recorder(root, resume=False)
    with patch.object(rec.dataset, "save_episode") as publish, closing(rec):
        _record_frames(rec, n=frame)
        _record_vector_frame(rec, key, bad, component, dtype)
        if trailing_frame:
            _record_vector_frame(rec, key, 0.0, component, dtype)
        error = (
            f"Nonfinite value in {key} for episode 0 frame {frame}: "
            f"{key}[{component}]={bad} as float32"
        )
        match = rf"^{re.escape(error)}$"
        if mode == "replay":
            for _ in range(2):
                with pytest.raises(ValueError, match=match):
                    rec.save_streamed_replay_episode()
        else:
            with pytest.raises(ValueError, match=match):
                assert rec.save_episode()
                rec.wait_for_pending_saves()
            with pytest.raises(RuntimeError, match="Cannot continue"):
                rec.save_episode()
            _record_vector_frame(rec, key, 0.0, component, dtype)
            with pytest.raises(RuntimeError, match="Cannot continue"):
                rec.save_episode()

    publish.assert_not_called()
    episodes = root / "meta/episodes.jsonl"
    assert not episodes.exists() or _regular_bytes(episodes) == b""
    info = json.loads((root / "meta/info.json").read_text())
    assert info["total_episodes"] == 0
    assert not list(root.rglob("*.parquet"))


@pytest.mark.parametrize("change", ["truncate", "replace", "overwrite"])
def test_table_changed_during_sync_keeps_pngs(root: Path, change: str) -> None:
    original = _png_contents(root)
    table = root / FIRST_TABLE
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
                if change == "overwrite":
                    table.write_bytes(bytes(table.stat().st_size))
                    os.utime(table, ns=(0, 0))
                elif change == "truncate":
                    table.write_bytes(table.read_bytes()[:12])
                else:
                    replacement = table.with_name("replacement.tmp")
                    replacement.write_bytes(table.read_bytes())
                    replacement.replace(table)

        error = re.escape(f"Dataset file changed after validation: {table}")
        with (
            patch("os.fsync", side_effect=alter_after_table_sync),
            pytest.raises(ValueError, match=rf"{error}$"),
        ):
            recorder.encode_replay_episode_and_cleanup(0)
        assert changed

    assert _png_contents(root) == original


@pytest.mark.parametrize("column,value", [
    ("episode_index", 0), ("index", 0), ("task_index", 99),
    ("action", [None] * 14), ("observation.state", [float("inf")] * 14),
])
def test_bad_later_row(tmp_path: Path, column: str, value: object) -> None:
    root = _saved_root(tmp_path, 2)
    original = _png_contents(root)
    path = sorted(root.rglob("*.parquet"))[-1]
    parquet = import_module("pyarrow.parquet")
    with closing(_recorder(root, resume=True)) as recorder:
        table = parquet.read_table(path)
        rows = table.to_pylist()
        rows[-1][column] = value
        parquet.write_table(table.from_pylist(rows, table.schema), path)
        with pytest.raises(ValueError, match=rf" {re.escape(column)} for "):
            recorder.consolidate(run_compute_stats=True)
    assert _png_contents(root) == original


@pytest.mark.parametrize("file,data,msg", [
    ("meta/episodes.jsonl", b'{}\n{', r"episodes\.jsonl.*2"),
    ("meta/tasks.jsonl", b'{"task":"broken"}', r"tasks\.jsonl.*1"),
    ("meta/tasks.jsonl", b"",
     r"tasks\.jsonl requires unique tasks.*got \{\}$"),
    ("meta/tasks.jsonl", b'{"task_index":0,"task":"changed"}',
     r"tasks\.jsonl does not match loaded tasks$"),
    *[("meta/info.json", b, r"info\.json")
      for b in (b"{", b"axes", b"float", b"utf-16", b"utf-32", b"utf-8-sig")],
    ("meta/episodes.jsonl", b"bool", r"episodes\.jsonl"),
    ("meta/stats.json", b'{"action":{}}', r"stats\.json.*action"),
    ("meta/stats.json", b'{"action":{"mean":{}}}', r"stats\.json.*action"),
    ("meta/stats.json", (ACTION_STATS[:-1] + ', "x": {}}').encode(),
     "feature 'x' does not match loaded statistics"),
    *[("meta/stats.json", data, r"stats\.json") for data in (b"{", b"{}")],
    ("meta/stats.json", ACTION_STATS.replace("1.0", "true", 1).encode(),
     "Expected numeric values"),
    ("meta/stats.json", ACTION_STATS.replace("1.0", "2", 1).encode(),
     "Statistic action.mean .*does not match"),
    ("meta/.pending-table-flush", b"", "pending-table-flush"),
    ("data/chunk-000/episode_000002.parquet", b"partial", r"000002\.parquet"),
])
def test_replay_file(tmp_path: Path, file: str, data: bytes, msg: str) -> None:
    root = _saved_root(tmp_path, 2)
    original = _png_contents(root)
    path = root / file
    if path.name == "stats.json":
        path.write_text(ACTION_STATS)
    elif data == b"axes":
        info = json.loads(path.read_text())
        camera = info["features"][REAR_KEY]
        camera["names"] = dict.fromkeys(camera["names"])
        path.write_text(json.dumps(info))
        fault = patch("json.dump", partial(json.dump, sort_keys=True))
        error = pytest.raises(ValueError, match=msg)
        with _preserve_pngs(root, 2) as rec, fault, error:
            rec.consolidate()
        assert path.read_text() == json.dumps(info)
        data = json.dumps(info, sort_keys=True).encode()
    with closing(_recorder(root, resume=True)) as rec:
        if data.startswith(b"utf-"):
            path.write_bytes(path.read_text().encode(data.decode()))
        elif data == b"float":
            info = json.loads(path.read_text())
            info["total_episodes"] = 2.0
            path.write_text(json.dumps(info))
        elif data == b"bool":
            rows = list(map(json.loads, path.read_text().splitlines()))
            rows[0]["episode_index"] = False
            path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        else:
            path.write_bytes(data)
        with pytest.raises(ValueError, match=msg):
            rec.encode_replay_episode_and_cleanup(0)
        if path.suffix == ".parquet":
            assert path.read_bytes() == data
    assert _png_contents(root) == original


@pytest.mark.parametrize("fail", [False, True])
def test_cleanup_waits_for_next_save(tmp_path: Path, fail: bool) -> None:
    root = _saved_root(tmp_path)
    table = root / FIRST_TABLE
    writing, waiting, lock = Event(), Event(), Lock()
    with closing(_recorder(root, resume=True)) as rec:
        publish = rec.dataset.meta.save_episode
        sync = os.fsync
        flushed: list[Path] = []

        def save(i: int, n: int, task: str, task_id: int) -> None:
            writing.set()
            assert waiting.wait(10)
            second = root / NEXT_TABLE
            assert second in flushed
            assert second.parent in flushed[flushed.index(second) + 1:]
            publish(i, n, task, task_id)

        def start_save(fd: int) -> None:
            sync(fd)
            flushed.append(Path(f"/proc/self/fd/{fd}").readlink())
            if fail and flushed[-1].suffix == ".png":
                raise OSError(errno.ENOENT, "failed flush")
            if _descriptor_matches(fd, table):
                _record_frames(rec)
                assert rec.save_episode()
                assert writing.wait(10)

        def acquire() -> None:
            if not lock.acquire(blocking=False):
                waiting.set()
                lock.acquire()

        saving = patch.object(rec.dataset.meta, "save_episode", save)
        locking = patch.object(rec, "_metadata_write_lock")
        with locking as guard, saving, patch("os.fsync", start_save):
            guard.__enter__.side_effect = acquire
            guard.__exit__.side_effect = lock.__exit__
            if fail:
                with pytest.raises(FileNotFoundError, match=r"\.png"):
                    rec.encode_replay_episode_and_cleanup(0)
                assert (root / "meta/.pending-flush").exists()
                assert len(_png_contents(root)) == 8
                return
            rec.encode_replay_episode_and_cleanup(0)
            rec.wait_for_pending_saves()
        assert not (root / REAR_IMAGES).exists()
        pending = list(root.rglob("*.png"))
        assert len(pending) == 4
        published = flushed.index(root / "meta/info.json")
        for path in pending:
            assert path in flushed
            assert path.parent in flushed[flushed.index(path) + 1:published]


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
    front: Path, rear: Path, *, reused_front: bool = False, episode: int = 0,
) -> None:
    timestamp_tolerance_s = 100e-6
    front_levels = (0, 0) if reused_front else (10, 20)
    rear_levels = (245 - 16 * episode, 235 - 16 * episode)
    for path, levels in ((front, front_levels), (rear, rear_levels)):
        with av.open(str(path)) as video:
            assert video.metadata["major_brand"] in {"isom", "mp41", "mp42"}
            assert not video.streams.audio
            (stream,) = video.streams.video
            assert (stream.frames, stream.average_rate) == (2, 30)
            assert stream.codec_context is not None
            assert stream.codec_context.name == "h264"
            frames = zip(video.decode(stream), levels, strict=True)
            for index, (frame, level) in enumerate(frames):
                assert not frame.is_corrupt
                assert (frame.width, frame.height) == (16, 12)
                assert frame.format.name == "yuv420p"
                assert frame.time is not None
                assert abs(frame.time - index / 30) < timestamp_tolerance_s
                rgb = frame.to_ndarray(format="rgb24")
                assert abs(rgb.astype(int) - level).max() <= 4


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
                video.streams = Mock(audio=[], video=[stream])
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


@pytest.mark.parametrize("damage", [
    "header", *(k for k in VIDEO_ERRORS if k != "edge"),
])
@pytest.mark.parametrize("cleaned_front", [False, True])
@pytest.mark.parametrize("mode", ["batch", "replay", "note"])
def test_resume_rebuilds_invalid_video(
    root: Path, tmp_path: Path, damage: str, cleaned_front: bool, mode: str
) -> None:
    rear = root / REAR_VIDEO
    _write_media(rear, 1 if damage == "short" else 2, damage)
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
    assert not cleaned_front or front.read_bytes() == original_front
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
    source = root / FIRST_TABLE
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


VIDEO_FILE = "episode_{episode_index:06d}.mp4"
VIDEO_STEM = "{video_key}/episode_{episode_index:06d}"
RESERVED = "is inside a reserved folder: {path}"
NONCANONICAL = "is not a canonical relative path: {relative}"
LINKED = "goes through a symlink: {path}"
CLASH = "shares destination {path} with video_path for episode 0 camera {peer}"
IN_DATA = "must stay outside data/: {path}"
NESTED_OUTPUT = "/{video_key}/episode_000000/output/" + VIDEO_FILE


@pytest.mark.parametrize("template,episodes,linked,reasons", [
    (f"images/{VIDEO_STEM}/video.mp4", 1, False, (RESERVED,)),
    (f"images/encoded/{VIDEO_STEM}.mp4", 1, False, (RESERVED,)),
    (f"images/{VIDEO_STEM}/../../../videos/{VIDEO_STEM}.mp4",
     1, False, (NONCANONICAL, RESERVED)),
    (f"videos/tmp/../{VIDEO_STEM}.mp4", 1, False, (NONCANONICAL,)),
    (f"videos/{VIDEO_FILE}", 1, False, (CLASH,)),
    ("videos/{video_key}.mp4", 2, False, (CLASH,)),
    (f"data/cameras/{VIDEO_STEM}.mp4", 1, False, (IN_DATA,)),
    ("images" + NESTED_OUTPUT, 1, False, (RESERVED,)),
    ("images" + NESTED_OUTPUT, 1, True, (RESERVED, LINKED)),
    ("custom" + NESTED_OUTPUT, 1, True, (LINKED,)),
])
def test_resume_rejects_unsafe_video_destinations(
    tmp_path: Path, template: str, episodes: int,
    linked: bool, reasons: tuple[str, ...],
) -> None:
    root = _saved_root(tmp_path, episodes)
    _set_video_path(root, template)
    original = _png_contents(root)
    index = episodes - 1
    keys = ("observation.images.rgb1", REAR_KEY)
    errors: list[str] = []
    links: dict[Path, Path] = {}
    for key, other in (keys, keys[::-1]):
        relative = template.format(video_key=key, episode_index=index)
        path = root / relative
        if linked:
            destination = root / "videos" / key
            destination.mkdir(parents=True)
            path.parent.parent.mkdir(parents=True, exist_ok=True)
            path.parent.symlink_to(destination, target_is_directory=True)
            links[path.parent] = destination
        owner = f"video_path for episode {index} camera {key}"
        peer = other if episodes == 1 else key
        for reason in reasons:
            detail = reason.format(path=path, relative=relative, peer=peer)
            errors.append(re.escape(f"{owner} {detail}"))

    _assert_resume_rejected_before_load(root, rf"^({'|'.join(errors)})$")
    assert _png_contents(root) == original
    assert not list(root.rglob("*.mp4", case_sensitive=False))
    for link, destination in links.items():
        assert link.readlink() == destination
        assert destination.resolve() == destination
        assert not list(destination.iterdir())


def test_replay_accepts_custom_video_paths(root: Path) -> None:
    _set_video_path(root, f"custom/{VIDEO_STEM}.mp4")

    with closing(_recorder(root, resume=True)) as recorder:
        recorder.encode_replay_episode_and_cleanup(0)

    front = root / "custom/observation.images.rgb1/episode_000000.mp4"
    rear = root / "custom" / REAR_KEY / "episode_000000.mp4"
    assert set(root.rglob("*.mp4", case_sensitive=False)) == {front, rear}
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
    source = root / REAR_FRAME
    assert sum(path.parent == source.parent for path in images) == 2
    backup = root.parent / "backup.png"
    with closing(_recorder(root, resume=True)) as recorder:
        source.replace(backup)
        source.symlink_to(backup)
        error = rf"^Expected a regular camera image: {re.escape(str(source))}$"
        with pytest.raises(ValueError, match=error):
            recorder.encode_replay_episode_and_cleanup(0)

    assert source.readlink() == backup
    assert not list(root.rglob("*.mp4", case_sensitive=False))
    assert set(root.rglob("*.png")) == images.keys()
    images[backup] = images.pop(source)
    _assert_files_preserved(images)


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
    files: dict[Path, bytes] = {}
    for index in (0, 1):
        table = root / f"data/chunk-000/episode_{index:06d}.parquet"
        files[table] = _regular_bytes(table)
        for key in ("observation.images.rgb1", REAR_KEY):
            path = root / "videos/chunk-000" / key / f"episode_{index:06d}.mp4"
            _write_media(path, 2)
            files[path] = path.read_bytes()
    frames = (root / "images").rglob("episode_000000/*.png")
    original = {path: _regular_bytes(path) for path in frames}
    assert len(original) == 4
    with closing(_recorder(root, resume=True)) as recorder:
        recorder.encode_replay_episode_and_cleanup(1)
        assert _png_contents(root) == original
        _assert_files_preserved(files)
        states = (path.stat() for path in files)
        assert len({(s.st_dev, s.st_ino) for s in states}) == len(files)
        rear1.unlink()
        os.link(front0, rear1)
        files[rear1] = files[front0]
        with pytest.raises(ValueError, match=_hardlink_error(front0, rear1)):
            recorder.encode_replay_episode_and_cleanup(0)

    assert _png_contents(root) == original
    assert os.path.samestat(rear1.lstat(), front0.lstat())
    _assert_files_preserved(files)


@pytest.mark.parametrize("timing", ["resume", "save"])
def test_linked_info_blocks_write(root: Path, timing: str) -> None:
    previous = _saved_episode_files(root)
    info = root / "meta/info.json"
    outside = root.parent / "outside-info.json"
    previous[outside] = previous.pop(info)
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


@pytest.mark.parametrize("kind", ["image", "table", "hardlink"])
def test_save_preserves_existing_media(root: Path, kind: str) -> None:
    previous = _saved_episode_files(root)
    first = root / FIRST_TABLE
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
    assert not list(root.rglob("*.mp4", case_sensitive=False))


@pytest.mark.parametrize("encode_videos", [False, True])
def test_video_collision_keeps_pngs(root: Path, encode_videos: bool) -> None:
    future = (root / REAR_VIDEO).with_name("episode_000001.mp4")
    previous = _saved_episode_files(root)
    expected: dict[Path, tuple[int, int, int]] = {}
    with closing(_recorder(root, resume=True)) as recorder:
        _write_media(future, 2)
        previous[future] = _regular_bytes(future)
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

    _assert_files_preserved(previous)
    assert set(root.rglob("*.png")) - previous.keys() == expected.keys()
    for path, color in expected.items():
        data = _regular_bytes(path)
        assert data.startswith(b"\x89PNG\r\n\x1a\n")
        assert data.endswith(b"\0\0\0\0IEND\xae\x42\x60\x82")
        with av.open(io.BytesIO(data), mode="r") as image:
            codec = image.streams.video[0].codec_context
            assert codec is not None
            codec.options = {"err_detect": "crccheck+explode"}
            (frame,) = image.decode(video=0)
            assert frame.format.name == "rgb24"
            assert (frame.width, frame.height) == (16, 12)
            assert frame.to_ndarray().tobytes() == bytes(color) * (16 * 12)


@pytest.mark.parametrize("case, denied", [
    ("parent", 0), ("symlink", 0), ("quarantine", 0), ("replay-ancestor", 0),
    ("replay-parent", 0), ("replay-symlink", 0), ("later-parent", 0),
    ("deferred", 0), ("long", 0), ("replay-long", 0), ("later-link", 0),
    *((case, bit) for case in DENIED_CASES for bit in (os.W_OK, os.X_OK)),
])
def test_blocked_video(tmp_path: Path, case: str, denied: int) -> None:
    count = 2 if case.startswith("later-") else 1
    root = _saved_root(tmp_path, count)
    video = root / REAR_VIDEO
    long_name = case.endswith("long")
    if case == "later-parent" or long_name:
        path = root / "meta/info.json"
        info = json.loads(path.read_text())
        limit = os.pathconf(root, "PC_NAME_MAX")
        name = "clip.mp4".rjust(limit + 1, "a") if long_name else "clip.mp4"
        info["video_path"] = "videos/{episode_index}/{video_key}/" + name
        path.write_text(json.dumps(info))
        video = root / f"videos/{count - 1}" / REAR_KEY / name
    extra = tmp_path / "outside/extra.mp4"
    extra.parent.mkdir()
    extra.write_bytes(b"keep")
    os.utime(extra.parent, ns=(0, 0))
    access = os.access

    def allowed(path: Path, mode: int) -> bool:
        blocked = path == video.parent and mode & denied
        return not blocked and access(path, mode)

    with closing(_recorder(root, resume=True)) as rec:
        parent = case.endswith("parent")
        expected: dict[Path, bytes] = {}
        if case == "deferred":
            _record_frames(rec)
            assert rec.save_episode()
            rec.wait_for_pending_saves()
            count += 1
            video = video.with_name("episode_000001.mp4")
            _write_media(video, 2)
            expected[video] = video.read_bytes()
            error = pytest.raises(ValueError, match="already exists")
        elif case == "later-link":
            video = video.with_name("episode_000001.mp4")
            front = (root / FRONT_VIDEO).with_name(video.name)
            _write_media(front, 2)
            video.parent.mkdir(parents=True, exist_ok=True)
            video.hardlink_to(front)
            expected = dict.fromkeys((front, video), front.read_bytes())
            error = pytest.raises(ValueError, match="shares a file")
        elif long_name:
            error = pytest.raises(OSError, match=f"Errno {errno.ENAMETOOLONG}")
        elif parent:
            video.parent.parent.mkdir(parents=True, exist_ok=True)
            video.parent.write_bytes(b"keep")
            error = pytest.raises(NotADirectoryError, match=REAR_KEY)
        elif denied:
            if not case.endswith("new-denied"):
                video.parent.mkdir(parents=True, exist_ok=True)
            error = pytest.raises(PermissionError, match=REAR_KEY)
        else:
            if case.endswith("symlink"):
                video.parent.mkdir(parents=True, exist_ok=True)
                video.symlink_to(extra)
                expected[video] = b"keep"
            elif case == "quarantine":
                (root / ".resume_quarantine").symlink_to(extra.parent)
            else:
                (root / "videos").symlink_to(extra.parent)
            error = pytest.raises(ValueError, match="symlink")
        images = _png_contents(root)
        assert len(images) == 4 * count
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
    assert {p: p.read_bytes() for p in root.rglob("*.mp4")} == expected
    assert case != "later-link" or video.stat().st_nlink == 2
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
import pathlib, runpy, sys
check = runpy.run_path(sys.argv[1])[{_check_cleanup.__name__!r}]
check(pathlib.Path(sys.argv[2]), sys.argv[3])
print("Cleanup rejected")"""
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
            (root / FIRST_TABLE).unlink()
            reason = r"Missing dataset media: .*episode_000000[.]parquet"
            with pytest.raises(ValueError, match=reason):
                rec.consolidate(run_compute_stats=False)
            return
        if kind == "image":
            path = root / REAR_FRAME
            path.unlink()
            error = pytest.raises(ValueError, match="regular camera image")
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


@pytest.mark.parametrize("dtype", ["image", "video"])
@pytest.mark.parametrize("names", [
    ["height", "channels", "width"], ["width", "height", "channels"], "wrong"])
def test_camera_axes(tmp_path: Path, dtype: str, names: object) -> None:
    root = tmp_path / "run"
    camera = {"dtype": dtype, "shape": (12, 16, 3), "names": names}
    with pytest.raises(ValueError, match="rgb2"):
        Recorder("local/test", str(root), features={REAR_KEY: camera}).close()
    assert not root.exists()


@pytest.mark.parametrize("dtype", ["image", "video"])
def test_bad_camera_input(tmp_path: Path, dtype: str) -> None:
    root = tmp_path / "run"
    robot = Mock(camera_names=["rgb2"], camera_lerobot_key=str)
    schema = {
        "action": {"shape": (14,), "dtype": "float32", "names": None},
        REAR_KEY: {"dtype": dtype, "shape": (12, 16, 3), "names": None},
    }
    rec = Recorder("local/test", str(root), robot_spec=robot, features=schema)
    with closing(rec), patch.object(rec.dataset, "add_frame") as add:
        rec.start_recording()
        obs = {"rgb2_camera_rgb": torch.zeros(1, 16, 12, 3)}
        rec.record_frame(obs, torch.zeros(1, 14))
        error = r"rgb2.*episode 0 frame 0.*Expected 16x12"
        with pytest.raises(ValueError, match=error):
            rec.flush_replay_frames()
        add.assert_not_called()
        assert not list(root.rglob("*.png"))


@pytest.mark.parametrize("trim", [0, 1])
@pytest.mark.parametrize("height,width", [(1, 32), (24, 1), (0, 32)])
def test_undersized_rgb(
    tmp_path: Path, height: int, width: int, trim: int,
) -> None:
    root = tmp_path / "run"
    robot = Mock(camera_names=["rgb2"], camera_lerobot_key=str)
    camera = {"dtype": "image", "shape": (12, 16, 3)}
    rec = Recorder(
        "local/test", str(root), features={REAR_KEY: camera}, robot_spec=robot,
        image_downsample_factor=2, discard_last_n_frames=trim,
    )
    with closing(rec):
        rec.start_recording()
        for h, w in [(24, 32), (height, width)]:
            rgb = torch.zeros(1, h, w, 3)
            rec.record_frame({"rgb2_camera_rgb": rgb}, torch.zeros(1, 14))
        if trim:
            assert rec.save_streamed_replay_episode()
            table = import_module("pyarrow.parquet").read_table(root / "data")
            assert table.num_rows == 1
        else:
            error = r"rgb2.*episode 0 frame 1.*Expected 16x12"
            with pytest.raises(ValueError, match=error):
                rec.save_streamed_replay_episode()
            assert not list(root.rglob("*.parquet"))


@pytest.mark.parametrize("case", [
    "joints", "grippers", "missing", "metadata",
    "unequal", "shifted", "partial",
])
def test_resume_state(tmp_path: Path, case: str) -> None:
    root = tmp_path / "run"
    column = {"shape": (14,), "names": None, "dtype": "int64"}
    features = {"action": column, "observation.state": column}
    for resume, schema in ((False, features), (True, {})):
        rec = Recorder("local/test", str(root), features=schema, resume=resume)
        with closing(rec):
            rec.start_recording()
            zeros = torch.zeros(1, 6 if case == "grippers" else 7)
            obs = {"left_arm_joint_pos": zeros, "right_arm_joint_pos": zeros}
            expected = [0] * 14
            if resume and case == "joints":
                obs["left_arm_joint_pos"] = torch.full((1, 7), 2**53 + 1)
                expected[:7] = [2**53 + 1] * 7
            if case == "grippers":
                obs["left_gripper_state"] = torch.tensor([2**63 - 1])
                obs["right_gripper_state"] = torch.zeros(1)
                expected[6] = 2**63 - 1
            if resume and case in {"missing", "unequal", "shifted", "partial"}:
                if case == "missing":
                    del obs["left_arm_joint_pos"]
                elif case == "partial":
                    obs["left_gripper_state"] = torch.ones(1)
                elif case == "unequal":
                    obs["left_arm_joint_pos"] = torch.zeros(1, 6)
                    obs["right_arm_joint_pos"] = torch.zeros(1, 8)
                else:
                    obs["left_arm_joint_pos"] = torch.zeros(1, 5)
                    obs["left_gripper_state"] = torch.ones(1)
                    obs["right_gripper_state"] = torch.ones(1)
                rec.record_frame(obs, torch.zeros(1, 14))
                error = r"observation.state.*episode 1 frame 0"
                reject = patch.object(rec.dataset, "add_frame")
                with reject as add, pytest.raises(ValueError, match=error):
                    rec.flush_replay_frames()
                add.assert_not_called()
                return
            rec.record_frame(obs, torch.zeros(1, 14))
            assert rec.save_streamed_replay_episode()
            rec.consolidate()
        table = import_module("pyarrow.parquet").read_table(root / "data")
        assert table["observation.state"].to_pylist()[-1] == expected
        mapping = json.loads((root / "meta/modality.json").read_text())
        metadata = json.loads((root / "meta/metadata.json").read_text())
        assert "rgb_encoding" not in metadata["processing"]
        for key in ("action", "state"):
            assert mapping[key]["left_arm"]["end"] == 6
            assert metadata["modalities"][key]["right_gripper"]["shape"] == [1]


@pytest.mark.parametrize("key", ["action", "observation.state"])
@pytest.mark.parametrize("matrix", [True, False])
def test_numeric_columns(tmp_path: Path, key: str, matrix: bool) -> None:
    root = tmp_path / "run"
    features = {key: {"dtype": "int64", "shape": (14,), "names": None}}
    with closing(Recorder("local/test", str(root), features=features)) as rec:
        rec.start_recording()
        row = torch.arange(14).reshape(1, 14)
        if matrix:
            row = row.unsqueeze(-1)
        joints = row.bfloat16() if key == "action" else row
        action = row + 1 if key == "action" else row.bfloat16()
        rec.record_frame({
            "left_arm_joint_pos": joints[:, :7],
            "right_arm_joint_pos": joints[:, 7:],
        }, action)
        if matrix:
            with pytest.raises(ValueError, match=key + r".*episode 0 frame 0"):
                rec.flush_replay_frames()
            assert not list(root.rglob("*.parquet"))
            return
        assert rec.save_streamed_replay_episode()
    table = import_module("pyarrow.parquet").read_table(root / "data")
    expected = range(1, 15) if key == "action" else range(14)
    assert table[key].to_pylist() == [list(expected)]


@pytest.mark.parametrize("name", ["front", "front.observation.images.rgb"])
def test_camera_metadata(tmp_path: Path, name: str) -> None:
    root = tmp_path / "run"
    key = f"observation.images.{name}"
    lookup = {"top": name, "side": "unused"}.__getitem__
    robot = Mock(camera_names=["top", "side"], camera_lerobot_key=lookup)
    schema = {key: {"dtype": "video", "shape": (12, 16, 3),
                    "video_info": {"labels": {2: "left", 10: "right"}}}}
    rec = Recorder("local/test", str(root), features=schema, robot_spec=robot)
    with closing(rec):
        rec.start_recording()
        image = torch.zeros(1, 12, 16, 3, dtype=torch.uint8)
        rec.record_frame({
            "top_camera_rgb": image,
            "side_camera_rgb": image.bfloat16(),
        }, torch.ones(1, 14))
        assert rec.save_streamed_replay_episode()
        rec.consolidate()
    meta = root / "meta"
    assert "names" not in schema[key]
    saved = json.loads((meta / "info.json").read_text())["features"][key]
    assert saved["names"] == ["height", "width", "channels"]
    assert saved["video_info"]["labels"] == {"2": "left", "10": "right"}
    mapping = json.loads((meta / "modality.json").read_text())["video"]
    details = json.loads((meta / "metadata.json").read_text())["modalities"]
    assert mapping == {name: {"original_key": key}}
    assert details["video"][name]["resolution"] == [12, 16]
    (path,) = root.rglob("*.mp4")
    assert path.parent.name == key
    with av.open(str(path)) as video:
        assert len(list(video.decode())) == 1
    rec = Recorder(
        "local/test", str(root), features={}, robot_spec=robot, resume=True
    )
    with closing(rec):
        rec.start_recording()
        rec.record_frame({"top_camera_rgb": 255 - image}, torch.ones(1, 14))
        assert rec.save_streamed_replay_episode()
        rec.consolidate()
    with av.open(str(path.with_name("episode_000001.mp4"))) as video:
        (frame,) = video.decode()
        assert frame.to_rgb().to_ndarray().mean() > 250
    info = json.loads((meta / "info.json").read_text())
    folder = str(root)
    for spec, shape in (({}, [34, 45, 3]), (schema, [12.0, 16, 3])):
        info["features"][key]["shape"] = shape
        (meta / "info.json").write_text(json.dumps(info))
        with pytest.raises(ValueError, match="front" if spec else "45x34"):
            Recorder("local/test", folder, features=spec, resume=True).close()


@pytest.mark.parametrize("dtype", ["image", "video"])
@pytest.mark.parametrize(
    "names", [None, [], {"height": 0, "width": 1, "channels": 2}]
)
def test_camera_policy(tmp_path: Path, dtype: str, names: object) -> None:
    camera = {"dtype": dtype, "shape": (12, 16, 3), "names": names}
    root = str(tmp_path / "run")
    tools = import_module("lerobot.common.datasets.utils")
    Recorder("local/test", root, features={REAR_KEY: camera}).close()
    info = json.loads((tmp_path / "run/meta/info.json").read_text())
    policy = tools.dataset_to_policy_features(info["features"])
    assert policy[REAR_KEY].shape == (3, 12, 16)
    assert camera["names"] == names


@pytest.mark.parametrize("mode", ["inline", "replay", "batch"])
@pytest.mark.parametrize("bad_fps", [False, True])
def test_failed_encoder(tmp_path: Path, mode: str, bad_fps: bool) -> None:
    root = tmp_path / "run"

    def fail(_src: Path, path: Path, *_a: object, **_kw: object) -> None:
        _write_media(path, 2, "fps" if bad_fps else "none")
        if not bad_fps:
            raise OSError("encoder failed")

    error = RuntimeError if bad_fps else OSError
    match = "episode-0.*60/1 fps, expected 30" if bad_fps else "encoder failed"
    encode = patch("simscale.utils.recorders.encode_video_frames", fail)
    rec = _recorder(root, resume=False)
    with encode, pytest.raises(error, match=match), closing(rec):
        _record_frames(rec)
        if mode == "replay":
            assert rec.save_streamed_replay_episode()
        else:
            assert rec.save_episode(encode_videos=mode == "inline")
            if mode == "batch":
                rec.consolidate()
    assert len(_png_contents(root)) == 4
    assert not (root / FRONT_VIDEO).exists()
    assert not list(root.rglob(".encoding-*"))
    note = next(root.rglob(".publishing-0")) / "note"
    note.touch()
    with closing(_recorder(root, resume=True)) as retry:
        with pytest.raises(ValueError, match="publication marker"):
            retry.consolidate()
        assert not (root / FRONT_VIDEO).exists()
        note.rename(tmp_path / "saved")
        retry.consolidate()
    _assert_camera_videos(root / FRONT_VIDEO, root / REAR_VIDEO)
    assert not list(root.rglob("*.png"))


@pytest.mark.parametrize("extra", ["duplicate", "unknown", "unused", "used"])
def test_declared_tasks(root: Path, extra: str) -> None:
    original = _png_contents(root)
    episodes = root / "meta/episodes.jsonl"
    row = json.loads(episodes.read_text())
    row["tasks"].append(row["tasks"][0] if extra == "duplicate" else "other")
    episodes.write_text(json.dumps(row) + "\n")
    if extra in ("unused", "used"):
        info = root / "meta/info.json"
        data = json.loads(info.read_text())
        info.write_text(json.dumps(data | {"total_tasks": 2}))
        with (root / "meta/tasks.jsonl").open("a") as stream:
            stream.write('{"task_index":1,"task":"other"}\n')
    if extra == "used":
        with _edit_episode_table(root) as columns:
            columns["task_index"][1] = 1
        with closing(_recorder(root, resume=True)) as rec:
            rec.consolidate()
        assert not list(root.rglob("*.png"))
    else:
        _assert_index_rejected(root, r"task.*episode 0.*meta/episodes[.]jsonl")
        assert _png_contents(root) == original


@pytest.mark.parametrize("video,fps,frames,dtype,tail,error", [
    (False, 1 / 2048.000244140625, 4, "float64", None,
     r"row 3: 2048[.]00048828125.*expected 2048[.]000244140625.*LeRobot"),
    (True, 30, 1, "int64", None, "timestamp"),
    (True, 3e-4, 3, "float", None, "timestamp"),
    (False, 1 / 49, 2, "uint64", [0, 49], None),
    (False, 2e-19, 3, "uint64", None, "10000000000000000000"),
    (False, 2e-19, 2, "uint64", [0, 5 * 10**18], None),
    (False, 2e-19, 2, "uint64", [0, 10**19], "10000000000000000000"),
    (True, 30, 1, "float64", [0.000099999999], "Video timestamp"),
    (True, 625, 40, "float32", [0.06085, 0.0625], "Video timestamp"),
    (False, 625, 40, "float32", [0.06085, 0.0625], None),
    (True, 30, 2, "float32", [-1e-6, 0.033432335], "timestamp spacing"),
    (True, 179, 2, "float32", [5.981276e-12, 0.005486592], None),
    (False, 1e-310, 1, "float32", [0.0], None),
    (False, 1e-16, 6, "int64", [4 * 10**16, 5 * 10**16], None),
    (False, 1.048576e-14, 96, "int64", [94 * 5**20, 95 * 5**20], None),
    (False, 1e-16, 2, "int64", [0, 10**16 + 1], "10000000000000001"),
])
def test_timestamp_limits(
    tmp_path: Path, video: bool, fps: float, frames: int, dtype: str,
    tail: list[float] | None, error: str | None,
) -> None:
    root = tmp_path / "run"
    features = import_module("lerobot.common.datasets.utils").DEFAULT_FEATURES

    def open_recorder(resume: bool) -> Recorder:
        if video:
            return _recorder(root, resume=resume, fps=fps)
        return Recorder("local/run", str(root), fps=fps, use_videos=False,
                        robot_spec=Mock(camera_names=[]), resume=resume)

    schema = patch.dict(features["timestamp"], dtype=dtype)
    with schema, closing(open_recorder(False)) as rec:
        _record_frames(rec, frames)
        if tail is None:
            with pytest.raises(ValueError, match=error):
                rec.save_streamed_replay_episode()
            assert not list(root.rglob("*.parquet"))
            return
        if dtype == "int64":
            rec.flush_replay_frames()
            step_s = round(1 / fps)
            buffer = vars(rec.dataset)["episode_buffer"]
            buffer["timestamp"] = [i * step_s for i in range(frames)]
            assert rec.save_streamed_replay_episode()
        else:
            assert rec.save_episode()
    with _edit_episode_table(root) as columns:
        columns["timestamp"][-2:] = tail
    if error:
        images = _png_contents(root) if video else {}
        with pytest.raises(ValueError, match=error) as caught:
            open_recorder(True).close()
        assert str(root / FIRST_TABLE) in str(caught.value)
        if video:
            assert len(images) == frames * 2 and _png_contents(root) == images
    else:
        with closing(open_recorder(True)) as rec:
            rec.consolidate()
        assert not list(root.rglob("*.png"))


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
    FIRST_TABLE, FRONT_VIDEO, "meta/info.json", "meta/episodes.jsonl", "meta",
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


def _clean_recording(root: Path) -> None:
    with closing(_recorder(root, resume=True)) as recorder:
        recorder.encode_replay_episode_and_cleanup(0)
    assert not list(root.rglob("*.png"))
    assert len(list(root.rglob("*.mp4"))) == 2


def test_replay_accepts_integral_float_fps(root: Path) -> None:
    info_path = root / "meta/info.json"
    info = dict(json.loads(info_path.read_text()), fps=30.0)
    info_path.write_text(json.dumps(info))
    for video in (root / FRONT_VIDEO, root / REAR_VIDEO):
        _write_media(video, 2)
    _clean_recording(root)


def _save_during_sync(root: Path) -> None:
    next_table, sync = root / NEXT_TABLE, os.fsync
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
    waiting, lock, rmdir = Event(), Lock(), Path.rmdir
    with closing(_recorder(root, resume=True)) as recorder:
        publish = Mock(wraps=recorder.dataset.save_episode)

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
    real_open = os.open

    def swap(path: str, flags: int, mode: int) -> int:
        os.mkfifo(path)
        return real_open(path, flags, mode)

    with patch("os.open", swap), pytest.raises(OSError) as error:
        _replay_manifest(root / "meta/replay_sources.jsonl", 1, [0])
    assert error.value.errno == errno.ENXIO


def _video_fifo_during_sync(root: Path) -> None:
    with _preserve_pngs(root) as recorder:
        front, real_fsync = root / FRONT_VIDEO, os.fsync
        for video in (front, root / REAR_VIDEO):
            _write_media(video, 2)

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


@pytest.mark.parametrize("fn,limit_s", [
    (_clean_recording, 30), (_manifest_fifo_at_open, 30),
    (_save_during_sync, 45), (_save_during_cleanup, 45),
    (_video_fifo_during_sync, 30),
])
def test_cleanup(root: Path, fn: Callable[[Path], None], limit_s: int) -> None:
    root = Path(os.path.relpath(root)) if fn is _clean_recording else root
    process = get_context("spawn").Process(target=fn, args=(root,))
    process.start()
    process.join(limit_s)
    if process.is_alive():
        process.kill()
        process.join()
        pytest.fail(f"Blocked in {fn.__name__}")
    assert process.exitcode == 0


@pytest.mark.parametrize("relative", ["meta/info.json", NEXT_TABLE])
def test_changed_episode(root: Path, relative: str) -> None:
    with _preserve_pngs(root) as recorder:
        path = root / relative
        if relative == NEXT_TABLE:
            data, msg = (root / FIRST_TABLE).read_bytes(), re.escape(str(path))
        else:
            info = dict(json.loads(path.read_text()), total_episodes=2)
            data, msg = json.dumps(info).encode(), r"info.json|episodes.jsonl"
        path.write_bytes(data)
        with pytest.raises(ValueError, match=msg):
            recorder.encode_replay_episode_and_cleanup(0)
    assert path.read_bytes() == data


@pytest.mark.parametrize("directory", [False, True])
def test_rescan_needs_other_table(tmp_path: Path, directory: bool) -> None:
    root = _saved_root(tmp_path, 2)
    with _preserve_pngs(root, 2) as recorder:
        other = root / NEXT_TABLE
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


def _replay_manifest(
    path: Path, count: int, ids: list[int], save: Mock | None = None
) -> int:
    env, source = Mock(num_envs=2, device="cpu"), Mock()
    env.observation_manager.compute.return_value = {"policy": {}}
    recorder = env.lerobot_recorder
    recorder._discard_first_n_frames, recorder._discard_last_n_frames = 1, 0
    episode = source.load_episode.return_value
    episode.data = {"actions": torch.zeros(3, 14)}
    episode.get_action.return_value = episode.data["actions"][0]
    episode.get_initial_state.return_value = {}
    episode.get_state.return_value = {}
    recorder.episode_count = count

    def advance(_limit: int, **_options: int) -> None:
        recorder.episode_count += 1

    recorder.save_streamed_replay_episode = save or advance
    return replay_state_batches(env, Mock(), source, DEMOS, ids, [], Mock(),
                                manifest_path=path)


def _validate_saved_replay(root: Path, count: int = 1, start: int = 0) -> None:
    src, actions = Mock(), torch.tensor([[0.0], [10.0], [20.0]]).expand(3, 14)
    src.load_episode.return_value.data = {"actions": actions}
    ids = list(range(start, start + count))
    validate_replay_prefix(root, src, DEMOS, ids, count, 1, 0)


@pytest.mark.parametrize("link", [os.symlink, os.link])
@pytest.mark.parametrize("operation", ["repair", "create", "resume", "append"])
def test_manifest_preserves_linked_video(
    root: Path, link: Callable[[Path, Path], None], operation: str
) -> None:
    _clean_recording(root)
    front, manifest = root / FRONT_VIDEO, root / "meta/replay_sources.jsonl"
    original = front.read_bytes()
    if operation == "repair":
        link(front, root / "meta/replay_sources.jsonl.tmp")
        _validate_saved_replay(root, start=1)
        expected = dict(SECOND_ROW, episode_index=0, recovered_after_save=True)
        assert json.loads(manifest.read_text()) == expected
    else:
        link(front, manifest)
        with pytest.raises(ValueError, match="private regular file"):
            _validate_saved_replay(root)
        ids = [0] if operation == "append" else []
        with pytest.raises(ValueError, match="private regular file"):
            _replay_manifest(manifest, int(operation != "create"), ids)
    assert front.read_bytes() == original


@pytest.mark.parametrize("count", [0, 1])
def test_manifest_linked_at_open(tmp_path: Path, count: int) -> None:
    manifest, backup = tmp_path / "replay_sources.jsonl", tmp_path / "backup"
    manifest.write_bytes(b"keep")
    real_open = os.open

    def link_at_open(path: str, flags: int, mode: int) -> int:
        backup.hardlink_to(path)
        return real_open(path, flags, mode)

    error = pytest.raises(ValueError, match="private regular file")
    with patch("os.open", link_at_open), error:
        _replay_manifest(manifest, count, [0])
    assert backup.read_bytes() == manifest.read_bytes() == b"keep"


@pytest.mark.parametrize("data,detail", [
    (b"", "prefix has 0 rows, expected 1 or 2"),
    (LINE_1 + LINE_2 + b"\n{}", "prefix has 3 rows, expected 1 or 2"),
    *((LINE_1 + bad, "invalid JSON") for bad in [b"{", b"\xff", b"[" * 10000]),
    (LINE_1 + b"null", "episode_index"), (LINE_1 + b"{}", "episode_index"),
    (LINE_1 + b'{"source_episode_id":99,' + LINE_2[1:], "source_episode_id"),
    *((LINE_1 + json.dumps({**SECOND_ROW, k: v}).encode(), k) for k, v in [
        ("episode_index", True), ("source_episode_id", 0), ("env_id", -1),
        ("rendered_frames", 2), ("retained_frames", 1),
        ("recovered_after_save", "false"), ("source_episode_name", "demo_0"),
    ]),
    (LINE_1 + b'{"env_id":NaN,' + LINE_2[1:], "NaN"),
])
def test_invalid_manifest(tmp_path: Path, data: bytes, detail: str) -> None:
    path = _saved_root(tmp_path, 2) / "meta/replay_sources.jsonl"
    path.write_bytes(data)
    loc = ": " if detail.startswith("prefix") else ":2.*"
    with pytest.raises(ValueError, match=re.escape(str(path)) + loc + detail):
        _validate_saved_replay(path.parents[1], 2)


@pytest.mark.parametrize("failure", [
    "read", "fstat", "getxattr", "fchown", "fchmod", "mode",
    "file", "replace", "dir", "clash",
])
def test_retry_manifest_repair(root: Path, failure: str) -> None:
    manifest = root / "meta/replay_sources.jsonl"
    row, complete = MANIFEST_ROW.encode(), (MANIFEST_ROW + "\n").encode()
    manifest.write_bytes(row)
    manifest.chmod(0o640)
    stale = root / "meta/.replay_sources.jsonl.x.tmp"
    stale.write_bytes(b"keep")
    sync = os.fsync
    name = manifest if failure == "getxattr" else None
    fault_error = OSError(errno.EIO, "interrupted", name)

    def interrupt(fd: int) -> None:
        directory = _descriptor_matches(fd, manifest.parent)
        if failure == ("dir" if directory else "file"):
            raise fault_error
        sync(fd)

    error, message, code = OSError, "interrupted", errno.EIO
    if failure == "clash":
        mock = patch("simscale.utils.replay.uuid4", return_value=Mock(hex="x"))
        error, message, code = FileExistsError, "replay_sources", errno.EEXIST
    elif failure == "read":
        source = Mock(read=Mock(side_effect=fault_error))
        mock = patch("simscale.utils.recorders._open_regular_file",
                     return_value=nullcontext(source))
    elif failure == "mode":
        def wrong_mode(fd: int, _: int) -> None:
            os.chmod(fd, 0o600)
        mock = patch("os.fchmod", wrong_mode)
        error, message, code = PermissionError, "Cannot preserve", errno.EPERM
    elif failure in {"dir", "file"}:
        mock = patch("os.fsync", interrupt)
    else:
        mock = patch(f"os.{failure}", side_effect=fault_error)
    with mock, pytest.raises(error, match=message) as err:
        _validate_saved_replay(root)
    assert err.value.errno == code
    target = Path(err.value.filename)
    if failure not in {"mode", "dir", "getxattr", "read", "fstat"}:
        assert target.parent == manifest.parent
        assert target.match(".replay_sources.jsonl.*.tmp")
    else:
        assert target == (manifest.parent if failure == "dir" else manifest)
    assert manifest.read_bytes() == (complete if failure == "dir" else row)
    assert manifest.stat().st_mode & 0o777 == 0o640
    assert list(stale.parent.glob(".replay_sources.jsonl.*.tmp")) == [stale]
    _validate_saved_replay(root)
    assert manifest.read_bytes() == complete
    assert manifest.stat().st_mode & 0o777 == 0o640
    assert stale.read_bytes() == b"keep"


@pytest.mark.parametrize("kind", ["access", "default", "unsupported"])
def test_manifest_acl(root: Path, kind: str) -> None:
    path = root / "meta/replay_sources.jsonl"
    path.write_text(MANIFEST_ROW)
    if kind == "unsupported":
        with patch("os.getxattr", side_effect=OSError(errno.ENOTSUP, "ACL")):
            _validate_saved_replay(root)
        assert path.read_text() == MANIFEST_ROW + "\n"
        return
    inherit, access = kind == "default", "system.posix_acl_access"
    key = f"system.posix_acl_{kind}"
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
    saved = os.getxattr(path, access) if access in os.listxattr(path) else None
    assert saved == (None if inherit else acl)


def test_manifest_rejects_linked_parent(tmp_path: Path) -> None:
    path = tmp_path / "linked/replay_sources.jsonl"
    path.parent.symlink_to(tmp_path)
    with pytest.raises(ValueError, match=re.escape(str(path.parent)) + "$"):
        _replay_manifest(path, 0, [])
    assert not path.exists()


@pytest.mark.parametrize("state", ["complete", "empty", "no_newline", "short"])
@pytest.mark.parametrize("mode", [0o400, 0o600, 0o660])
def test_resume_manifest(tmp_path: Path, state: str, mode: int) -> None:
    count = 2 if state == "short" else 1
    root = _saved_root(tmp_path, count)
    manifest = root / "meta/replay_sources.jsonl"
    row = "" if state == "empty" else MANIFEST_ROW
    manifest.write_text(row + "\n" if state in {"complete", "short"} else row)
    if groups := set(os.getgroups()) - {manifest.stat().st_gid}:
        os.chown(manifest, -1, min(groups))
    manifest.chmod(mode)
    before = manifest.stat()
    _validate_saved_replay(root, count)
    deny = Mock(side_effect=PermissionError)
    with patch("os.open", deny), patch.object(Path, "open", deny):
        assert _replay_manifest(manifest, count, []) == 0
    after = manifest.stat()
    assert state != "complete" or os.path.samestat(before, after)
    assert (after.st_uid, after.st_gid) == (before.st_uid, before.st_gid)
    assert after.st_mode == before.st_mode
    assert manifest.read_bytes().endswith(b"\n")
    rows = [json.loads(line) for line in manifest.read_text().splitlines()]
    assert [r["episode_index"] for r in rows] == list(range(count))
    assert [r["source_episode_id"] for r in rows] == list(range(count))
    assert [r["source_episode_name"] for r in rows] == DEMOS[:count]


def test_invalid_manifest_trim(root: Path) -> None:
    source, actions = Mock(), torch.tensor([[10.0], [20.0], [30.0]])
    source.load_episode.return_value.data = {"actions": actions.expand(3, 14)}
    with pytest.raises(ValueError, match=r"episode 0.*demo_1.*trim"):
        validate_replay_prefix(root, source, DEMOS, [1], 1, 0, 2, max_steps=1)
    assert not (root / "meta/replay_sources.jsonl").exists()


def test_short_manifest_write(tmp_path: Path) -> None:
    root = _saved_root(tmp_path, 2)
    path, write = root / "meta/replay_sources.jsonl", os.write
    path.write_bytes(LINE_1)

    def partial(fd: int, data: bytes) -> int:
        return write(fd, data[:8])

    with patch("os.write", partial), pytest.raises(OSError) as err:
        _replay_manifest(path, 1, [1])
    assert Path(err.value.filename) == path
    assert path.read_bytes() == LINE_1
    _validate_saved_replay(root, 2)
    expected = dict(SECOND_ROW, recovered_after_save=True)
    assert json.loads(path.read_text().splitlines()[1]) == expected


@pytest.mark.parametrize("step", [
    "create", "resume", "append", "file", "dir", "close_file", "close_dir",
])
def test_manifest_sync_failure(root: Path, step: str) -> None:
    path = root / "meta/replay_sources.jsonl"
    initial = int(step not in {"create", "close_file"})
    complete = step in {"file", "dir", "close_dir"}
    if initial:
        path.write_text(MANIFEST_ROW + "\n")
        path.chmod(0o400 if complete else 0o600)
    target = path.parent if step.endswith("dir") else path
    count = 2 if step == "append" else 1
    save, sync = Mock(), os.fsync
    close = step.startswith("close")

    def fail(fd: int) -> None:
        hit = (_descriptor_matches(fd, target)
               and len(path.read_bytes().splitlines()) == count)
        if hit and not close:
            raise OSError(errno.EIO, "sync")
        sync(fd)
        if hit:
            os.close(fd)

    with patch("os.fsync", fail), pytest.raises(OSError) as err:
        if complete:
            _validate_saved_replay(root)
        else:
            ids = [1] if step == "close_file" else [1, 0]
            _replay_manifest(path, initial, ids, save)
    assert err.value.errno == (errno.EBADF if close else errno.EIO)
    assert Path(err.value.filename) == target
    assert save.call_count == count - initial
    rows = map(json.loads, path.read_bytes().splitlines())
    expected = [0, 1] if initial else [1]
    assert [r["source_episode_id"] for r in rows] == expected[:count]


def test_replay_writes_then_appends_manifest(tmp_path: Path) -> None:
    manifest = tmp_path / "replay_sources.jsonl"
    manifest.write_text("stale\n")
    assert _replay_manifest(manifest, 0, [1, 0]) == 2
    assert _replay_manifest(manifest, 2, [1]) == 1
    assert list(map(json.loads, manifest.read_bytes().splitlines())) == [
        dict(SECOND_ROW, episode_index=0, env_id=0),
        dict(json.loads(MANIFEST_ROW), episode_index=1, env_id=1),
        dict(SECOND_ROW, episode_index=2, env_id=0),
    ]


@pytest.mark.parametrize("damage", ["null", "truncated", "size", "matching"])
def test_invalid_embedded_image_preserves_pending_frames(
    tmp_path: Path, damage: str,
) -> None:
    root = tmp_path / "recording"
    with closing(_image_recorder(root, mixed=False)) as rec:
        for _ in range(2):
            _record_frames(rec)
            assert rec.save_episode()
        rec.wait_for_pending_saves()
        if damage != "matching":
            rec.encode_replay_episode_and_cleanup(0)
        path = root / FIRST_TABLE
        parquet = import_module("pyarrow.parquet")
        table = parquet.read_table(path)
        rows = table[REAR_KEY].to_pylist()
        if damage == "null":
            rows[1]["bytes"] = None
        elif damage == "size":
            replacement = tmp_path / "wrong.png"
            _write_media(replacement, 1, "size")
            rows[1]["bytes"] = replacement.read_bytes()
        else:
            rows[1]["bytes"] = rows[1]["bytes"][:-4]
            if damage == "matching":
                (root / REAR_FRAME).write_bytes(rows[1]["bytes"])
        values = import_module("pyarrow").array(rows, table[REAR_KEY].type)
        column = table.column_names.index(REAR_KEY)
        parquet.write_table(table.set_column(column, REAR_KEY, values), path)
        original = _png_contents(root)
        with pytest.raises(ValueError, match=r"rgb2.*frame_000001"):
            rec.consolidate()
    assert _png_contents(root) == original


def test_replay_rejects_single_link_alias(tmp_path: Path) -> None:
    root = _saved_root(tmp_path, 2)
    original = _png_contents(root)
    with closing(_recorder(root, resume=True)) as rec:
        other = root / rec.dataset.meta.get_video_file_path(1, REAR_KEY)
        front = (root / FRONT_VIDEO).with_name(other.name)
        _write_media(front, 2)
        _write_media(other, 2)
        lstat = Path.lstat

        def alias(path: Path) -> os.stat_result:
            return lstat(front if path == other else path)

        with (
            patch.object(Path, "lstat", alias),
            pytest.raises(ValueError, match="shares a file"),
        ):
            rec.encode_replay_episode_and_cleanup(0)
    assert _png_contents(root) == original


@pytest.mark.parametrize("resume", [False, True])
@pytest.mark.parametrize("replay", [False, True])
def test_missing_unencoded_source_folder(
    tmp_path: Path, resume: bool, replay: bool,
) -> None:
    root = _saved_root(tmp_path) if resume else tmp_path / "recording"
    with closing(_recorder(root, resume=resume)) as rec:
        if not resume:
            _record_frames(rec)
            assert rec.save_episode()
            rec.wait_for_pending_saves()
        (root / REAR_IMAGES).rename(tmp_path / "original")
        before = _png_contents(root)
        with pytest.raises(OSError, match=r"rgb2.*frame_000000.png, PNGs 0/2"):
            if replay:
                rec.encode_replay_episode_and_cleanup(0)
            else:
                rec.consolidate()
        assert _png_contents(root) == before
        assert not list(root.rglob("*.mp4"))


@pytest.mark.parametrize("kind", ["directory", "fifo", "alias", "table"])
def test_replay_rechecks_other_video(tmp_path: Path, kind: str) -> None:
    root = _saved_root(tmp_path, 2)
    original = _png_contents(root)
    with closing(_recorder(root, resume=True)) as rec:
        other = root / rec.dataset.meta.get_video_file_path(1, REAR_KEY)
        other.parent.mkdir(parents=True, exist_ok=True)
        if kind == "directory":
            other.mkdir()
        elif kind == "fifo":
            os.mkfifo(other)
        elif kind == "table":
            other.hardlink_to(root / NEXT_TABLE)
        else:
            front = (root / FRONT_VIDEO).with_name(other.name)
            _write_media(front, 2)
            other.hardlink_to(front)
        with pytest.raises(ValueError, match=re.escape(other.name)):
            rec.encode_replay_episode_and_cleanup(0)
    assert _png_contents(root) == original


def test_replay_rechecks_redirected_root(tmp_path: Path) -> None:
    root = _saved_root(tmp_path, 2)
    link = tmp_path / "current"
    link.symlink_to(root, target_is_directory=True)
    other = copytree(root, tmp_path / "other")
    before = _png_contents(root)
    table = (other / NEXT_TABLE).rename(tmp_path / "backup")
    original = _png_contents(other)
    with closing(_recorder(link, resume=True)) as rec:
        link.unlink()
        link.symlink_to(other, target_is_directory=True)
        with pytest.raises(ValueError, match=r"episode_000001\.parquet"):
            rec.encode_replay_episode_and_cleanup(0)
        assert _png_contents(other) == original
        table.rename(other / NEXT_TABLE)
        rec.encode_replay_episode_and_cleanup(0)
    assert _png_contents(other) == {
        p: data for p, data in original.items()
        if p.parent.name == "episode_000001"
    }
    assert _png_contents(root) == before


@pytest.mark.parametrize("missing", [False, True])
def test_replay_rechecks_other_table(tmp_path: Path, missing: bool) -> None:
    root = _saved_root(tmp_path, 2)
    original = _png_contents(root)
    other = root / NEXT_TABLE
    with closing(_recorder(root, resume=True)) as rec:
        if missing:
            other.unlink()
        else:
            other.rename(tmp_path / "original")
            other.mkdir()
        with pytest.raises(ValueError, match=re.escape(other.name)):
            rec.encode_replay_episode_and_cleanup(0)
    assert _png_contents(root) == original


@pytest.mark.parametrize("value", ["1e309", "-1e309", "1e40", "NaN"])
def test_reject_nonfinite_saved_stats(root: Path, value: str) -> None:
    original = _png_contents(root)
    stats = root / "meta/stats.json"
    stats.write_text(ACTION_STATS.replace("1.0", value, 1))
    with (
        closing(_recorder(root, resume=True)) as rec,
        pytest.raises(ValueError, match=r"stats\.json.*finite mean"),
    ):
        rec.encode_replay_episode_and_cleanup(0)
    assert _png_contents(root) == original


def test_replay_preserves_source_read_error(root: Path) -> None:
    original = _png_contents(root)
    path = root / REAR_FRAME
    fault = PermissionError(errno.EACCES, "denied", str(path))
    real_open = os.open

    def deny(name: str, flags: int, mode: int = 0o777) -> int:
        if Path(name) == path:
            raise fault
        return real_open(name, flags, mode)

    with (
        closing(_recorder(root, resume=True)) as rec,
        patch("os.open", deny),
        pytest.raises(PermissionError) as error,
    ):
        rec.encode_replay_episode_and_cleanup(0)
    assert error.value is fault
    assert _png_contents(root) == original


@pytest.mark.parametrize("damage", [
    "missing", "corrupt", "metadata", "fifo", "directory",
])
def test_replay_after_cleanup(root: Path, damage: str) -> None:
    with closing(_recorder(root, resume=True)) as rec:
        rec.encode_replay_episode_and_cleanup(0)
        assert not list(root.rglob("*.png"))
        path = root / REAR_VIDEO
        error: type[Exception] = ValueError
        if damage == "missing":
            path.unlink()
        elif damage == "corrupt":
            path.write_bytes(b"corrupt")
            error = RuntimeError
        elif damage == "metadata":
            path = root / "meta/info.json"
            path.write_text("{}")
        else:
            path.unlink()
            if damage == "fifo":
                os.mkfifo(path)
            else:
                path.mkdir()
        with pytest.raises(error, match=re.escape(str(path))):
            rec.encode_replay_episode_and_cleanup(0)


@pytest.mark.parametrize("replay", [True, False])
def test_cleanup_rejects_shared_tables(tmp_path: Path, replay: bool) -> None:
    root = _saved_root(tmp_path, 2)
    with _preserve_pngs(root, 2) as rec:
        other = root / NEXT_TABLE
        other.unlink()
        other.hardlink_to(root / FIRST_TABLE)
        with pytest.raises(ValueError, match="shares a file"):
            if replay:
                rec.encode_replay_episode_and_cleanup(0)
            else:
                rec.consolidate()


def test_replay_checks_video_after_media_scan(tmp_path: Path) -> None:
    root = _saved_root(tmp_path, 2)
    with _preserve_pngs(root, 2) as rec:
        front = root / FRONT_VIDEO
        other = root / NEXT_TABLE
        lstat = Path.lstat

        def corrupt(path: Path) -> os.stat_result:
            if path == other and front.exists():
                front.write_bytes(b"corrupt")
            return lstat(path)

        with (
            patch.object(Path, "lstat", corrupt),
            pytest.raises(ValueError, match="changed after validation"),
        ):
            rec.encode_replay_episode_and_cleanup(0)


def test_retry_without_frames_leaves_notes_alone(root: Path) -> None:
    with closing(_recorder(root, resume=True)) as rec:
        folder = root / REAR_IMAGES
        note = folder / "notes.txt"
        note.write_text("keep")
        rec.encode_replay_episode_and_cleanup(0)
        unlink = Path.unlink

        def check(path: Path, missing_ok: bool = False) -> None:
            assert path.parent != folder
            unlink(path, missing_ok=missing_ok)

        with patch.object(Path, "unlink", check):
            rec.encode_replay_episode_and_cleanup(0)
        assert note.read_text() == "keep"


@contextmanager
def _unchanged_file_state(target: Path) -> Generator[None]:
    saved = target.stat()
    stat = Path.stat
    fstat = os.fstat

    def unchanged(
        path: Path, *, follow_symlinks: bool = True,
    ) -> os.stat_result:
        if path == target:
            return saved
        return stat(path, follow_symlinks=follow_symlinks)

    def same_fd(fd: int) -> os.stat_result:
        actual = fstat(fd)
        return saved if os.path.samestat(actual, saved) else actual

    with patch.object(Path, "stat", unchanged), patch("os.fstat", same_fd):
        yield


def test_retry_detects_same_size_corruption(root: Path) -> None:
    with closing(_recorder(root, resume=True)) as rec:
        rec.encode_replay_episode_and_cleanup(0)
        video = root / FRONT_VIDEO
        with _unchanged_file_state(video):
            video.write_bytes(bytes(video.stat().st_size))
            for _ in range(2):
                with pytest.raises(RuntimeError, match=re.escape(str(video))):
                    rec.encode_replay_episode_and_cleanup(0)


def test_replay_rechecks_earlier_embedded_images(tmp_path: Path) -> None:
    root = tmp_path / "recording"
    with closing(_image_recorder(root, mixed=False)) as rec:
        for _ in range(2):
            _record_frames(rec)
            assert rec.save_episode()
        rec.wait_for_pending_saves()
        path = root / FIRST_TABLE
        parquet = import_module("pyarrow.parquet")
        table = parquet.read_table(path)
        image = table[REAR_KEY][1].as_py()["bytes"]
        parquet.write_table(table, path, compression="none")
        rec.encode_replay_episode_and_cleanup(0)
        rec.encode_replay_episode_and_cleanup(1)
        data = path.read_bytes()
        assert image in data
        with _unchanged_file_state(path):
            path.write_bytes(data.replace(image, bytes(len(image))))
            with pytest.raises(ValueError, match="Invalid PNG header"):
                rec.encode_replay_episode_and_cleanup(0)


@pytest.mark.parametrize("reopen", [True, False])
def test_earlier_replay_reports_missing_video(
    tmp_path: Path, reopen: bool,
) -> None:
    root = _saved_root(tmp_path, 2)
    with ExitStack() as stack:
        rec = stack.enter_context(closing(_recorder(root, resume=True)))
        rec.encode_replay_episode_and_cleanup(0)
        if reopen:
            stack.close()
            rec = stack.enter_context(closing(_recorder(root, resume=True)))
        rec.encode_replay_episode_and_cleanup(1)
        video = root / FRONT_VIDEO
        video.unlink()
        with pytest.raises(ValueError, match=re.escape(str(video))):
            rec.encode_replay_episode_and_cleanup(0)


@pytest.mark.parametrize("append", [False, True])
def test_replay_reads_only_new_episode_records(
    tmp_path: Path, append: bool,
) -> None:
    root = _saved_root(tmp_path, 1 if append else 3)
    with (
        closing(_recorder(root, resume=True)) as rec,
        patch("simscale.utils.recorders.json", wraps=json) as reader,
    ):
        for index in range(3):
            if append and index:
                _record_frames(rec)
                assert rec.save_episode()
                rec.wait_for_pending_saves()
            rec.encode_replay_episode_and_cleanup(index)
        assert not list(root.rglob("*.png"))
    parsed: list[int] = []
    for call in reader.loads.call_args_list:
        row = json.loads(*call.args, **call.kwargs)
        if "episode_index" in row:
            parsed.append(row["episode_index"])
    assert parsed == [0, 1, 2]


@pytest.mark.parametrize(
    "damage", ["rewrite", "truncate", "append", "partial"],
)
def test_replay_rejects_changed_episode_history(
    tmp_path: Path, damage: str,
) -> None:
    root = _saved_root(tmp_path, 2)
    path = root / "meta/episodes.jsonl"
    with closing(_recorder(root, resume=True)) as rec:
        rec.encode_replay_episode_and_cleanup(0)
        original = _png_contents(root)
        history = path.read_bytes()
        first, second = history.splitlines(keepends=True)
        changed = {
            "rewrite": second + first,
            "truncate": first,
            "append": history + second,
            "partial": history + b"{",
        }
        error = r"episodes\.jsonl"
        if damage == "partial":
            error += " at record 3"
        with _unchanged_file_state(path):
            path.write_bytes(changed[damage])
            with pytest.raises(ValueError, match=error):
                rec.encode_replay_episode_and_cleanup(1)
        assert _png_contents(root) == original
        path.write_bytes(history)
        rec.encode_replay_episode_and_cleanup(1)
    assert not list(root.rglob("*.png"))


def test_replay_accepts_reformatted_episode_history(tmp_path: Path) -> None:
    root = _saved_root(tmp_path, 2)
    path = root / "meta/episodes.jsonl"
    with closing(_recorder(root, resume=True)) as rec:
        rec.encode_replay_episode_and_cleanup(0)
        path.write_bytes(b" " + path.read_bytes())
        rec.encode_replay_episode_and_cleanup(1)
    assert not list(root.rglob("*.png"))


def test_replay_appends_to_history_without_final_newline(
    tmp_path: Path,
) -> None:
    root = _saved_root(tmp_path)
    path = root / "meta/episodes.jsonl"
    path.write_bytes(path.read_bytes().rstrip(b"\n"))
    with closing(_recorder(root, resume=True)) as rec:
        rec.encode_replay_episode_and_cleanup(0)
        _record_frames(rec, 3)
        assert rec.save_episode()
        rec.wait_for_pending_saves()
        history = path.read_bytes()
        original = _png_contents(root)
        for separator in (b"", b"X", b"\n\n"):
            path.write_bytes(history.replace(b"\n", separator, 1))
            with pytest.raises(ValueError, match=r"episodes\.jsonl"):
                rec.encode_replay_episode_and_cleanup(1)
            assert _png_contents(root) == original
        path.write_bytes(history)
        rec.encode_replay_episode_and_cleanup(1)
        rec.consolidate()
    assert not list(root.rglob("*.png"))
    rows = path.read_bytes().splitlines()
    assert [json.loads(row)["length"] for row in rows] == [2, 3]


@pytest.mark.parametrize("damage", ["cleaned", "partial", "corrupt"])
def test_pending_video_sources(tmp_path: Path, damage: str) -> None:
    root = _saved_root(tmp_path, 2)
    with closing(_recorder(root, resume=True)) as rec:
        if damage == "cleaned":
            rec.encode_replay_episode_and_cleanup(0)
            (root / FRONT_VIDEO).unlink()
        elif damage == "partial":
            (root / REAR_FRAME).unlink()
        else:
            (root / REAR_FRAME).write_bytes(b"invalid")
        original = _png_contents(root)
        with pytest.raises(ValueError, match="episode_000000"):
            rec.encode_replay_episode_and_cleanup(1)
        assert _png_contents(root) == original


@pytest.mark.parametrize("target", [NEXT_TABLE, "data", "."])
@pytest.mark.parametrize("close", [False, True])
def test_failed_table_flush(root: Path, target: str, close: bool) -> None:
    history = root / "meta/episodes.jsonl"
    original = history.read_bytes()
    sync = os.fsync

    def reject_table(fd: int) -> None:
        sync(fd)
        if _descriptor_matches(fd, root / target):
            if not close:
                raise OSError(errno.EIO, "table flush failed")
            os.close(fd)

    with closing(_recorder(root, resume=True)) as rec:
        _record_frames(rec)
        with patch("os.fsync", reject_table):
            assert rec.save_episode()
            with pytest.raises(OSError, match=re.escape(str(root / target))):
                rec.wait_for_pending_saves()
        assert history.read_bytes() == original
        assert rec.dataset.meta.total_episodes == 1
        with pytest.raises(ValueError, match="pending-table-flush"):
            rec.encode_replay_episode_and_cleanup(0)
    with pytest.raises(ValueError, match="interrupted flush"):
        _recorder(root, resume=True).close()
    assert len(_png_contents(root)) == 8


def test_replay_flushes_each_video_once(root: Path) -> None:
    sync = os.fsync
    mp4s: list[Path] = []

    def track(fd: int) -> None:
        sync(fd)
        if (path := Path(f"/proc/self/fd/{fd}").readlink()).suffix == ".mp4":
            mp4s.append(path)

    link = root.parent / "link"
    link.symlink_to(root / "meta", target_is_directory=True)
    with closing(_recorder(link / "..", resume=True)) as rec:
        rec.enable_disk_buffering()
        assert len(list(root.parent.glob("lerobot_frames_*"))) == 1
        with patch("os.fsync", track):
            rec.encode_replay_episode_and_cleanup(0)
        assert sorted(mp4s) == sorted([root / FRONT_VIDEO, root / REAR_VIDEO])
        assert not list(root.rglob(".encoding-*"))
        rec.consolidate()
    assert not list(root.rglob(".video-info-*"))


@pytest.mark.parametrize("failure", ["edit", "swap", "flush", "mode", "close"])
def test_info_replacement_failure(root: Path, failure: str) -> None:
    info = root / "meta/info.json"
    info.chmod(0o2640)
    assert info.stat().st_mode & 0o7777 == 0o2640
    before = info.read_bytes()
    sync, chmod = os.fsync, os.fchmod
    failed: list[str] = []

    def interrupt(fd: int) -> None:
        sync(fd)
        path = Path(f"/proc/self/fd/{fd}").readlink()
        if path.name == "info.json" and path != info:
            if failure in ("edit", "swap"):
                info.rename(root / "original.json")
                info.write_bytes(b"{}" if failure == "edit" else before)
            else:
                failed.append(str(path))
                if failure == "flush":
                    raise OSError(errno.EIO, "Input/output error")
                os.close(fd)

    def drop_group_id(fd: int, mode: int) -> None:
        chmod(fd, mode & ~0o2000)

    fault = (patch("os.fchmod", drop_group_id) if failure == "mode"
             else patch("os.fsync", interrupt))
    error = ValueError if failure in ("edit", "swap") else OSError
    failure_check = pytest.raises(error, match=r"info\.json")
    with _preserve_pngs(root) as rec, fault, failure_check as caught:
        rec.consolidate()
    assert info.read_bytes() == (b"{}" if failure == "edit" else before)
    assert failure != "mode" or info.stat().st_mode & 0o7777 == 0o2640
    if failure in ("flush", "close"):
        assert isinstance(caught.value, OSError)
        assert failed == [caught.value.filename]
        assert (root / "meta/.pending-flush").exists()
        with pytest.raises(ValueError, match="interrupted flush"):
            _recorder(root, resume=True).close()


@pytest.mark.parametrize("unsupported", [False, True])
@pytest.mark.parametrize("mode", [0o600, 0o640, 0o2640])
def test_retry_info_mode(root: Path, mode: int, unsupported: bool) -> None:
    info = root / "meta/info.json"
    info.chmod(mode)
    replace = os.replace
    original = _png_contents(root)

    def interrupt(source: Path, target: Path) -> None:
        replace(source, target)
        if target == info:
            raise KeyboardInterrupt

    acl = patch("os.getxattr", side_effect=OSError(errno.ENOTSUP, "ACL"))
    recorder = closing(_recorder(root, resume=True))
    with recorder as rec, acl if unsupported else nullcontext():
        with patch("os.replace", interrupt), pytest.raises(KeyboardInterrupt):
            rec.consolidate()
        assert _png_contents(root) == original
        assert info.stat().st_mode & 0o7777 == mode
        rec.consolidate()
    assert info.stat().st_mode & 0o7777 == mode
    assert not list(root.rglob("*.png"))


@pytest.mark.parametrize("replay", [True, False])
@pytest.mark.parametrize("key,stats", [
    *[(f"action.*{missing}", BASE_STATS | {"action": {
        k: v for k, v in BASE_STATS["action"].items() if k != missing
    }}) for missing in BASE_STATS["action"]],
    *[(k, BASE_STATS | {k: dict.fromkeys(BASE_STATS["action"], [0.0] * n)})
    for k, n in [("action", 0), ("action", 1), ("action", 13), (REAR_KEY, 1)]],
    ("observation.state", {k: BASE_STATS[k] for k in ("action", "timestamp")}),
    ("action", {}),
    ("x", BASE_STATS | {"x": {}}),
])
def test_invalid_stats(
    root: Path, key: str, stats: dict[str, object], replay: bool,
) -> None:
    original = _png_contents(root)
    path = root / "meta/stats.json"
    path.write_text(json.dumps(stats))
    before = (root / "meta/info.json").stat()
    with closing(_recorder(root, resume=True)) as rec:
        with pytest.raises(ValueError, match=rf"stats\.json.*{key}"):
            if replay:
                rec.encode_replay_episode_and_cleanup(0)
            else:
                rec.consolidate()
        assert _png_contents(root) == original
        assert replay or not list(root.rglob("*.mp4"))
        assert os.path.samestat(before, (root / "meta/info.json").stat())
        assert not (root / "meta/metadata.json").exists()
        rec.consolidate(run_compute_stats=True)
    assert not list(root.rglob("*.png"))
    saved = json.loads(path.read_text())["action"]
    assert {"mean", "std", "min", "max"} <= saved.keys()


@pytest.mark.parametrize("field", ["mean", "q01", "q99"])
def test_double_stats_width(tmp_path: Path, field: str) -> None:
    root = tmp_path / "run"
    schema = {"action": {"shape": (14,), "dtype": "double", "names": None}}
    with closing(Recorder("local/test", str(root), features=schema)) as rec:
        _record_frames(rec)
        assert rec.save_episode()
    stats = {k: BASE_STATS[k].copy() for k in ("action", "timestamp")}
    stats["action"][field] = [0.0] * 13
    (root / "meta/stats.json").write_text(json.dumps(stats))
    rec = Recorder("local/test", str(root), features=schema, resume=True)
    error = pytest.raises(ValueError, match=r"stats\.json.*action.*shape")
    with closing(rec), error:
        rec.consolidate()


def test_info_acl(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    info = root / "meta/info.json"
    name = "system.posix_acl_access"
    entries = [(1, 6, -1), (2, 4, 65534), (4, 0, -1), (16, 4, -1), (32, 0, -1)]
    acl = pack("<I", 2) + b"".join(pack("<HHi", *e) for e in entries)
    try:
        os.setxattr(info, name, acl)
    except OSError as exc:
        if exc.errno != errno.ENOTSUP:
            raise
        attributes = {(info.stat().st_ino, name): acl}

        def read_acl(file: Path | int, key: str, **_: bool) -> bytes:
            state = os.fstat(file) if isinstance(file, int) else file.lstat()
            return attributes[state.st_ino, key]

        def write_acl(file: int, key: str, value: bytes) -> None:
            attributes[os.fstat(file).st_ino, key] = value

        monkeypatch.setattr(os, "getxattr", read_acl)
        monkeypatch.setattr(os, "setxattr", write_acl)
    with closing(_recorder(root, resume=True)) as rec:
        rec.consolidate()
    assert os.getxattr(info, name) == acl
    assert not list(root.rglob("*.png"))


def test_save_during_consolidation(root: Path) -> None:
    with closing(_recorder(root, resume=True)) as rec:
        waiting, lock = Event(), Lock()
        write = rec.dataset.meta.write_video_info

        def acquire() -> None:
            if not lock.acquire(blocking=False):
                waiting.set()
                lock.acquire()

        def submit() -> None:
            _record_frames(rec)
            assert rec.save_episode()
            assert waiting.wait(10)
            add.assert_not_called()
            folder = (root / REAR_IMAGES).with_name("episode_000001")
            assert not folder.exists()
            write()

        with (
            patch.object(rec, "_image_writer_lock") as guard,
            patch.object(rec.dataset.meta, "write_video_info", submit),
            patch.object(rec.dataset, "add_frame", wraps=rec.dataset.add_frame)
            as add,
        ):
            guard.__enter__.side_effect = acquire
            guard.__exit__.side_effect = lock.__exit__
            rec.consolidate(run_compute_stats=True)
            rec.wait_for_pending_saves()
    with closing(_recorder(root, resume=True)) as resumed:
        assert resumed.episode_count == 2
        resumed.consolidate()


@pytest.mark.parametrize("count,damaged", [(1, False), (3, False), (3, True)])
def test_finish_resumed_replay_together(
    tmp_path: Path, count: int, damaged: bool,
    capsys: pytest.CaptureFixture[str],
) -> None:
    root = _saved_root(tmp_path, count)
    original = _png_contents(root)
    history = root / "meta/episodes.jsonl"
    tables = sorted(root.rglob("*.parquet"))
    sync = os.fsync
    flushes: list[Path] = []

    def record(fd: int) -> None:
        sync(fd)
        flushes.append(Path(f"/proc/self/fd/{fd}").readlink())

    with closing(_recorder(root, resume=True)) as rec:
        if damaged:
            saved = tables[-1].read_bytes()
            tables[-1].write_bytes(tables[0].read_bytes())
            with pytest.raises(ValueError, match="episode_index"):
                rec.finish_replay_resume()
            assert _png_contents(root) == original
            tables[-1].write_bytes(saved)
        assert "Batch cleanup complete" not in capsys.readouterr().out
        with patch("os.fsync", record):
            rec.finish_replay_resume()
        output = capsys.readouterr().out
        assert "Batch cleanup complete" in output
        for index in range(count):
            assert f"Verified replay episode {index}" in output
        assert not list(root.rglob("*.png"))
        assert flushes.count(history) == 1
        assert all(path in flushes for path in tables)
        assert len(list(root.rglob("*.mp4"))) == 2 * count
        _record_frames(rec)
        assert rec.save_streamed_replay_episode()
        rec.wait_for_pending_replay_encodes()
        assert not list(root.rglob("*.png"))
        rec.consolidate()
    videos = list(root.rglob("*.mp4"))
    assert len(videos) == 2 * (count + 1)
    for path in videos:
        with av.open(str(path)) as video:
            assert len(list(video.decode(video=0))) == 2


def test_restart_batch_cleanup(tmp_path: Path) -> None:
    root = _saved_root(tmp_path, 3)
    unlink = Path.unlink

    def interrupt(path: Path, missing_ok: bool = False) -> None:
        if path.suffix == ".png" and len(list(root.rglob("*.png"))) == 7:
            raise PermissionError("interrupted cleanup")
        unlink(path, missing_ok=missing_ok)

    with closing(_recorder(root, resume=True)) as rec, patch.object(
        Path, "unlink", interrupt,
    ), pytest.raises(PermissionError, match="interrupted cleanup"):
        rec.finish_replay_resume()
    videos = {p: p.read_bytes() for p in root.rglob("*.mp4")}
    assert len(videos) == 6
    with closing(_recorder(root, resume=True)) as rec:
        rec.finish_replay_resume()
    _assert_files_preserved(videos)
    assert not list(root.rglob("*.png"))


@contextmanager
def _watches(root: Path, *watchers: Mock, fs: str = "ext4") -> Generator[Mock]:
    device = root.stat().st_dev
    number = f"{os.major(device)}:{os.minor(device)}"
    if fs == "dev":
        number, fs = "0:0", "ext4"
    data = f"34 1 {number} / /data rw - {fs} /dev/disk rw\n".encode()

    def read(path: object, *_args: object, **_kwargs: object) -> object:
        return io.BytesIO(data) if path == "/proc/self/mountinfo" else DEFAULT

    for watcher in watchers:
        watcher.read.return_value = []
    monitor = Mock(poll=Mock(return_value=[]))
    with (
        patch("simscale.utils.recorders.open", wraps=open, side_effect=read),
        patch("inotify_simple.INotify", side_effect=watchers),
        patch("select.poll", return_value=monitor),
    ):
        yield monitor


def _save_for_cleanup(rec: Recorder) -> None:
    _record_frames(rec)
    assert rec.save_episode()
    rec.wait_for_pending_saves()


@pytest.mark.parametrize("event", [
    "quiet", "changed", "table", "mount", "unavailable", "alias", "queued",
    "exhausted", "read",
])
def test_replay_reuses_only_watched_media(root: Path, event: str) -> None:
    full = OSError(errno.ENOSPC, "full")
    watchers = [Mock()]
    if event == "unavailable":
        watchers = [Mock(add_watch=Mock(side_effect=full)) for _ in range(2)]
    if event == "table":
        def descriptor(path: Path, _mask: int) -> int:
            return path.stat().st_ino

        watchers[0].add_watch.side_effect = descriptor
    rec = _recorder(root, resume=True)
    with _watches(root, *watchers) as monitor, closing(rec):
        if event == "queued":
            _record_frames(rec)
            assert rec.save_episode()
        rec.finish_replay_resume()
        if event in ("quiet", "queued"):
            flags = import_module("inotify_simple").flags
            mask = (
                flags.DELETE | flags.DELETE_SELF | flags.ATTRIB
                | flags.MOVED_FROM | flags.MOVED_TO | flags.MOVE_SELF
            )
            calls = watchers[0].add_watch.call_args_list
            folders = {c.args[0] for c in calls if c.args[1] & mask == mask}
            assert {root, (root / FRONT_VIDEO).parent} <= folders
            assert monitor.register.call_args.args[1] & select.POLLPRI
            if event == "queued":
                assert rec.dataset.meta.total_episodes == 2
                assert _png_contents(root)
            assert _next_cleanup_reused_video(root, rec)
            second = (root / FRONT_VIDEO).with_name("episode_000001.mp4")
            assert {root / FRONT_VIDEO, second} <= {c.args[0] for c in calls}
        else:
            _save_for_cleanup(rec)
            if event == "alias":
                _save_for_cleanup(rec)
                target = (root / REAR_VIDEO).with_name("episode_000002.mp4")
                target.hardlink_to(root / FRONT_VIDEO)
                reason = "shares a file"
            elif event == "table":
                table = root / FIRST_TABLE
                table.unlink()
                wd = table.parent.stat().st_ino
                change = SimpleNamespace(wd=wd, name=table.name)
                watchers[0].read.return_value = [change]
                reason = "Missing dataset media"
            else:
                (root / FRONT_VIDEO).unlink()
                reason = "episode_000000"
            if event == "exhausted":
                watchers[0].add_watch.side_effect = full
            elif event == "read":
                watchers[0].read.side_effect = OSError(errno.EIO, "read")
            elif event == "mount":
                monitor.poll.return_value = [(1, select.POLLPRI)]
            elif event == "changed":
                watchers[0].read.return_value = [SimpleNamespace(name="")]
            original = _png_contents(root)
            with pytest.raises(ValueError, match=reason):
                rec.encode_replay_episode_and_cleanup(1)
            assert _png_contents(root) == original
    for watcher in watchers:
        watcher.close.assert_called_once()


def _next_cleanup_reused_video(root: Path, rec: Recorder) -> bool:
    if rec.episode_count == 1:
        _save_for_cleanup(rec)
    trace = patch.object(Path, "lstat", autospec=True, side_effect=Path.lstat)
    with trace as seen:
        rec.encode_replay_episode_and_cleanup(1)
    assert not list(root.rglob("*.png"))
    return root / FRONT_VIDEO not in {c.args[0] for c in seen.call_args_list}


@pytest.mark.parametrize("missing_folder", [True, False])
def test_replay_watch_recovery(root: Path, missing_folder: bool) -> None:
    failed, ready = Mock(), Mock()

    def add_watch(path: Path, _mask: int) -> int:
        if missing_folder and path == (root / FRONT_VIDEO).parent:
            raise FileNotFoundError(path)
        return 1

    failed.add_watch.side_effect = add_watch
    rec = _recorder(root, resume=True)
    with _watches(root, failed, ready), closing(rec):
        if missing_folder:
            rec.encode_replay_episode_and_cleanup(0)
        else:
            occupied = root / NEXT_TABLE
            occupied.touch()
            with pytest.raises(ValueError, match="episode_000001"):
                rec.encode_replay_episode_and_cleanup(0)
            occupied.unlink()
        failed.close.assert_called_once()
        rec.encode_replay_episode_and_cleanup(0)
        assert _next_cleanup_reused_video(root, rec)
    ready.close.assert_called_once()


@pytest.mark.parametrize("fs", ["ext4", "tmpfs", "nfs", "dev", "mixed", "io"])
def test_replay_mount(root: Path, fs: str) -> None:
    mixed = fs in {"mixed", "io"}
    original = Path.stat

    def device(path: Path, *, follow_symlinks: bool = True) -> os.stat_result:
        saved = original(path, follow_symlinks=follow_symlinks)
        if mixed and path == (root / FRONT_VIDEO).parent:
            dev = saved.st_dev + 1
            return os.stat_result((*saved[:2], dev, *saved[3:]))
        return saved

    watcher = Mock()
    mount = "ext4" if mixed else fs
    rec = _recorder(root, resume=True)
    with closing(rec), _watches(root, watcher, Mock(), fs=mount):
        with patch.object(Path, "stat", device):
            if fs == "io":
                watcher.close.side_effect = OSError("watch close failed")
                with pytest.raises(OSError, match="watch close failed"):
                    rec.finish_replay_resume()
                return
            rec.finish_replay_resume()
        expected = fs in {"ext4", "tmpfs"}
        assert _next_cleanup_reused_video(root, rec) == expected


@pytest.mark.parametrize("backup", [False, True])
def test_native_replay_media_checks(root: Path, backup: bool) -> None:
    if backup:
        _link_front_video_backup(root)
    native = import_module("inotify_simple")
    create = native.INotify
    available = True

    def observe[**P, T](operation: Callable[P, T]) -> Callable[P, T]:
        def run(*args: P.args, **kwargs: P.kwargs) -> T:
            nonlocal available
            try:
                return operation(*args, **kwargs)
            except OSError as exc:
                assert exc.errno in {
                    errno.ENOSPC, errno.EMFILE, errno.ENFILE, errno.ENOSYS,
                    errno.ENOMEM, errno.EPERM,
                }, exc
                available = False
                raise
        return run

    local_mount = "simscale.utils.recorders._local_replay_mount"
    with (
        patch(local_mount, return_value=True),
        patch.object(create, "add_watch", observe(create.add_watch)),
        patch.object(native, "INotify", side_effect=observe(create)) as init,
        patch("select.poll", return_value=Mock(poll=Mock(return_value=[]))),
        closing(_recorder(root, resume=True)) as rec,
    ):
        rec.encode_replay_episode_and_cleanup(0)
        assert _next_cleanup_reused_video(root, rec) == available
        assert init.called
        front = root / FRONT_VIDEO
        if not backup:
            front.unlink()
            with pytest.raises(ValueError, match="episode_000000"):
                rec.encode_replay_episode_and_cleanup(1)
            return
        _save_for_cleanup(rec)
        original = _png_contents(root)
        (root.parent / "backup.mp4").write_bytes(front.read_bytes())
        sync = os.fsync

        def fail(fd: int) -> None:
            if _descriptor_matches(fd, front):
                raise OSError(errno.EIO, "changed video")
            sync(fd)

        with patch("os.fsync", fail), pytest.raises(OSError, match=front.name):
            rec.encode_replay_episode_and_cleanup(2)
        assert _png_contents(root) == original


def test_replay_watch_reports_invalid_api(root: Path) -> None:
    watcher = Mock(add_watch=Mock(side_effect=AttributeError("bad API")))
    with (
        closing(_recorder(root, resume=True)) as rec,
        _watches(root, watcher) as monitor,
        pytest.raises(AttributeError, match="bad API"),
    ):
        rec.finish_replay_resume()
    assert monitor.register.call_args.args[0].closed
    watcher.close.assert_called_once()


@pytest.mark.parametrize("encode", [False, True])
def test_resume_reports_pending_failure(root: Path, encode: bool) -> None:
    rec = _recorder(root, resume=True)
    _record_frames(rec)
    target, method = ((rec, "encode_replay_episode_and_cleanup") if encode
                      else (rec.dataset, "save_episode"))
    with patch.object(target, method, side_effect=OSError("worker failed")):
        if encode:
            assert rec.save_streamed_replay_episode()
        original = _png_contents(root)
        if not encode:
            assert rec.save_episode()
        with pytest.raises(OSError, match="worker failed"):
            rec.finish_replay_resume()
    failure = pytest.raises(OSError, match="worker failed")
    with failure if encode else nullcontext():
        rec.close()
    _assert_files_preserved(original)


def test_replay_watch_close_failure(root: Path) -> None:
    watcher = Mock(close=Mock(side_effect=OSError("watch close failed")))
    rec = _recorder(root, resume=True)
    with _watches(root, watcher), closing(rec):
        rec.finish_replay_resume()
        rec.enable_disk_buffering()
        _record_frames(rec)
        with pytest.raises(OSError, match="watch close failed"):
            rec.close()
        assert rec.dataset.image_writer is None
        assert not list(root.parent.glob("lerobot_frames_*"))
