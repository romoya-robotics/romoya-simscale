import errno
import io
import json
import os
import pickle
import re
import select
import struct
import subprocess
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, nullcontext
from fractions import Fraction
from functools import partialmethod
from importlib import import_module
from pathlib import Path
from threading import Event, Lock
from typing import Protocol
from unittest.mock import Mock, patch

import av
import pytest
import torch

from simscale.utils.recorders import LeRobotRecorderManager as Recorder
from simscale.utils.video_tools import (
    find_working_video_tools,
    working_video_tools_on_path,
)

INVALID_PNG_FORMATS = ("gray", "rgba", "rgb48be", "pal8")
BAD_IMAGES = ("payload", "crc", "size", *INVALID_PNG_FORMATS)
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
        pixels = values.byte().view(-1, 1, 1, 1).expand(-1, 12, 16, 3)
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
        "equal": r"-bf 0 -vf settb=1/3840000,setpts=PTS+259*eq(N\,4) "
                 "-fps_mode passthrough -enc_time_base 1:3840000",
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


def _png_contents(root: Path) -> dict[Path, bytes]:
    images = {path: path.read_bytes() for path in root.rglob("*.png")}
    assert images
    return images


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
        with working_video_tools_on_path():
            entered.set()
            assert release.wait(5)
            assert os.environ["PATH"] == f"{tools}{os.pathsep}{original_path}"

    with ThreadPoolExecutor(max_workers=1) as pool:
        with working_video_tools_on_path():
            worker = pool.submit(encode)
            assert entered.wait(5)
        finder = "simscale.utils.video_tools.find_working_video_tools"
        other = patch(finder, return_value=tools / "other")
        conflict = pytest.raises(RuntimeError, match="other")
        with other, conflict, working_video_tools_on_path():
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
) -> Recorder:
    robot = Mock(camera_names=["rgb1", "rgb2"], camera_lerobot_key=str)
    features = {
        "action": {"dtype": "float32", "shape": (14,)},
        "observation.state": {"dtype": "float32", "shape": (14,)},
        REAR_KEY: {"dtype": "image", "shape": (12, 16, 3)},
        "observation.images.rgb1": {
            "dtype": "video" if mixed else "image", "shape": (12, 16, 3),
        },
    }
    return Recorder(
        "local/test", str(root), robot_spec=robot, features=features,
        use_videos=mixed, resume=resume,
    )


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
        path = sorted(root.rglob("*.parquet"))[0]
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
                frame = root / REAR_IMAGES / "frame_000001.png"
                frame.write_bytes(rows[1]["bytes"])
        values = import_module("pyarrow").array(rows, table[REAR_KEY].type)
        column = table.column_names.index(REAR_KEY)
        parquet.write_table(table.set_column(column, REAR_KEY, values), path)
        original = _png_contents(root)
        with pytest.raises(ValueError, match=r"rgb2.*frame_000001"):
            rec.consolidate()
    assert _png_contents(root) == original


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
        if not damage:
            real_open = Mock(wraps=open)

            def deny(path: Path, *args: object, **kwargs: object) -> object:
                if path == frame:
                    raise PermissionError(13, "denied", str(frame))
                return real_open(path, *args, **kwargs)

            with (
                patch("builtins.open", deny),
                pytest.raises(PermissionError, match=re.escape(frame.name)),
            ):
                recorder.encode_replay_episode_and_cleanup(0)
            assert _png_contents(root) == original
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


@pytest.mark.parametrize("damage", ["shift", "size"])
@pytest.mark.parametrize("replay", [False, True])
def test_recheck_rebuild_sources(
    tmp_path: Path, damage: str, replay: bool,
) -> None:
    root = _saved_root(tmp_path)
    with closing(_recorder(root, resume=True)) as recorder:
        folder = root / REAR_IMAGES
        if damage == "shift":
            (folder / "frame_000000.png").rename(folder / "frame_000002.png")
        else:
            _write_media(folder / "frame_000001.png", 1, "size")
        before = _png_contents(root)
        with pytest.raises(OSError, match=r"rgb2/episode_000000"):
            if replay:
                recorder.encode_replay_episode_and_cleanup(0)
            else:
                recorder.consolidate()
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
        with patch.object(df, "_get_origin_metadata", wraps=lookup) as calls:
            assert recorder.save_episode()
            recorder.wait_for_pending_saves()
        calls.assert_not_called()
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
@pytest.mark.parametrize("recreate", [False, True])
def test_preserve_replaced_folder(
    tmp_path: Path, replay: bool, recreate: bool,
) -> None:
    root = _saved_root(tmp_path)
    images = root / REAR_IMAGES
    with closing(_recorder(root, resume=True)) as rec:
        encode = _bind_video_encoder(rec.dataset)

        def swap(index: int) -> object:
            result = encode(index)
            original = tmp_path / "original"
            if not original.exists():
                if recreate:
                    original.mkdir()
                    for frame in images.iterdir():
                        frame.rename(original / frame.name)
                    images.rmdir()
                else:
                    images.rename(original)
                images.mkdir()
                (images / "replacement").write_bytes(b"keep")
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
    assert (images / "replacement").read_bytes() == b"keep"
    assert len(_png_contents(tmp_path)) == 4


@pytest.mark.parametrize(
    "failure",
    ["flush", "late_change", "appears", "appears_replay", "null", "bool"],
)
def test_stats_failure_keeps_pngs(tmp_path: Path, failure: str) -> None:
    root = _saved_root(tmp_path, 2)
    original = _png_contents(root)
    stats = root / "meta/stats.json"
    real_fsync = os.fsync

    def fail_flush(descriptor: int) -> None:
        path = Path(f"/proc/self/fd/{descriptor}").readlink()
        if failure == "flush" and path == stats:
            raise OSError(5, "Input/output error")
        real_fsync(descriptor)
        if failure in ("null", "bool") and path.suffix == ".mp4":
            saved = json.loads(stats.read_text())
            if failure == "null":
                saved["action"]["mean"] = None
            else:
                saved["action"]["mean"][0] = False
            stats.write_text(json.dumps(saved))
        if failure.startswith(("late", "appears")) and path == stats.parent:
            assert stats.exists() == (failure == "late_change")
            stats.write_text("{}")

    error = OSError if failure == "flush" else ValueError
    with (
        closing(_recorder(root, resume=True)) as recorder,
        patch("os.fsync", side_effect=fail_flush),
        pytest.raises(error, match=r"stats\.json"),
    ):
        if failure == "appears_replay":
            recorder.encode_replay_episode_and_cleanup(0)
        else:
            recorder.consolidate(run_compute_stats=failure != "appears")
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


@pytest.mark.parametrize(
    ("file", "damage", "reason"),
    [
        ("episodes.jsonl", b'{}\n{', r"episodes\.jsonl.*2"),
        ("tasks.jsonl", b'{"task":"broken"}', r"tasks\.jsonl.*1"),
        ("info.json", b"{", r"info\.json"),
        ("info.json", b"float", r"info\.json"),
        ("info.json", b"utf-16", r"info\.json"),
        ("info.json", b"utf-32", r"info\.json"),
        ("info.json", b"utf-8-sig", r"info\.json"),
        ("episodes.jsonl", b"bool", r"episodes\.jsonl"),
        ("stats.json", b"{", r"stats\.json"),
        ("stats.json", b'{"action":{}}', r"stats\.json.*action"),
        ("stats.json", b'{"action":{"mean":{}}}', r"stats\.json.*action"),
    ],
)
def test_replay_names_damaged_metadata(
    tmp_path: Path, file: str, damage: bytes, reason: str,
) -> None:
    root = _saved_root(tmp_path, 2)
    original = _png_contents(root)
    with closing(_recorder(root, resume=True)) as rec:
        path = root / "meta" / file
        if damage.startswith(b"utf-"):
            path.write_bytes(path.read_text().encode(damage.decode()))
            with pytest.raises(ValueError):
                import_module("lerobot.common.datasets.utils").load_json(path)
        elif damage == b"float":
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
    writing, waiting = Event(), Event()
    lock = Lock()
    with closing(_recorder(root, resume=True)) as rec:
        publish = Mock(wraps=rec.dataset.meta.save_episode)
        sync = os.fsync
        first = next(root.rglob("*.parquet"))
        second = first.with_name("episode_000001.parquet")
        flushed: list[Path] = []

        def save(*args: object) -> None:
            writing.set()
            assert waiting.wait(10)
            assert second in flushed
            assert second.parent in flushed[flushed.index(second) + 1:]
            publish(*args)

        def start_save(fd: int) -> None:
            sync(fd)
            path = Path(f"/proc/self/fd/{fd}").readlink()
            flushed.append(path)
            if path == first:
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


@pytest.mark.parametrize(
    "failure", ["decode", "probe", "load", "write", "stats",
                "partial", "missing", "resumed"],
)
def test_retry_consolidation(tmp_path: Path, failure: str) -> None:
    resume = failure in ("probe", "load", "stats", "resumed")
    root = _saved_root(tmp_path) if resume else tmp_path / "recording"
    front = root / FRONT_VIDEO
    if failure == "resumed":
        _write_media(front, 2)
    with closing(_recorder(root, resume=resume)) as rec:
        if not resume:
            _record_frames(rec)
            assert rec.save_episode()
            rec.wait_for_pending_saves()
        original = _png_contents(root)
        info = root / "meta/info.json"
        backup = info.read_bytes()
        error = OSError("temporary failure")

        def truncate() -> None:
            (rec.dataset.meta.root / "meta/info.json").write_text("{")
            raise error

        def interrupt(index: int) -> None:
            assert index == 0
            if failure != "resumed":
                _write_media(front, 2)
            if failure != "missing":
                rear = root / REAR_VIDEO
                rear.parent.mkdir(parents=True, exist_ok=True)
                rear.write_bytes(b"incomplete")
            raise error

        ds = rec.dataset
        module = "lerobot.common.datasets"
        interrupted = failure in ("partial", "missing", "resumed")
        fault = {
            "encode": patch.object(ds, "encode_episode_videos", interrupt),
            "decode": patch("av.open", side_effect=error),
            "probe": patch(
                f"{module}.video_utils.get_video_info",
                side_effect=[{"video.width": 16}, error],
            ),
            "load": patch.object(ds, "load_hf_dataset", side_effect=error),
            "write": patch.object(ds.meta, "write_video_info", truncate),
            "stats": patch(
                f"{module}.lerobot_dataset.compute_stats_from_parquet",
                side_effect=error,
            ),
        }["encode" if interrupted else failure]
        expected = RuntimeError if failure == "decode" else OSError
        with fault, pytest.raises(expected, match="temporary failure"):
            rec.consolidate(run_compute_stats=True)
        assert _png_contents(root) == original
        if failure == "write":
            assert info.read_bytes() == backup
        if interrupted:
            assert front.exists() == resume
            if failure != "missing":
                video = root / ".resume_quarantine" / REAR_VIDEO
                saved = video.with_suffix(".mp4.interrupted")
                assert saved.read_bytes() == b"incomplete"
        rec.consolidate(run_compute_stats=True)
    assert not list(root.rglob("*.png"))
    with closing(_recorder(root, resume=True)) as reopened:
        assert reopened.episode_count == 1


@pytest.mark.parametrize("case", ["inside", "equal", "outside"])
def test_video_time_near_table_tolerance(tmp_path: Path, case: str) -> None:
    root = tmp_path / "recording"
    with closing(_recorder(root, resume=False)) as rec:
        _record_frames(rec, n=6)
        assert rec.save_episode()
    parquet = import_module("pyarrow.parquet")
    arrow = import_module("pyarrow")
    path = next(root.rglob("*.parquet"))
    table = parquet.read_table(path)
    times_s = table["timestamp"].to_pylist()
    inside = case == "inside"
    if case == "equal":
        times_s[4] = 0.13330078125
    else:
        times_s[-1] = 0.16675 if inside else 0.166751
    column = table.column_names.index("timestamp")
    values = arrow.array(times_s, type=arrow.float32())
    parquet.write_table(table.set_column(column, "timestamp", values), path)
    video = root / FRONT_VIDEO
    original = _png_contents(root)
    with closing(_recorder(root, resume=True)) as rec:
        encode = _bind_video_encoder(rec.dataset)

        def rounded(index: int) -> None:
            encode(index)
            _write_media(video, 6, "equal" if case == "equal" else "rounded")
            with av.open(str(video)) as stream:
                frames = list(stream.decode(video=0))
                if case == "equal":
                    assert frames[4].pts == 512259
                    assert frames[4].time_base == Fraction(1, 3840000)
                else:
                    last = frames[-1]
                    assert last.time is not None
                    gap_s = abs(last.time - values[-1].as_py())
                    assert (gap_s < 0.0001) == inside

        with patch.object(rec.dataset, "encode_episode_videos", rounded):
            if inside:
                rec.encode_replay_episode_and_cleanup(0)
            else:
                with pytest.raises(ValueError, match="Video timestamp"):
                    rec.encode_replay_episode_and_cleanup(0)
        if not inside:
            assert _png_contents(root) == original
            assert not video.exists()
            rec.encode_replay_episode_and_cleanup(0)
    assert not list(root.rglob("*.png"))


@pytest.mark.parametrize("target", ["video", "table", "metadata", "directory"])
def test_failed_flush_blocks_retry(tmp_path: Path, target: str) -> None:
    root = _saved_root(tmp_path)
    original = _png_contents(root)
    path = {
        "video": root / FRONT_VIDEO,
        "table": next(root.rglob("*.parquet")),
        "metadata": root / "meta/info.json",
        "directory": root / "meta",
    }[target]
    sync = os.fsync
    failed = False

    def fail_once(descriptor: int) -> None:
        nonlocal failed
        if not failed and os.path.samestat(os.fstat(descriptor), path.stat()):
            failed = True
            raise OSError(5, "Input/output error")
        sync(descriptor)

    with closing(_recorder(root, resume=True)) as rec:
        with (
            patch("os.fsync", fail_once),
            pytest.raises(OSError, match=re.escape(path.name)),
        ):
            rec.consolidate()
        with pytest.raises(ValueError, match="sync-failed"):
            rec.consolidate()
        with pytest.raises(ValueError, match="sync-failed"):
            rec.encode_replay_episode_and_cleanup(0)
    with pytest.raises(ValueError, match="sync-failed") as error:
        _recorder(root, resume=True).close()
    assert _png_contents(root) == original
    assert "flush" in str(error.value).lower()
    assert str(path) in str(error.value)
    marker = root / "meta/.cleanup-sync-failed"
    assert marker.read_text() == str(path)
    marker.unlink()
    with closing(_recorder(root, resume=True)) as rec:
        rec.consolidate()
    assert not list(root.rglob("*.png"))


@pytest.mark.parametrize("fault", ["open", "read", "damaged", "snappy"])
def test_replay_table_errors(tmp_path: Path, fault: str) -> None:
    damaged = fault in ("damaged", "snappy")
    root = _saved_root(tmp_path)
    original = _png_contents(root)
    path = next(root.rglob("*.parquet"))
    with closing(_recorder(root, resume=True)) as rec:
        if fault == "snappy":
            parquet = import_module("pyarrow.parquet")
            parquet.write_table(
                parquet.read_table(path), path,
                compression="snappy", use_dictionary=False,
            )
            column = parquet.read_metadata(path).row_group(0).column(0)
            end = column.data_page_offset + column.total_compressed_size
            data = bytearray(path.read_bytes())
            data[end - 6:end] = bytes([255]) * 6
            path.write_bytes(data)
        elif damaged:
            data = bytearray(path.read_bytes())
            data[4:24] = bytes(20)
            path.write_bytes(data)
        io = OSError("read I/O")
        target = "pyarrow.parquet.ParquetFile"
        if fault == "read":
            target += ".iter_batches"
        error = ValueError if damaged else OSError
        reason = re.escape(path.name) + ("" if damaged else ".*read I/O")
        guard = nullcontext() if damaged else patch(target, side_effect=io)
        with guard, pytest.raises(error, match=reason):
            rec.encode_replay_episode_and_cleanup(0)
    assert _png_contents(root) == original


@pytest.mark.parametrize("case", ["unknown", "unused", "both", "duplicate"])
def test_cleanup_checks_declared_tasks(tmp_path: Path, case: str) -> None:
    root = _saved_root(tmp_path)
    original = _png_contents(root)
    episodes = root / "meta/episodes.jsonl"
    episode = json.loads(episodes.read_text())
    task = episode["tasks"][0] if case == "duplicate" else "second"
    episode["tasks"].append(task)
    episodes.write_text(json.dumps(episode) + "\n")
    if case in ("unused", "both"):
        info = root / "meta/info.json"
        info.write_text(json.dumps(json.loads(info.read_text()) | {
            "total_tasks": 2,
        }))
        with (root / "meta/tasks.jsonl").open("a") as out:
            out.write(json.dumps({"task_index": 1, "task": task}) + "\n")
    if case == "both":
        parquet = import_module("pyarrow.parquet")
        path = next(root.rglob("*.parquet"))
        table = parquet.read_table(path)
        column = table.column_names.index("task_index")
        values = import_module("pyarrow").array([0, 1])
        changed = table.set_column(column, "task_index", values)
        parquet.write_table(changed, path)
    with closing(_recorder(root, resume=True)) as rec:
        if case == "both":
            rec.encode_replay_episode_and_cleanup(0)
            assert not list(root.rglob("*.png"))
            return
        with pytest.raises(ValueError, match="task"):
            rec.encode_replay_episode_and_cleanup(0)
    assert _png_contents(root) == original


@pytest.mark.parametrize("existing_front", [False, True])
@pytest.mark.parametrize("damage", ["fps", "alias", "missing"])
def test_retry_rejected_encoder_output(
    tmp_path: Path, existing_front: bool, damage: str,
) -> None:
    root = _saved_root(tmp_path)
    original = _png_contents(root)
    front = root / FRONT_VIDEO
    rear = root / REAR_VIDEO
    if existing_front:
        _write_media(front, 2)
    with closing(_recorder(root, resume=True)) as rec:
        def encode(index: int) -> None:
            assert index == 0
            if not existing_front:
                _write_media(front, 2, "fps" if damage == "fps" else "none")
            if damage == "alias":
                rear.parent.mkdir(parents=True, exist_ok=True)
                rear.hardlink_to(front)
            elif damage != "missing":
                _write_media(rear, 2, "fps")

        error, reason = {
            "fps": (RuntimeError, "fps"),
            "alias": (ValueError, "shares a file"),
            "missing": (ValueError, re.escape(rear.name)),
        }[damage]
        with (
            patch.object(rec.dataset, "encode_episode_videos", encode),
            pytest.raises(error, match=reason),
        ):
            rec.consolidate()
        assert _png_contents(root) == original
        assert front.exists() == existing_front
        assert not rear.exists()
        archived = list(root.rglob("*.mp4.interrupted"))
        new_files = int(not existing_front) + int(damage != "missing")
        assert len(archived) == new_files
        rec.consolidate()
    assert not list(root.rglob("*.png"))


@pytest.mark.parametrize("batch_size", [1, 2])
@pytest.mark.parametrize(
    ("column", "value", "message"),
    [
        ("action", None, "row 1: Null value in action for episode 1"),
        (
            "observation.state", float("inf"),
            "row 1: Nonfinite value inf in observation.state for episode 1",
        ),
        (
            "timestamp", float("nan"),
            "row 1: Nonfinite value nan in timestamp for episode 1",
        ),
        ("task_index", None, "row 1: Null value in task_index for episode 1"),
        (
            "task_index", 99,
            r"row 1: 99, expected one of \[0\]\."
            " Wrong task_index for episode 1",
        ),
        ("frame_index", 0, "Wrong frame_index"),
        ("index", 1, r"row 1: 1, expected 3\. Wrong index for episode 1"),
        ("timestamp", None, "Wrong timestamp spacing"),
    ],
)
def test_invalid_last_batch_preserves_all_sources(
    tmp_path: Path, column: str, value: float | None, message: str,
    batch_size: int,
) -> None:
    root = _saved_root(tmp_path, 2)
    original = _png_contents(root)
    parquet = import_module("pyarrow.parquet")
    path = sorted(root.rglob("*.parquet"))[-1]
    table = parquet.read_table(path)
    values = table[column].to_pylist()
    if column in ("action", "observation.state"):
        values[1][-1] = value
    elif column == "timestamp" and value is None:
        values[0] -= 0.00008
        values[1] += 0.00008
    else:
        values[1] = value
    array = import_module("pyarrow").array(values, type=table[column].type)
    changed = table.set_column(table.column_names.index(column), column, array)
    reader = parquet.ParquetFile
    batches = partialmethod(reader.iter_batches, batch_size=batch_size)
    with (
        closing(_recorder(root, resume=True)) as rec,
        patch.object(reader, "iter_batches", batches),
        pytest.raises(ValueError, match=message),
    ):
        parquet.write_table(changed, path)
        rec.consolidate()
    assert _png_contents(root) == original


@pytest.mark.parametrize(
    "damage",
    ["video", "fifo", "directory", "corrupt", "table", "next", "none"],
)
def test_replay_after_cleanup(tmp_path: Path, damage: str) -> None:
    root = _saved_root(tmp_path)
    with closing(_recorder(root, resume=True)) as rec:
        rec.encode_replay_episode_and_cleanup(0)
        assert not list(root.rglob("*.png"))
        table = next(root.rglob("*.parquet"))
        if damage in ("fifo", "directory"):
            video = root / FRONT_VIDEO
            video.unlink()
            if damage == "fifo":
                os.mkfifo(video)
            else:
                video.mkdir()
            with pytest.raises(ValueError, match=re.escape(str(video))):
                rec.encode_replay_episode_and_cleanup(0)
            return
        if damage == "video":
            (root / FRONT_VIDEO).unlink()
        elif damage == "corrupt":
            (root / FRONT_VIDEO).write_bytes(b"corrupt")
            with pytest.raises(RuntimeError, match="rgb1"):
                rec.encode_replay_episode_and_cleanup(0)
            return
        elif damage == "table":
            _shift_timestamps(table)
        elif damage == "next":
            table.with_name("episode_000001.parquet").write_bytes(b"partial")
        else:
            with patch("av.open", side_effect=AssertionError) as opened:
                rec.encode_replay_episode_and_cleanup(0)
            opened.assert_not_called()
            return
        reason = {
            "video": "rgb1", "table": "timestamp", "next": "000001.parquet",
        }[damage]
        with pytest.raises(ValueError, match=reason):
            rec.encode_replay_episode_and_cleanup(0)


@pytest.mark.parametrize("video", [False, True])
def test_replay_rejects_fifo(tmp_path: Path, video: bool) -> None:
    root = _saved_root(tmp_path)
    with closing(_recorder(root, resume=True)) as rec:
        path = root / REAR_VIDEO
        if video:
            path.parent.mkdir(parents=True, exist_ok=True)
        else:
            path = root / REAR_IMAGES / "frame_000001.png"
            path.unlink()
        os.mkfifo(path)
        with (
            patch("av.open", side_effect=AssertionError("opened FIFO")),
            pytest.raises(ValueError, match="regular file"),
        ):
            rec.encode_replay_episode_and_cleanup(0)
    assert not (root / FRONT_VIDEO).exists()
    assert path.is_fifo()


@pytest.mark.parametrize("replay", [False, True])
@pytest.mark.parametrize("kind", ["fifo", "directory"])
def test_cleanup_preflights_numbered_paths_with_video(
    tmp_path: Path, replay: bool, kind: str,
) -> None:
    root = _saved_root(tmp_path)
    for video in (FRONT_VIDEO, REAR_VIDEO):
        _write_media(root / video, 2)
    original = _png_contents(root)
    path = root / REAR_IMAGES / "frame_000001.png"
    with closing(_recorder(root, resume=True)) as rec:
        path.unlink()
        if kind == "fifo":
            os.mkfifo(path)
        else:
            path.mkdir()
        with pytest.raises(ValueError, match=re.escape(str(path))):
            if replay:
                rec.encode_replay_episode_and_cleanup(0)
            else:
                rec.consolidate()
        assert path.is_fifo() if kind == "fifo" else path.is_dir()
        for saved, data in original.items():
            if saved != path:
                assert saved.read_bytes() == data
        path.rename(tmp_path / "unexpected")
        if replay:
            rec.encode_replay_episode_and_cleanup(0)
        else:
            rec.consolidate()
    assert not list(root.rglob("*.png"))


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


def test_replay_missing_pending_folder(tmp_path: Path) -> None:
    root = tmp_path / "recording"
    with closing(_recorder(root, resume=False)) as rec:
        _record_frames(rec)
        assert rec.save_episode()
        rec.wait_for_pending_saves()
        (root / REAR_IMAGES).rename(tmp_path / "original")
        before = _png_contents(root)
        with pytest.raises(OSError, match="rgb2"):
            rec.encode_replay_episode_and_cleanup(0)
        assert _png_contents(root) == before
        assert not list(root.rglob("*.mp4"))


@pytest.mark.parametrize("kind", ["directory", "fifo", "alias"])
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
        else:
            front = (root / FRONT_VIDEO).with_name(other.name)
            _write_media(front, 2)
            other.hardlink_to(front)
        with pytest.raises(ValueError, match=re.escape(other.name)):
            rec.encode_replay_episode_and_cleanup(0)
    assert _png_contents(root) == original


@pytest.mark.parametrize("missing", [False, True])
def test_replay_rechecks_other_table(tmp_path: Path, missing: bool) -> None:
    root = _saved_root(tmp_path, 2)
    original = _png_contents(root)
    other = sorted(root.rglob("*.parquet"))[1]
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
def test_reject_nonfinite_saved_stats(tmp_path: Path, value: str) -> None:
    root = _saved_root(tmp_path)
    original = _png_contents(root)
    stats = root / "meta/stats.json"
    stats.write_text('{"action":{"mean":[' + value + ']}}')
    with (
        closing(_recorder(root, resume=True)) as rec,
        pytest.raises(ValueError, match=r"stats\.json"),
    ):
        rec.encode_replay_episode_and_cleanup(0)
    assert _png_contents(root) == original


def test_replay_preserves_source_read_error(tmp_path: Path) -> None:
    root = _saved_root(tmp_path)
    original = _png_contents(root)
    path = root / REAR_IMAGES / "frame_000001.png"
    fault = PermissionError(13, "denied", str(path))
    with (
        closing(_recorder(root, resume=True)) as rec,
        patch.object(rec, "_check_camera_sequence", side_effect=fault),
        pytest.raises(PermissionError) as error,
    ):
        rec.encode_replay_episode_and_cleanup(0)
    assert error.value is fault
    assert _png_contents(root) == original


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


@pytest.mark.parametrize("damage", ["rewrite", "truncate", "append"])
def test_replay_rejects_changed_episode_history(
    tmp_path: Path, damage: str,
) -> None:
    root = _saved_root(tmp_path, 2)
    path = root / "meta/episodes.jsonl"
    with closing(_recorder(root, resume=True)) as rec:
        rec.encode_replay_episode_and_cleanup(0)
        original = _png_contents(root)
        rows = path.read_bytes().splitlines(keepends=True)
        saved = path.stat()
        if damage == "rewrite":
            path.write_bytes(rows[1] + rows[0])
        elif damage == "truncate":
            path.write_bytes(rows[0])
        else:
            path.write_bytes(b"".join(rows) + rows[1])
        os.utime(path, ns=(saved.st_atime_ns, saved.st_mtime_ns))
        with pytest.raises(ValueError, match=r"episodes\.jsonl"):
            rec.encode_replay_episode_and_cleanup(1)
        assert _png_contents(root) == original
        path.write_bytes(b"".join(rows))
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
        rec.encode_replay_episode_and_cleanup(1)
        rec.consolidate()
    assert not list(root.rglob("*.png"))
    rows = path.read_bytes().splitlines()
    assert [json.loads(row)["length"] for row in rows] == [2, 3]


@pytest.mark.parametrize("damage", ["cleaned", "partial", "corrupt"])
def test_replay_requires_rebuildable_pending_video(
    tmp_path: Path, damage: str,
) -> None:
    root = _saved_root(tmp_path, 2)
    with closing(_recorder(root, resume=True)) as rec:
        if damage == "cleaned":
            rec.encode_replay_episode_and_cleanup(0)
            (root / FRONT_VIDEO).unlink()
        else:
            frame = root / REAR_IMAGES / "frame_000001.png"
            if damage == "partial":
                frame.unlink()
            else:
                frame.write_bytes(b"invalid")
        original = _png_contents(root)
        with pytest.raises(ValueError, match="episode_000000"):
            rec.encode_replay_episode_and_cleanup(1)
        assert _png_contents(root) == original


@pytest.mark.parametrize("missing", ["mean", "std", "min", "max"])
@pytest.mark.parametrize("replay", [True, False])
def test_incomplete_stats_preserve_sources(
    tmp_path: Path, missing: str, replay: bool,
) -> None:
    root = _saved_root(tmp_path)
    original = _png_contents(root)
    path = root / "meta/stats.json"
    fields = {"mean", "std", "min", "max"}
    values = {key: [1.0] * 14 for key in sorted(fields - {missing})}
    path.write_text(json.dumps({"action": values}))
    with closing(_recorder(root, resume=True)) as rec:
        reason = rf"stats\.json.*action.*{missing}"
        with pytest.raises(ValueError, match=reason):
            if replay:
                rec.encode_replay_episode_and_cleanup(0)
            else:
                rec.consolidate()
        assert _png_contents(root) == original
        rec.consolidate(run_compute_stats=True)
    assert not list(root.rglob("*.png"))
    assert fields <= json.loads(path.read_text())["action"].keys()


def test_failed_table_flush_prevents_publication(tmp_path: Path) -> None:
    root = _saved_root(tmp_path)
    history = root / "meta/episodes.jsonl"
    original = history.read_bytes()
    sync = os.fsync

    def reject_table(fd: int) -> None:
        path = Path(f"/proc/self/fd/{fd}").readlink()
        if path.suffix == ".parquet":
            raise OSError(5, "table flush failed")
        sync(fd)

    with closing(_recorder(root, resume=True)) as rec:
        _record_frames(rec)
        with patch("os.fsync", reject_table):
            assert rec.save_episode()
            with pytest.raises(OSError, match=r"episode_000001\.parquet"):
                rec.wait_for_pending_saves()
        assert history.read_bytes() == original
        assert rec.dataset.meta.total_episodes == 1
    assert len(_png_contents(root)) == 8


def test_consolidation_keeps_late_info_change(tmp_path: Path) -> None:
    root = _saved_root(tmp_path)
    info = root / "meta/info.json"
    original = _png_contents(root)
    sync = os.fsync

    def change_info(fd: int) -> None:
        path = Path(f"/proc/self/fd/{fd}").readlink()
        sync(fd)
        if path.name == "info.json" and path != info:
            info.write_text("{}")

    with (
        closing(_recorder(root, resume=True)) as rec,
        patch("os.fsync", change_info),
        pytest.raises(ValueError, match=r"info\.json"),
    ):
        rec.consolidate()
    assert info.read_text() == "{}"
    assert _png_contents(root) == original


def test_empty_flush_marker_names_unknown_path(tmp_path: Path) -> None:
    root = _saved_root(tmp_path)
    marker = root / "meta/.cleanup-sync-failed"
    marker.touch()
    with pytest.raises(ValueError, match="unknown") as error:
        _recorder(root, resume=True).close()
    assert str(marker) in str(error.value)
    assert marker.exists()


def test_staged_flush_failure_identifies_temporary_file(
    tmp_path: Path,
) -> None:
    root = _saved_root(tmp_path)
    original = _png_contents(root)
    info = root / "meta/info.json"
    before = info.read_bytes()
    sync = os.fsync
    failed: list[Path] = []

    def fail_staged(fd: int) -> None:
        path = Path(f"/proc/self/fd/{fd}").readlink()
        if path.name == "info.json" and path != info:
            failed.append(path)
            raise OSError(5, "Input/output error")
        sync(fd)

    with (
        closing(_recorder(root, resume=True)) as rec,
        patch("os.fsync", fail_staged),
        pytest.raises(OSError) as error,
    ):
        rec.consolidate()
    assert info.read_bytes() == before
    assert _png_contents(root) == original
    staged, = failed
    assert error.value.filename == str(staged)
    assert (root / "meta/.cleanup-sync-failed").read_text() == str(staged)


@pytest.mark.parametrize("mode", [0o600, 0o640, 0o2640])
def test_consolidation_preserves_info_permissions(
    tmp_path: Path, mode: int,
) -> None:
    root = _saved_root(tmp_path)
    info = root / "meta/info.json"
    info.chmod(mode)
    with closing(_recorder(root, resume=True)) as rec:
        rec.consolidate()
    assert info.stat().st_mode & 0o7777 == mode
    assert not list(root.rglob("*.png"))


@pytest.mark.parametrize("width", [0, 1, 13])
def test_invalid_action_stats_width(tmp_path: Path, width: int) -> None:
    root = _saved_root(tmp_path)
    original = _png_contents(root)
    fields = ("mean", "std", "min", "max")
    stats = {"action": {key: [0.0] * width for key in fields}}
    (root / "meta/stats.json").write_text(json.dumps(stats))
    with closing(_recorder(root, resume=True)) as rec:
        with pytest.raises(ValueError, match=r"stats\.json.*action"):
            rec.encode_replay_episode_and_cleanup(0)
        assert _png_contents(root) == original


def test_consolidation_preserves_info_acl(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = _saved_root(tmp_path)
    info = root / "meta/info.json"
    name = "system.posix_acl_access"
    entries = [(1, 6, -1), (2, 4, 65534), (4, 0, -1), (16, 4, -1), (32, 0, -1)]
    acl = struct.pack("<I", 2) + b"".join(
        struct.pack("<HHi", *entry) for entry in entries
    )
    try:
        os.setxattr(info, name, acl)
    except OSError as exc:
        if exc.errno != errno.ENOTSUP:
            raise
        attributes = {(info.stat().st_ino, name): acl}

        def read_acl(
            file: Path | int, key: str, *, follow_symlinks: bool = True,
        ) -> bytes:
            state = (
                os.fstat(file) if isinstance(file, int)
                else file.stat(follow_symlinks=follow_symlinks)
            )
            try:
                return attributes[state.st_ino, key]
            except KeyError:
                raise OSError(errno.ENODATA, "No access list") from None

        def write_acl(file: int, key: str, value: bytes) -> None:
            attributes[os.fstat(file).st_ino, key] = value

        monkeypatch.setattr(os, "getxattr", read_acl)
        monkeypatch.setattr(os, "setxattr", write_acl)
    with closing(_recorder(root, resume=True)) as rec:
        rec.consolidate()
    assert os.getxattr(info, name) == acl
    assert not list(root.rglob("*.png"))


def test_consolidation_rejects_silent_mode_change(tmp_path: Path) -> None:
    root = _saved_root(tmp_path)
    original = _png_contents(root)
    info = root / "meta/info.json"
    before = info.read_bytes()
    info.chmod(0o2640)
    assert info.stat().st_mode & 0o7777 == 0o2640
    chmod = os.fchmod

    def drop_group_id(fd: int, mode: int) -> None:
        chmod(fd, mode & ~0o2000)

    with (
        closing(_recorder(root, resume=True)) as rec,
        patch("os.fchmod", drop_group_id),
        pytest.raises(OSError, match=r"info\.json"),
    ):
        rec.consolidate()
    assert info.read_bytes() == before
    assert info.stat().st_mode & 0o7777 == 0o2640
    assert _png_contents(root) == original


def test_consolidation_without_acl_support(tmp_path: Path) -> None:
    root = _saved_root(tmp_path)
    info = root / "meta/info.json"
    info.chmod(0o600)
    unsupported = OSError(errno.ENOTSUP, "Operation not supported")
    with (
        closing(_recorder(root, resume=True)) as rec,
        patch("os.listxattr", side_effect=unsupported),
        patch("os.getxattr", side_effect=unsupported),
    ):
        rec.consolidate()
    assert info.stat().st_mode & 0o7777 == 0o600
    assert not list(root.rglob("*.png"))


def test_consolidation_interrupted_after_replace(tmp_path: Path) -> None:
    root = _saved_root(tmp_path)
    info = root / "meta/info.json"
    original = _png_contents(root)
    replace = os.replace

    def interrupt(source: Path, target: Path) -> None:
        replace(source, target)
        if target == info:
            raise KeyboardInterrupt

    with closing(_recorder(root, resume=True)) as rec:
        with patch("os.replace", interrupt), pytest.raises(KeyboardInterrupt):
            rec.consolidate()
        assert _png_contents(root) == original
        rec.consolidate()
    assert not list(root.rglob("*.png"))


@pytest.mark.parametrize("damaged", [False, True])
def test_finish_resumed_replay_together(
    tmp_path: Path, damaged: bool,
) -> None:
    root = _saved_root(tmp_path, 3)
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
        with patch("os.fsync", record):
            rec.finish_replay_resume()
        assert not list(root.rglob("*.png"))
        assert flushes.count(history) == 1
        assert all(path in flushes for path in tables)
        assert len(list(root.rglob("*.mp4"))) == 6
        _record_frames(rec)
        assert rec.save_streamed_replay_episode()
        rec.wait_for_pending_replay_encodes()
        assert not list(root.rglob("*.png"))
        rec.consolidate()
    assert len(list(root.rglob("*.mp4"))) == 8


@pytest.mark.parametrize(
    "event", ["quiet", "changed", "mount", "unavailable", "alias"],
)
def test_replay_reuses_only_watched_media(
    tmp_path: Path, event: str,
) -> None:
    root = _saved_root(tmp_path)
    watchers = [Mock()]
    if event == "unavailable":
        watchers.append(Mock())
        for watcher in watchers:
            watcher.add_watch.side_effect = OSError(28, "No watches available")
    watchers[0].read.return_value = []
    with (
        patch(
            "simscale.utils.recorders._local_replay_mount", return_value=True,
        ),
        patch("select.poll") as poll,
        patch("inotify_simple.INotify", side_effect=watchers),
        closing(_recorder(root, resume=True)) as rec,
    ):
        monitor = poll.return_value
        monitor.poll.return_value = []
        rec.encode_replay_episode_and_cleanup(0)
        if event == "quiet":
            flags = import_module("inotify_simple").flags
            required = (
                flags.DELETE | flags.DELETE_SELF | flags.ATTRIB
                | flags.MOVED_FROM | flags.MOVED_TO | flags.MOVE_SELF
            )
            folders = {
                call.args[0] for call in watchers[0].add_watch.call_args_list
                if call.args[1] & required == required
            }
            assert {root, (root / FRONT_VIDEO).parent} <= folders
            assert monitor.register.call_args.args[1] & select.POLLPRI
            _check_next_cleanup(root, rec, reuse=True)
        else:
            _record_frames(rec)
            assert rec.save_episode()
            rec.wait_for_pending_saves()
            original = _png_contents(root)
            if event == "alias":
                target = (root / REAR_VIDEO).with_name("episode_000001.mp4")
                lstat = Path.lstat

                def shared(path: Path) -> os.stat_result:
                    saved = lstat(path)
                    if path == target:
                        return lstat(root / FRONT_VIDEO)
                    return saved

                with (
                    patch.object(Path, "lstat", shared),
                    pytest.raises(ValueError, match="shares a file"),
                ):
                    rec.encode_replay_episode_and_cleanup(1)
                assert _png_contents(root) == original
            else:
                (root / FRONT_VIDEO).unlink()
            if event == "mount":
                monitor.poll.return_value = [(1, select.POLLPRI)]
            elif event == "changed":
                watchers[0].read.return_value = [Mock()]
            if event != "alias":
                with pytest.raises(ValueError, match="episode_000000"):
                    rec.encode_replay_episode_and_cleanup(1)
                assert _png_contents(root) == original
    for watcher in watchers:
        watcher.close.assert_called_once()


def _check_next_cleanup(
    root: Path, rec: Recorder, *, reuse: bool,
) -> None:
    _record_frames(rec)
    assert rec.save_episode()
    rec.wait_for_pending_saves()
    lstat = Path.lstat

    seen: list[Path] = []

    def inspect(path: Path) -> os.stat_result:
        seen.append(path)
        return lstat(path)

    with patch.object(Path, "lstat", inspect):
        rec.encode_replay_episode_and_cleanup(1)
    assert (root / FRONT_VIDEO not in seen) == reuse
    assert not list(root.rglob("*.png"))


@pytest.mark.parametrize("missing_folder", [True, False])
def test_replay_recovers_after_watch_failure(
    tmp_path: Path, missing_folder: bool,
) -> None:
    root = _saved_root(tmp_path)
    failed, ready = Mock(), Mock()
    failed.read.return_value = ready.read.return_value = []

    def add_watch(path: Path, _mask: int) -> int:
        if missing_folder and path == (root / FRONT_VIDEO).parent:
            raise FileNotFoundError(path)
        return 1

    failed.add_watch.side_effect = add_watch
    with (
        patch(
            "simscale.utils.recorders._local_replay_mount", return_value=True,
        ),
        patch("select.poll", return_value=Mock(poll=Mock(return_value=[]))),
        patch("inotify_simple.INotify", side_effect=[failed, ready]),
        closing(_recorder(root, resume=True)) as rec,
    ):
        if missing_folder:
            rec.encode_replay_episode_and_cleanup(0)
        else:
            occupied = root / "data/chunk-000/episode_000001.parquet"
            occupied.touch()
            with pytest.raises(ValueError, match="episode_000001"):
                rec.encode_replay_episode_and_cleanup(0)
            occupied.unlink()
        failed.close.assert_called_once()
        rec.encode_replay_episode_and_cleanup(0)
        _check_next_cleanup(root, rec, reuse=True)
    ready.close.assert_called_once()


def test_native_replay_media_checks(tmp_path: Path) -> None:
    root = _saved_root(tmp_path)
    for video in (FRONT_VIDEO, REAR_VIDEO):
        (root / video).parent.mkdir(parents=True, exist_ok=True)
    native = import_module("inotify_simple")
    device = root.stat().st_dev
    number = f"{os.major(device)}:{os.minor(device)}".encode()
    supported = {b"ext2", b"ext3", b"ext4", b"xfs", b"tmpfs"}
    try:
        local = any(
            line.split()[2] == number
            and line.split(b" - ", 1)[1].split()[0] in supported
            for line in Path("/proc/self/mountinfo").read_bytes().splitlines()
        )
        if local:
            with native.INotify() as probe:
                for path in (root, *root.glob("data/*"), root / "data"):
                    probe.add_watch(path, native.flags.DELETE)
                for key in (FRONT_VIDEO, REAR_VIDEO):
                    for parent in (root / key).parents:
                        if parent == root:
                            break
                        probe.add_watch(parent, native.flags.DELETE)
    except OSError:
        local = False
    with (
        patch("select.poll", return_value=Mock(poll=Mock(return_value=[]))),
        closing(_recorder(root, resume=True)) as rec,
    ):
        rec.encode_replay_episode_and_cleanup(0)
        _check_next_cleanup(root, rec, reuse=local)
        (root / FRONT_VIDEO).unlink()
        with pytest.raises(ValueError, match="episode_000000"):
            rec.encode_replay_episode_and_cleanup(1)
