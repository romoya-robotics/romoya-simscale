import json
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, nullcontext
from importlib import import_module
from pathlib import Path
from threading import Event
from unittest.mock import Mock, patch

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
        "swap": "episode_index",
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

    with patch(
        "lerobot.common.datasets.lerobot_dataset.LeRobotDataset"
    ) as loader:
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


def test_resume_rejects_wrong_total_frames(tmp_path: Path) -> None:
    root = _saved_root(tmp_path)
    info_path = root / "meta/info.json"
    info = json.loads(info_path.read_text())
    info["total_frames"] = 1
    info_path.write_text(json.dumps(info))

    with pytest.raises(ValueError, match="total_frames"):
        _recorder(root, resume=True).close()
    assert len(list(root.rglob("*.png"))) == 4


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


@pytest.mark.parametrize("mixed", [False, True])
@pytest.mark.parametrize("damaged", [False, True])
def test_embedded_camera_cleanup(
    tmp_path: Path, mixed: bool, damaged: bool
) -> None:
    root = tmp_path / "recording"
    robot = Mock(camera_names=["rgb1", "rgb2"], camera_lerobot_key=str)
    features = {
        "action": {"dtype": "float32", "shape": (14,)},
        "observation.state": {"dtype": "float32", "shape": (14,)},
        REAR_KEY: {"dtype": "image", "shape": (12, 16, 3)},
        "observation.images.rgb1": {
            "dtype": "video" if mixed else "image", "shape": (12, 16, 3),
        },
    }
    with closing(Recorder(
        "local/test", str(root), robot_spec=robot, features=features,
        use_videos=mixed,
    )) as recorder:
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
        if damaged:
            replacement = tmp_path / "different.png"
            _write_media(replacement, 1, "size")
            rows[1]["bytes"] = replacement.read_bytes()
            values = import_module("pyarrow").array(rows, table[REAR_KEY].type)
            column = table.column_names.index(REAR_KEY)
            table = table.set_column(column, REAR_KEY, values)
            parquet.write_table(table, path)
            with pytest.raises(ValueError, match=r"rgb2.*frame_000001"):
                recorder.consolidate()
            assert _png_contents(root) == original
        else:
            recorder.consolidate()
            assert not list(root.rglob("*.png"))
            saved = parquet.read_table(path)[REAR_KEY].to_pylist()
            assert saved == rows


@pytest.mark.parametrize("damage", ["packet", "pts"])
def test_reported_frame_count_cannot_prove_video_is_complete(
    tmp_path: Path, damage: str,
) -> None:
    root = _saved_root(tmp_path)
    images = _png_contents(root)
    video = root / REAR_VIDEO
    with closing(_recorder(root, resume=True)) as recorder:
        _write_media(video, 2, damage)
        av = import_module("av")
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
