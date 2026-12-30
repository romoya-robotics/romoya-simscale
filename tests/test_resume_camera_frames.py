import json
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, nullcontext
from importlib import import_module
from pathlib import Path
from threading import Event
from unittest.mock import Mock, patch

import av
import pytest
import torch

from simscale.utils.recorders import LeRobotRecorderManager as Recorder
from simscale.utils.video_tools import (
    find_working_video_tools,
    working_video_tools_on_path,
)

REAR_KEY = "observation.images.rgb2"
REAR_VIDEO = f"videos/chunk-000/{REAR_KEY}/episode_000000.mp4"
REAR_IMAGES = f"images/{REAR_KEY}/episode_000000"
FRONT_VIDEO = "videos/chunk-000/observation.images.rgb1/episode_000000.mp4"


def _recorder(root: Path, *, resume: bool) -> Recorder:
    robot = Mock(camera_names=["rgb1", "rgb2"], camera_lerobot_key=str)
    return Recorder("local/test", str(root), robot_spec=robot, resume=resume,
                    base_width=16, base_height=12)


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


@pytest.mark.parametrize("shape", [[12, 16], [12, 16, 4], [12, 16, 3, 1],
                                   [2.0, 2, 3], [2, 2.0, 3], [2, 2, 3.0]])
def test_video_shape(tmp_path: Path, shape: list[float]) -> None:
    root = tmp_path / "recording"
    features = {REAR_KEY: {"dtype": "video", "shape": shape}}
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
    ffmpeg = find_working_video_tools() / "ffmpeg"
    args = ["-nostdin", "-v", "error", "-y", "-f", "lavfi", "-i"]
    args += ["color=s=16x12:r=30"]
    args += ["-frames:v", str(frames), "-threads", "1"]
    subprocess.run([ffmpeg, *args, path], check=True)
    if damage == "payload":
        data = bytearray(path.read_bytes())
        pos = data.index(b"IDAT")
        data[pos + 4] ^= 255
        path.write_bytes(data)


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
