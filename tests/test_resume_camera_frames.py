import json
import os
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from importlib import import_module
from pathlib import Path
from threading import Event
from unittest.mock import Mock, patch

import av
import pytest
import torch
from PIL import Image

from simscale.utils.recorders import LeRobotRecorderManager as Recorder
from simscale.utils.video_tools import find_working_video_tools as find_tools
from simscale.utils.video_tools import working_video_tools_on_path as on_path

REAR_KEY = "observation.images.rgb2"
REAR_VIDEO = f"videos/chunk-000/{REAR_KEY}/episode_000000.mp4"
REAR_FRAME = f"images/{REAR_KEY}/episode_000000/frame_000001.png"
FRONT_VIDEO = "videos/chunk-000/observation.images.rgb1/episode_000000.mp4"


def _recorder(root: Path, *, resume: bool) -> Recorder:
    robot = Mock(camera_names=["rgb1", "rgb2"], camera_lerobot_key=str)
    return Recorder("local/test", str(root), robot_spec=robot, resume=resume,
                    base_width=16, base_height=12)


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
        pixels = values.byte().view(-1, 1, 1, 1).expand(-1, 12, 16, 3)
        rec.record_frame({
            "rgb1_camera_rgb": pixels, "rgb2_camera_rgb": 255 - pixels,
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
def test_camera_shape(tmp_path: Path, shape: list[float]) -> None:
    root = tmp_path / "recording"
    for dtype in ("image", "video"):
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
    schema = {key: {"dtype": "video", "shape": (12, 16, 3)}}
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
