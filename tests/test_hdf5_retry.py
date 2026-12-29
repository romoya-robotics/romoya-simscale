import gc
import weakref
from contextlib import closing
from importlib import import_module
from pathlib import Path
from threading import Thread
from unittest.mock import Mock, patch

import pytest
import torch
from isaaclab.envs.mdp.recorders import ActionStateRecorderManagerCfg
from isaaclab.managers import DatasetExportMode
from isaaclab.utils.datasets import EpisodeData

from simscale.utils.recorders import (
    ManualControlRecorderManager,
    StreamingHDF5DatasetFileHandler,
    StreamingRecorderManager,
    StreamWriteMode,
)

h5py = import_module("h5py")


@pytest.fixture
def path(tmp_path: Path) -> Path:
    return tmp_path / "episodes.hdf5"


def _open(path: Path, resume: bool = False) -> StreamingHDF5DatasetFileHandler:
    handler = StreamingHDF5DatasetFileHandler(resume=resume)
    handler.create(str(path))
    return handler


def _episode(*steps: int, **fields: object) -> EpisodeData:
    episode = EpisodeData()
    values = torch.tensor(steps)
    data = {"actions": values, "states": {"joints": values * 10}}
    episode.data = data | fields
    episode.seed = 42
    episode.success = True
    return episode


@pytest.mark.parametrize("streamed", [False, True])
def test_retry_after_flush_error(path: Path, streamed: bool) -> None:
    handler = _open(path)
    flush = handler.flush
    fail_on = 2 if streamed else 1

    def fail_once() -> None:
        nonlocal fail_on
        flush()
        fail_on -= 1
        if fail_on == 0:
            raise OSError("flush failed")

    with closing(handler):
        handler.write_episode(_episode(9), StreamWriteMode.LAST)
        final = _episode(1, 2)
        final.seed = 7
        final.success = False
        with patch.object(handler, "flush", fail_once):
            if streamed:
                handler.write_episode(_episode(0), StreamWriteMode.APPEND)
            with pytest.raises(OSError, match="flush failed"):
                handler.write_episode(final, StreamWriteMode.LAST)
        with h5py.File(path, "r") as file:
            data = file["data"]
            assert data.attrs["total"] == 1
            if streamed:
                previous = data["demo_1"]
                assert previous.attrs["num_samples"] == 1
                assert previous.attrs["seed"] == 42
                assert previous.attrs["success"]
            else:
                assert "demo_1" not in data
        handler.write_episode(final, StreamWriteMode.LAST)

    with h5py.File(path, "r") as file:
        data = file["data"]
        assert list(data) == ["demo_0", "demo_1"]
        assert data["demo_0/actions"][:].tolist() == [9]
        demo = data["demo_1"]
        expected = [0, 1, 2] if streamed else [1, 2]
        assert demo["actions"][:].tolist() == expected
        joints = demo["states/joints"][:].tolist()
        assert joints == [step * 10 for step in expected]
        assert demo.attrs["seed"] == 7
        assert not demo.attrs["success"]
        assert demo.attrs["num_samples"] == len(expected)
        assert data.attrs["total"] == len(expected) + 1


@pytest.mark.parametrize("empty", [False, True])
def test_failed_append_blocks_finalization(path: Path, empty: bool) -> None:
    handler = _open(path)
    error = OSError("append failed")
    final = EpisodeData() if empty else _episode(3)
    try:
        with patch.object(handler, "flush", side_effect=[None, error, None]):
            handler.write_episode(_episode(1), StreamWriteMode.APPEND)
            handler.write_episode(_episode(2), StreamWriteMode.APPEND)
            with pytest.raises(RuntimeError, match="append failed") as caught:
                handler.write_episode(final, StreamWriteMode.LAST)
            assert caught.value.__cause__ is error
    finally:
        with pytest.raises(OSError, match="append failed"):
            handler.close()
    handler.close()

    with h5py.File(path, "r") as file:
        assert file["data/demo_0/actions"][:].tolist() == [1]
        assert file["data"].attrs["total"] == 0


def test_retry_adds_steps_and_drops_failed_fields(path: Path) -> None:
    with closing(_open(path)) as handler:
        handler.write_episode(_episode(1), StreamWriteMode.APPEND)
        states = {"extra": torch.tensor([4]), "joints": torch.tensor([[2, 3]])}
        invalid = _episode(2, states=states)
        with pytest.raises(TypeError, match="broadcast"):
            handler.write_episode(invalid, StreamWriteMode.LAST)
        handler.write_episode(_episode(2, 3), StreamWriteMode.LAST)

    with h5py.File(path, "r") as file:
        demo = file["data/demo_0"]
        assert list(demo["states"]) == ["joints"]
        assert demo["states/joints"][:].tolist() == [10, 20, 30]
        assert demo["actions"][:].tolist() == [1, 2, 3]
        assert demo.attrs["num_samples"] == file["data"].attrs["total"] == 3


def test_failed_rollback_prevents_retry(path: Path) -> None:
    handler = _open(path)
    errors = [OSError("write failed"), OSError("rollback failed")]
    on_close = pytest.raises(OSError, match="rollback failed")
    with on_close as closed, closing(handler):
        with (
            patch.object(handler, "flush", side_effect=errors),
            pytest.raises(OSError, match="rollback failed") as failure,
        ):
            handler.write_episode(_episode(1), StreamWriteMode.LAST)
        assert failure.value is errors[1]
        assert failure.value.__cause__ is errors[0]
        retry = _episode(1, 2)
        reference = weakref.ref(retry)
        with pytest.raises(RuntimeError, match="rollback failed"):
            handler.write_episode(retry, StreamWriteMode.LAST)
        del retry
        gc.collect()
        assert reference() is None
    assert closed.value is errors[1]
    handler.close()


@pytest.mark.parametrize("finish", [False, True])
@pytest.mark.parametrize("fail_on", [2, 3])
def test_stream_resume(path: Path, finish: bool, fail_on: int) -> None:
    initial = {"joints": torch.tensor([0])}
    chunk = _episode(1, initial_state=initial, processed_actions=torch.ones(1))
    final = _episode(2)
    final.success = False
    with closing(_open(path)) as handler:
        errors = [None] * (fail_on - 1) + [OSError("flush failed"), None]
        with patch.object(handler, "flush", side_effect=errors):
            handler.write_episode(chunk, StreamWriteMode.APPEND)
            with pytest.raises(OSError, match="flush failed"):
                handler.write_episode(final, StreamWriteMode.LAST)
        if finish:
            handler.write_episode(EpisodeData(), StreamWriteMode.LAST)
            assert handler.demo_count == 1

    with closing(_open(path, resume=True)) as resumed:
        assert resumed.demo_count == int(finish)
        resumed.write_episode(_episode(3), StreamWriteMode.LAST)

    with h5py.File(path, "r") as file:
        data = file["data"]
        assert data.attrs["total"] == 1 + int(finish)
        assert data[f"demo_{int(finish)}/actions"][:].tolist() == [3]
        old = "_resume_quarantine/demo_0.interrupted"
        demo = file["data/demo_0" if finish else old]
        assert demo["actions"][:].tolist() == [1]


def test_empty_last_finishes_only_an_open_episode(path: Path) -> None:
    final = EpisodeData()
    final.success = False
    with closing(_open(path)) as handler:
        handler.write_episode(_episode(1, 2), StreamWriteMode.APPEND)
        handler.write_episode(final, StreamWriteMode.LAST)
        handler.write_episode(EpisodeData(), StreamWriteMode.LAST)
        handler.write_episode(_episode(3), StreamWriteMode.LAST)
        assert handler.demo_count == 2

    with h5py.File(path, "r") as file:
        data = file["data"]
        assert data["demo_0/actions"][:].tolist() == [1, 2]
        assert not data["demo_0"].attrs["success"]
        assert data["demo_1/actions"][:].tolist() == [3]
        assert data.attrs["total"] == 3


def test_snapshot_failure_allows_retry(path: Path) -> None:
    invalid = EpisodeData()
    invalid.data = {"actions": [torch.tensor([1]), torch.tensor([2, 3])]}
    with closing(_open(path)) as handler:
        with pytest.raises(RuntimeError, match="stack"):
            handler.write_episode(invalid, StreamWriteMode.APPEND)
        handler.write_episode(_episode(4), StreamWriteMode.LAST)

    with h5py.File(path, "r") as file:
        assert file["data/demo_0/actions"][:].tolist() == [4]


@pytest.mark.parametrize(
    "count,mode", [(1, "all"), (2, "all"), (1, "success"), (1, "mimicgen")]
)
def test_manager_exports_once(tmp_path: Path, count: int, mode: str) -> None:
    cfg = ActionStateRecorderManagerCfg()
    cfg.dataset_export_dir_path = str(tmp_path)
    if mode != "all":
        cfg.dataset_export_mode = DatasetExportMode.EXPORT_SUCCEEDED_ONLY
    env = Mock(num_envs=count)
    env.cfg = Mock(seed=42, env_name="test", _resume_hdf5_recording=False)
    env.action_manager.action = torch.arange(count)
    env.obs_buf = {"policy": torch.arange(count)}
    paired = mode == "mimicgen"
    cls = ManualControlRecorderManager if paired else StreamingRecorderManager
    env.cfg._mode = mode
    env.cfg._mimic_total_episode_target = count
    env.lerobot_recorder.episode_count = 0
    with closing(cls(cfg, env)) as manager:
        manager.flush_steps = 1
        manager.record_pre_step()
        streamed = count == 1 and mode == "all"
        assert manager.get_episode(0).is_empty() == streamed
        if mode != "all":
            manager.export_episodes()
        else:
            manager.reset()
        manager.record_pre_step()
        for i in range(count):
            manager.get_episode(i).success = True
        if paired:
            handler = StreamingHDF5DatasetFileHandler
            errors = [OSError("flush failed"), None]
            with (
                patch.object(handler, "flush", side_effect=errors),
                pytest.raises(OSError, match="flush failed"),
            ):
                manager.export_episodes()
            env.lerobot_recorder.save_episode.assert_not_called()
        manager.export_episodes()
        if paired:
            manager.record_pre_step()
            manager.get_episode(0).success = True
            with pytest.raises(RuntimeError, match="LeRobot"):
                manager.export_episodes()
            env.lerobot_recorder.save_episode.assert_called_once_with(
                env_id=0, encode_videos=False
            )
        assert manager.exported_successful_episode_count == count

    with h5py.File(tmp_path / "dataset.hdf5", "r") as file:
        assert file["data"].attrs["total"] == count
        rows = [d["actions"][:].tolist() for d in file["data"].values()]
        assert rows == [[i] for i in range(count)]


def test_failed_worker_start_does_not_queue_a_save(path: Path) -> None:
    with closing(_open(path)) as handler:
        error = RuntimeError("thread unavailable")
        start = patch.object(Thread, "start", side_effect=error)
        with start, pytest.raises(RuntimeError, match="thread unavailable"):
            handler.write_episode(_episode(1), StreamWriteMode.LAST)
        handler.write_episode(_episode(1), StreamWriteMode.LAST)
        assert handler.demo_count == 1
