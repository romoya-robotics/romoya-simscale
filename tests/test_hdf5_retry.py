import gc
import weakref
from importlib import import_module
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
from isaaclab.utils.datasets import EpisodeData

from simscale.utils.recorders import (
    StreamingHDF5DatasetFileHandler,
    StreamWriteMode,
)

h5py = import_module("h5py")


def _episode(*steps: int) -> EpisodeData:
    episode = EpisodeData()
    values = torch.tensor(steps)
    episode.data = {"actions": values, "states": {"joints": values * 10}}
    episode.seed = 42
    episode.success = True
    return episode


@pytest.mark.parametrize("streamed", [False, True])
def test_retry_after_flush_error(tmp_path: Path, streamed: bool) -> None:
    path = tmp_path / "episodes.hdf5"
    handler = StreamingHDF5DatasetFileHandler()
    handler.create(str(path))
    flush = handler.flush
    fail_on = 2 if streamed else 1

    def fail_once() -> None:
        nonlocal fail_on
        flush()
        fail_on -= 1
        if fail_on == 0:
            raise OSError("flush failed")

    try:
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
    finally:
        handler.close()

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
def test_failed_append_blocks_finalization(
    tmp_path: Path, empty: bool
) -> None:
    path = tmp_path / "episodes.hdf5"
    handler = StreamingHDF5DatasetFileHandler()
    handler.create(str(path))
    error = OSError("append failed")
    final = EpisodeData() if empty else _episode(3)
    try:
        with patch.object(handler, "flush", side_effect=[None, error, None]):
            handler.write_episode(_episode(1), StreamWriteMode.APPEND)
            handler.write_episode(_episode(2), StreamWriteMode.APPEND)
            with pytest.raises(
                RuntimeError, match="append failed"
            ) as rejected:
                handler.write_episode(final, StreamWriteMode.LAST)
            assert rejected.value.__cause__ is error
    finally:
        with pytest.raises(OSError, match="append failed"):
            handler.close()
    handler.close()

    with h5py.File(path, "r") as file:
        assert file["data/demo_0/actions"][:].tolist() == [1]
        assert file["data"].attrs["total"] == 0


def test_retry_can_include_new_steps_and_drop_failed_fields(
    tmp_path: Path,
) -> None:
    path = tmp_path / "episodes.hdf5"
    handler = StreamingHDF5DatasetFileHandler()
    handler.create(str(path))
    try:
        handler.write_episode(_episode(1), StreamWriteMode.APPEND)
        invalid = _episode(2)
        invalid.data = {
            "actions": torch.tensor([2]),
            "states": {
                "extra": torch.tensor([4]),
                "joints": torch.tensor([[2, 3]]),
            },
        }
        with pytest.raises(TypeError, match="broadcast"):
            handler.write_episode(invalid, StreamWriteMode.LAST)
        handler.write_episode(_episode(2, 3), StreamWriteMode.LAST)
    finally:
        handler.close()

    with h5py.File(path, "r") as file:
        demo = file["data/demo_0"]
        assert list(demo["states"]) == ["joints"]
        assert demo["states/joints"][:].tolist() == [10, 20, 30]
        assert demo["actions"][:].tolist() == [1, 2, 3]
        assert demo.attrs["num_samples"] == file["data"].attrs["total"] == 3


def test_failed_rollback_prevents_retry(tmp_path: Path) -> None:
    path = tmp_path / "episodes.hdf5"
    handler = StreamingHDF5DatasetFileHandler()
    handler.create(str(path))
    errors = [OSError("write failed"), OSError("rollback failed")]
    try:
        with (
            patch.object(handler, "flush", side_effect=errors),
            pytest.raises(OSError, match="rollback failed") as failure,
        ):
            handler.write_episode(_episode(1), StreamWriteMode.LAST)
        assert failure.value.__cause__ is errors[0]

        retry = _episode(1, 2)
        reference = weakref.ref(retry)
        with pytest.raises(RuntimeError, match="rollback failed"):
            handler.write_episode(retry, StreamWriteMode.LAST)
        del retry
        gc.collect()
        assert reference() is None

    finally:
        with pytest.raises(OSError, match="rollback failed") as closed:
            handler.close()
    assert closed.value is failure.value
    handler.close()


@pytest.mark.parametrize("finish", [False, True])
def test_resume_after_failed_final_flush(tmp_path: Path, finish: bool) -> None:
    path = tmp_path / "episodes.hdf5"
    handler = StreamingHDF5DatasetFileHandler()
    handler.create(str(path))
    chunk = _episode(1)
    chunk.data = {
        "actions": torch.tensor([1]),
        "processed_actions": torch.tensor([1]),
        "initial_state": {"joints": torch.tensor([0])},
        "states": {"joints": torch.tensor([10])},
    }
    final = _episode(2)
    final.success = False
    try:
        errors = [None, OSError("flush failed"), None]
        with patch.object(handler, "flush", side_effect=errors):
            handler.write_episode(chunk, StreamWriteMode.APPEND)
            with pytest.raises(OSError, match="flush failed"):
                handler.write_episode(final, StreamWriteMode.LAST)
        if finish:
            handler.write_episode(EpisodeData(), StreamWriteMode.LAST)
            assert handler.demo_count == 1
    finally:
        handler.close()

    resumed = StreamingHDF5DatasetFileHandler(resume=True)
    try:
        resumed.create(str(path))
        assert resumed.demo_count == int(finish)
        resumed.write_episode(_episode(3), StreamWriteMode.LAST)
    finally:
        resumed.close()

    with h5py.File(path, "r") as file:
        data = file["data"]
        assert data.attrs["total"] == 1 + int(finish)
        assert data[f"demo_{int(finish)}/actions"][:].tolist() == [3]
        prior = (
            "data/demo_0"
            if finish
            else "_resume_quarantine/demo_0.interrupted"
        )
        assert file[prior]["actions"][:].tolist() == [1]


def test_empty_last_finishes_only_an_open_episode(tmp_path: Path) -> None:
    path = tmp_path / "episodes.hdf5"
    handler = StreamingHDF5DatasetFileHandler()
    handler.create(str(path))
    final = EpisodeData()
    final.success = False
    try:
        handler.write_episode(_episode(1, 2), StreamWriteMode.APPEND)
        handler.write_episode(final, StreamWriteMode.LAST)
        handler.write_episode(EpisodeData(), StreamWriteMode.LAST)
        handler.write_episode(_episode(3), StreamWriteMode.LAST)
        assert handler.demo_count == 2
    finally:
        handler.close()

    with h5py.File(path, "r") as file:
        data = file["data"]
        assert data["demo_0/actions"][:].tolist() == [1, 2]
        assert not data["demo_0"].attrs["success"]
        assert data["demo_1/actions"][:].tolist() == [3]
        assert data.attrs["total"] == 3


def test_snapshot_failure_allows_retry(tmp_path: Path) -> None:
    path = tmp_path / "episodes.hdf5"
    handler = StreamingHDF5DatasetFileHandler()
    handler.create(str(path))
    invalid = EpisodeData()
    invalid.data = {"actions": [torch.tensor([1]), torch.tensor([2, 3])]}
    try:
        with pytest.raises(RuntimeError, match="stack"):
            handler.write_episode(invalid, StreamWriteMode.APPEND)
        handler.write_episode(_episode(4), StreamWriteMode.LAST)
    finally:
        handler.close()

    with h5py.File(path, "r") as file:
        assert file["data/demo_0/actions"][:].tolist() == [4]
