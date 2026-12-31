import gc
import json
import os
import runpy
import sys
import weakref
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import closing
from importlib import import_module
from multiprocessing import get_context
from pathlib import Path
from threading import Event, Thread
from unittest.mock import Mock, patch

import numpy as np
import pytest
import torch
from isaaclab.envs.mdp.recorders import ActionStateRecorderManagerCfg
from isaaclab.managers import DatasetExportMode
from isaaclab.utils.datasets import EpisodeData

from simscale.datasets.metadata import (
    copy_source_metadata,
    quarantine_state_suffix,
    validate_paired_actions,
)
from simscale.utils.frame_buffer import DiskFrameBuffer
from simscale.utils.recorders import (
    LeRobotRecorderManager,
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


def test_paired_resume_after_flush_error(tmp_path: Path) -> None:
    root = tmp_path / "job"
    meta = root / "lerobot_mimic_job/meta"
    meta.mkdir(parents=True)
    (meta / ".pending-flush").touch()
    (meta / "info.json").write_text('{"total_episodes":0}')
    flag = root / ".generation_complete"
    flag.write_text("complete")
    state = root / "mimic_state_job.hdf5"
    with closing(_open(state)) as writer:
        episode = _episode(7, processed_actions=torch.tensor([7]),
                           initial_state={"x": torch.zeros(1)})
        writer.write_episode(episode, StreamWriteMode.LAST)
    before = state.read_bytes()
    source = tmp_path / "source.hdf5"
    with h5py.File(source, "w") as file:
        for key in ("eef_pose", "object_pose", "target_eef_pose",
                    "subtask_term_signals"):
            file[f"data/demo_0/obs/datagen_info/{key}"] = [1]
    script = Path(__file__).parents[1] / "scripts/mimic/generate_dataset.py"
    args = [str(script), "--seed", "42", "--device", "cpu", "--asset", "pot=.",
            "--resume", "--save_lerobot", "--task", "PutPotOnCooktop-Mimic-v0",
            "--input_file", str(source), "--output_root", str(root)]
    stubs = {name: Mock() for name in (
        "simscale.envs.tasks", "simscale.envs.mimic",
        "simscale.utils.task_creation", "isaaclab_mimic.datagen.generation",
    )}
    with (
        patch.object(sys, "argv", args), patch.dict(sys.modules, stubs),
        patch("simscale.envs.launcher.launch_app"),
        pytest.raises(ValueError, match=r"meta/\.pending-flush"),
    ):
        runpy.run_path(str(script))["main"]()
    assert flag.read_text() == "complete"
    assert state.read_bytes() == before


def _exit_before_first_episode(path: Path, source: Path) -> None:
    with h5py.File(path, "w") as file:
        data = file.create_group("data")
        data.attrs["total"] = 0
        copy_source_metadata(source, data, asset_paths={"pot": "pots/example"})
        os._exit(86)


def test_resume_after_exit_before_first_episode(path: Path) -> None:
    source = path.with_name("source.hdf5")
    with h5py.File(source, "w") as file:
        file.create_group("data").attrs["scene"] = "example"

    writer = get_context("spawn").Process(
        target=_exit_before_first_episode, args=(path, source)
    )
    writer.start()
    writer.join(60)
    if writer.is_alive():
        writer.kill()
        writer.join()
        pytest.fail("Recorder initialization timed out")
    assert writer.exitcode == 86

    with h5py.File(path, "r") as file:
        data = file["data"]
        assert data.attrs["scene"] == "example"
        assert json.loads(data.attrs["ASSETS_INSTANCE_PATHS"]) == {
            "pot": "pots/example"
        }
        assert data.attrs["total"] == 0
    with closing(_open(path, resume=True)) as resumed:
        assert resumed.demo_count == 0
        episode = _episode(
            7,
            processed_actions=torch.tensor([7]),
            initial_state={"x": torch.zeros(1)},
        )
        resumed.write_episode(episode, StreamWriteMode.LAST)
    with closing(_open(path, resume=True)) as reopened:
        assert reopened.demo_count == 1
    with h5py.File(path, "r") as file:
        assert file["data/demo_0/actions"][:].tolist() == [7]
        assert file["data"].attrs["total"] == 1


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


@pytest.mark.parametrize("stop_after", [1, 2, 3])
def test_interrupted_quarantine_resumes(path: Path, stop_after: int) -> None:
    with h5py.File(path, "w") as file:
        data = file.create_group("data")
        for i in range(4):
            demo = data.create_group(f"demo_{i}")
            demo["actions"] = [i, i]
            demo.attrs["num_samples"] = 2
        data.attrs["total"] = 8
        old = "_resume_quarantine/demo_3.state_only"
        file[old] = [99]
    original = path.read_bytes()
    move = h5py.File.move

    def interrupt(file: object, source: str, target: str) -> None:
        nonlocal stop_after
        move(file, source, target)
        stop_after -= 1
        if stop_after == 0:
            raise InterruptedError("stopped during quarantine")

    with (
        patch.object(h5py.File, "move", interrupt),
        pytest.raises(InterruptedError, match="during quarantine"),
    ):
        quarantine_state_suffix(path, 1)

    assert path.read_bytes() == original
    assert list(path.parent.iterdir()) == [path]
    quarantine_state_suffix(path, 1)
    quarantine_state_suffix(path, 1)
    with h5py.File(path, "r") as file:
        assert list(file["data"]) == ["demo_0"]
        assert file["data/demo_0/actions"][:].tolist() == [0, 0]
        assert file["data"].attrs["total"] == 2
        assert file[old][:].tolist() == [99]
        archived = file["_resume_quarantine"]
        assert archived["demo_1.state_only/actions"][:].tolist() == [1, 1]
        assert archived["demo_2.state_only/actions"][:].tolist() == [2, 2]
        assert archived["demo_3.state_only.1/actions"][:].tolist() == [3, 3]


def test_duplicate_create_preserves_active_stream(path: Path) -> None:
    with closing(_open(path, resume=True)) as handler:
        flushed = Event()
        flush = handler.flush

        def signal_flush() -> None:
            flush()
            flushed.set()

        with patch.object(handler, "flush", signal_flush):
            handler.write_episode(_episode(1), StreamWriteMode.APPEND)
            assert flushed.wait(10)
        with pytest.raises(RuntimeError, match="already in use"):
            handler.create(str(path))
        handler.write_episode(_episode(2), StreamWriteMode.LAST)

    with h5py.File(path, "r") as file:
        assert file["data"].attrs["total"] == 2
        assert file["data/demo_0/actions"][:].tolist() == [1, 2]
        assert "_resume_quarantine" not in file


def test_duplicate_create_leaves_other_file_untouched(path: Path) -> None:
    with closing(_open(path)) as writer:
        writer.write_episode(_episode(1), StreamWriteMode.APPEND)
    original = path.read_bytes()

    with (
        closing(_open(path.with_name("active.hdf5"), resume=True)) as handler,
        pytest.raises(RuntimeError, match="already in use"),
    ):
        handler.create(str(path))

    assert path.read_bytes() == original


def test_interrupted_stream_repair_keeps_original(
    path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with closing(_open(path)) as handler:
        handler.write_episode(_episode(1), StreamWriteMode.APPEND)
    original = path.read_bytes()
    move = h5py.File.move

    def interrupt(file: object, source: str, target: str) -> None:
        move(file, source, target)
        raise InterruptedError("stopped during stream repair")

    with (
        closing(StreamingHDF5DatasetFileHandler(resume=True)) as resumed,
        patch.object(h5py.File, "move", interrupt),
        pytest.raises(InterruptedError, match="during stream repair"),
    ):
        resumed.create(str(path))

    assert path.read_bytes() == original
    with closing(_open(path, resume=True)) as resumed:
        assert resumed.demo_count == 0
    output = capsys.readouterr().out
    assert "_resume_quarantine/demo_0.interrupted" in output
    assert "Repaired total sample count" not in output
    with h5py.File(path, "r") as file:
        archived = file["_resume_quarantine/demo_0.interrupted"]
        assert archived["actions"][:].tolist() == [1]


@pytest.mark.parametrize(
    "stale_total",
    [0, 1.5, "unknown", [], [1], [1, 2], True, 1.0, np.uint8(1)],
)
def test_resume_repairs_only_stale_total(
    path: Path,
    capsys: pytest.CaptureFixture[str],
    stale_total: object,
) -> None:
    with closing(_open(path)) as handler:
        episode = _episode(
            7,
            processed_actions=torch.tensor([7]),
            initial_state={"x": torch.zeros(1)},
        )
        handler.write_episode(episode, StreamWriteMode.LAST)
    with h5py.File(path, "r+") as file:
        file["data"].attrs["total"] = stale_total
    original = path.read_bytes()
    with (
        closing(StreamingHDF5DatasetFileHandler(resume=True)) as resumed,
        patch.object(os, "replace", side_effect=OSError("publish failed")),
        pytest.raises(OSError, match="publish failed"),
    ):
        resumed.create(str(path))
    assert path.read_bytes() == original
    assert list(path.parent.iterdir()) == [path]
    with closing(_open(path, resume=True)) as resumed:
        assert resumed.demo_count == 1
    assert "Repaired total sample count to 1" in capsys.readouterr().out
    with h5py.File(path, "r") as file:
        total = file["data"].attrs["total"]
        assert total.shape == () and total.dtype == np.int64
        assert total == 1
        assert "_resume_quarantine" not in file
    inode = path.stat().st_ino
    with closing(_open(path, resume=True)) as resumed:
        assert resumed.demo_count == 1
    assert path.stat().st_ino == inode


@pytest.mark.parametrize("dtype", ["<i8", ">i8"])
def test_resume_preserves_valid_total(path: Path, dtype: str) -> None:
    with h5py.File(path, "w") as file:
        file.create_group("data").attrs.create("total", 0, dtype=dtype)
    inode = path.stat().st_ino
    with closing(_open(path, resume=True)) as resumed:
        assert resumed.demo_count == 0
    assert path.stat().st_ino == inode


@pytest.mark.parametrize("stored", [np.uint8(255), [255], [255, 1]])
def test_resume_appends_after_quarantine(path: Path, stored: object) -> None:
    def episode(*steps: int) -> EpisodeData:
        return _episode(
            *steps,
            processed_actions=torch.tensor(steps),
            initial_state={"x": torch.zeros(1)},
        )

    with closing(_open(path)) as writer:
        writer.write_episode(episode(*range(255)), StreamWriteMode.LAST)
        writer.write_episode(episode(9), StreamWriteMode.LAST)
    with h5py.File(path, "r+") as file:
        file["data"].attrs["total"] = stored

    quarantine_state_suffix(path, 1)
    with h5py.File(path, "r") as file:
        total = file["data"].attrs["total"]
        assert total.shape == () and total.dtype == np.int64
        assert total == 255
    with closing(_open(path, resume=True)) as writer:
        writer.write_episode(episode(7), StreamWriteMode.LAST)
    with h5py.File(path, "r") as file:
        assert file["data"].attrs["total"] == 256
        assert file["data/demo_1/actions"][:].tolist() == [7]
        archived = file["_resume_quarantine/demo_1.state_only"]
        assert archived["actions"][:].tolist() == [9]


def test_quarantine_ignores_abandoned_copy(tmp_path: Path) -> None:
    path = tmp_path / ("x" * 245 + ".hdf5")
    with h5py.File(path, "w") as file:
        file.create_group("data/demo_0")["actions"] = [7]
    abandoned = tmp_path / ".simscale-resume-abandoned.tmp"
    abandoned.write_bytes(b"partial copy")
    quarantine_state_suffix(path, 0)
    assert abandoned.read_bytes() == b"partial copy"
    with h5py.File(path, "r") as file:
        archived = file["_resume_quarantine/demo_0.state_only"]
        assert archived["actions"][:].tolist() == [7]
        assert file["data"].attrs["total"] == 0


def test_quarantine_rejects_gaps(path: Path) -> None:
    with h5py.File(path, "w") as file:
        file.create_group("data/demo_1")
    with pytest.raises(ValueError, match="contiguous"):
        quarantine_state_suffix(path, 0)
    with h5py.File(path, "r") as file:
        assert "_resume_quarantine" not in file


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


def test_interrupted_wait_prevents_duplicate_save(path: Path) -> None:
    with closing(_open(path)) as handler:
        handler.write_episode(_episode(9), StreamWriteMode.LAST)
        error = TimeoutError("wait interrupted")
        with (
            patch.object(Future, "result", side_effect=error),
            patch.object(Future, "exception", side_effect=error),
            pytest.raises(TimeoutError, match="wait interrupted"),
        ):
            handler.write_episode(_episode(1), StreamWriteMode.LAST)
        with pytest.raises(RuntimeError, match="interrupted"):
            handler.write_episode(_episode(1), StreamWriteMode.LAST)

    with h5py.File(path, "r") as file:
        assert list(file["data"]) == ["demo_0", "demo_1"]
        assert file["data/demo_0/actions"][:].tolist() == [9]
        assert file["data/demo_1/actions"][:].tolist() == [1]


def test_worker_timeout_allows_retry_after_rollback(path: Path) -> None:
    with closing(_open(path)) as handler:
        errors = [TimeoutError("flush timed out"), None]
        with (
            patch.object(handler, "flush", side_effect=errors),
            pytest.raises(TimeoutError, match="flush timed out"),
        ):
            handler.write_episode(_episode(1), StreamWriteMode.LAST)
        handler.write_episode(_episode(1), StreamWriteMode.LAST)
        assert handler.demo_count == 1


@pytest.mark.parametrize("failure", ["wait", "committed", "empty", "error"])
def test_failed_pair_stops_other_environments(
    tmp_path: Path, failure: str
) -> None:
    def interrupt_wait(future: Future[None]) -> None:
        future.result()
        raise TimeoutError("wait interrupted")

    cfg = ActionStateRecorderManagerCfg()
    cfg.dataset_export_dir_path = str(tmp_path)
    cfg.dataset_export_mode = DatasetExportMode.EXPORT_SUCCEEDED_ONLY
    env = Mock(num_envs=2)
    env.cfg = Mock(seed=42, env_name="test", _mode="mimicgen")
    interrupted = failure in {"wait", "committed"}
    env.cfg._mimic_total_episode_target = 1 if interrupted else 2
    env.lerobot_recorder.episode_count = 0
    env.lerobot_recorder.save_episode.side_effect = [False, True]
    with closing(ManualControlRecorderManager(cfg, env)) as manager:
        for i in range(2):
            episode = manager.get_episode(i)
            episode.data = {"actions": torch.tensor([100 * (i + 1)])}
            episode.success = True
        if failure == "committed":
            error = TimeoutError("interrupted after HDF5 commit")
            clear = patch.object(
                manager, "_clear_episode_cache", side_effect=error
            )
            with clear, pytest.raises(TimeoutError, match="after HDF5"):
                manager.export_episodes([0])
        elif interrupted:
            with (
                patch.object(Future, "exception", interrupt_wait),
                pytest.raises(TimeoutError, match="interrupted"),
            ):
                manager.export_episodes([0])
        elif failure == "error":
            env.lerobot_recorder.save_episode.side_effect = OSError("full")
            with pytest.raises(OSError, match="full"):
                manager.export_episodes()
        else:
            with pytest.raises(RuntimeError, match=r"LeRobot.*env 0"):
                manager.export_episodes()
        with pytest.raises(RuntimeError, match=r"interrupted|LeRobot"):
            manager.export_episodes([1])
        if interrupted:
            env.lerobot_recorder.save_episode.assert_not_called()
        else:
            env.lerobot_recorder.save_episode.assert_called_once_with(
                env_id=0, encode_videos=False
            )
    with h5py.File(tmp_path / "dataset.hdf5", "r") as file:
        assert list(file["data"]) == ["demo_0"]
        assert file["data/demo_0/actions"][:].tolist() == [100]


def _set_mock_lerobot_paths(dataset: Mock) -> None:
    def data_path(index: int) -> Path:
        return Path(f"data/chunk/episode_{index:06d}.parquet")
    dataset.flush_failed = False
    dataset.features = {"action": {"shape": (14,)}}
    dataset.meta = Mock(chunks_size=1000, camera_keys=[], video_keys=[])
    dataset.meta.get_data_file_path.side_effect = data_path


@pytest.mark.parametrize("mode", ["sync", "async", "interrupted", "next"])
def test_lerobot_failure_blocks_later_frames(
    tmp_path: Path, mode: str
) -> None:
    release = Event()

    def fail_save(**_kwargs: object) -> None:
        if not release.wait(timeout=10):
            raise TimeoutError("missing second submission")
        raise OSError("frame write failed")

    factory = "lerobot.common.datasets.lerobot_dataset.LeRobotDataset.create"
    with patch(factory) as create:
        recorder = LeRobotRecorderManager(
            repo_id="local/test",
            root=str(tmp_path / "robot"),
            async_save=mode != "sync",
            max_pending_saves=2 if mode == "async" else 1,
        )
    dataset = create.return_value
    _set_mock_lerobot_paths(dataset)
    dataset.save_episode.side_effect = fail_save
    recorder.start_recording()
    recorder.record_frame({}, torch.arange(28).reshape(2, 14))
    if mode != "sync":
        try:
            assert recorder.save_episode(env_id=0)
            if mode == "interrupted":
                error = TimeoutError("wait interrupted")
                with (
                    patch.object(Future, "result", side_effect=error),
                    patch.object(Future, "exception", side_effect=error),
                    pytest.raises(TimeoutError, match="interrupted"),
                ):
                    recorder.save_episode(env_id=1)
            elif mode == "next":
                release.set()
                with pytest.raises(OSError, match="frame write failed"):
                    recorder.save_episode(env_id=1)
            else:
                assert recorder.save_episode(env_id=1)
        finally:
            release.set()
        if mode == "next":
            with pytest.raises(RuntimeError, match="frame write failed"):
                recorder.consolidate()
            recorder.close()
        else:
            with pytest.raises(OSError, match="frame write failed"):
                recorder.close()
    else:
        release.set()
        with pytest.raises(OSError, match="frame write failed"):
            recorder.save_episode(env_id=0)
        with pytest.raises(RuntimeError, match="frame write failed"):
            recorder.save_episode(env_id=1)
        recorder.close()
    dataset.add_frame.assert_called_once()
    dataset.stop_image_writer.assert_called_once()


@pytest.mark.parametrize(
    "mode", ["complete", "missing", "empty", "truncated", "replay"]
)
def test_only_complete_pngs_allow_metadata(tmp_path: Path, mode: str) -> None:
    def fail_save(path: str) -> None:
        if mode == "empty":
            Path(path).touch()
        elif mode != "missing":
            Path(path).write_bytes(b"\x89PNG\r\n\x1a\n\0\0\0\rIHDR")
        raise OSError("no space")

    root = tmp_path / "robot"
    robot = Mock(camera_names=["front"])
    robot.camera_lerobot_key.return_value = "front"
    recorder = LeRobotRecorderManager(
        repo_id="local/test",
        root=str(root),
        base_width=16,
        base_height=16,
        robot_spec=robot,
    )
    recorder.start_recording()
    row = torch.arange(14, dtype=torch.float32).unsqueeze(0)
    obs = {"front_camera_rgb": torch.zeros((1, 16, 16, 3), dtype=torch.uint8)}
    obs.update(left_arm_joint_pos=row[:, :7], right_arm_joint_pos=row[:, 7:])
    recorder.record_frame(obs, row)
    if mode == "complete":
        with closing(recorder):
            assert recorder.save_episode()
        assert (root / "meta/episodes.jsonl").is_file()
        assert len(list(root.rglob("*.parquet"))) == 1
        return
    with (
        patch("PIL.Image.Image.save", side_effect=fail_save),
        pytest.raises(OSError, match="png"),
        closing(recorder),
    ):
        if mode == "replay":
            recorder.save_streamed_replay_episode()
        else:
            assert recorder.save_episode()
    assert not (root / "meta/episodes.jsonl").exists()
    assert not list(root.rglob("*.parquet"))


def test_trimmed_episode_reports_why(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    factory = "lerobot.common.datasets.lerobot_dataset.LeRobotDataset.create"
    with patch(factory):
        recorder = LeRobotRecorderManager(
            repo_id="local/test",
            root=str(tmp_path / "robot"),
            discard_last_n_frames=1,
        )
    with closing(recorder):
        recorder.start_recording()
        recorder.record_frame({}, torch.zeros((1, 14)))
        assert not recorder.save_episode()
        assert "discard_last_n_frames" in capsys.readouterr().out


def test_streamed_manager_retries_finalization_once(tmp_path: Path) -> None:
    cfg = ActionStateRecorderManagerCfg()
    cfg.dataset_export_dir_path = str(tmp_path)
    env = Mock(num_envs=1)
    env.cfg = Mock(seed=42, env_name="test", _resume_hdf5_recording=False)
    env.action_manager.action = torch.tensor([7])
    env.obs_buf = {"policy": torch.tensor([7])}
    with closing(StreamingRecorderManager(cfg, env)) as manager:
        manager.flush_steps = 1
        errors = [None, OSError("flush failed"), None]
        handler = StreamingHDF5DatasetFileHandler
        with patch.object(handler, "flush", side_effect=errors):
            manager.record_pre_step()
            manager.get_episode(0).success = True
            with pytest.raises(OSError, match="flush failed"):
                manager.export_episodes()
        assert manager.exported_successful_episode_count == 0
        manager.export_episodes()
        assert manager.exported_successful_episode_count == 1
    with h5py.File(tmp_path / "dataset.hdf5", "r") as file:
        assert list(file["data"]) == ["demo_0"]
        assert file["data/demo_0/actions"][:].tolist() == [7]


@pytest.mark.parametrize("mode", ["state", "manual", "stream"])
def test_interrupted_export_does_not_repeat_rows(
    tmp_path: Path, mode: str
) -> None:
    handler = StreamingHDF5DatasetFileHandler
    write = Mock(wraps=handler.write_episode)

    def interrupt(*args: object, **kwargs: object) -> None:
        write(*args, **kwargs)
        raise TimeoutError("interrupted after write")

    cfg = ActionStateRecorderManagerCfg()
    cfg.dataset_export_dir_path = str(tmp_path)
    env = Mock(num_envs=1, lerobot_recorder=None)
    env.cfg = Mock(seed=42, env_name="test", _mode=mode)
    if mode == "manual":
        env.cfg.datagen_config = None
        env._recording_active = True
    env.action_manager.action = torch.tensor([7])
    env.obs_buf = {"policy": torch.tensor([7])}
    if mode == "state":
        cfg.dataset_export_mode = DatasetExportMode.EXPORT_SUCCEEDED_ONLY
        env.cfg._mode = "mimicgen"
        env.cfg._mimic_total_episode_target = 2
    cls = (
        StreamingRecorderManager
        if mode == "stream"
        else ManualControlRecorderManager
    )
    with closing(cls(cfg, env)) as manager:
        manager.flush_steps = 1
        manager.get_episode(0).success = True
        with (
            patch.object(handler, "write_episode", interrupt),
            pytest.raises(TimeoutError, match="after write"),
        ):
            manager.record_pre_step()
            manager.export_episodes()
        if mode == "stream":
            manager.reset()
            env.action_manager.action = torch.tensor([8])
            manager.record_pre_step()
            manager.get_episode(0).success = True
        manager.export_episodes()
        assert manager.exported_successful_episode_count == 1
    with h5py.File(tmp_path / "dataset.hdf5", "r") as file:
        assert list(file["data"]) == ["demo_0"]
        expected = [8] if mode == "stream" else [7]
        assert file["data/demo_0/actions"][:].tolist() == expected
        assert file["data"].attrs["total"] == 1


@pytest.mark.parametrize("disk", [False, True])
@pytest.mark.parametrize(
    "rollback", [False, True], ids=["rejected", "rollback"]
)
def test_reset_discards_only_selected_frames(
    tmp_path: Path, disk: bool, rollback: bool
) -> None:
    cfg = ActionStateRecorderManagerCfg()
    cfg.dataset_export_dir_path = str(tmp_path)
    cfg.dataset_export_mode = DatasetExportMode.EXPORT_SUCCEEDED_ONLY
    env = Mock(num_envs=2)
    env.cfg = Mock(seed=42, env_name="test", _mode="mimicgen")
    env.cfg._mimic_total_episode_target = 2
    factory = "lerobot.common.datasets.lerobot_dataset.LeRobotDataset.create"
    with patch(factory) as create:
        recorder = LeRobotRecorderManager(
            repo_id="local/test",
            root=str(tmp_path / "robot"),
            async_save=False,
        )
    create.return_value.image_writer = None
    _set_mock_lerobot_paths(create.return_value)
    env.lerobot_recorder = recorder
    with (
        closing(recorder),
        closing(ManualControlRecorderManager(cfg, env)) as manager,
    ):
        if disk:
            recorder.enable_disk_buffering()
        recorder.start_recording()
        for i, value in enumerate([7, 9]):
            episode = manager.get_episode(i)
            episode.success = True
            episode.data = {"actions": torch.tensor([value])}
        recorder.record_frame({}, torch.tensor([[7], [9]]).expand(2, 14))
        if rollback:
            errors = [OSError("flush failed"), None]
            with (
                patch.object(
                    StreamingHDF5DatasetFileHandler,
                    "flush",
                    side_effect=errors,
                ),
                pytest.raises(OSError, match="flush failed"),
            ):
                manager.export_episodes([0])
        manager.reset(torch.tensor([0]))
        episode = manager.get_episode(0)
        episode.success = True
        episode.data = {"actions": torch.tensor([8])}
        recorder.record_frame({}, torch.full((2, 14), 8), env_ids=[0])
        manager.export_episodes()
    calls = create.return_value.add_frame.call_args_list
    assert [call.args[0]["action"][0] for call in calls] == [8, 9]
    with h5py.File(tmp_path / "dataset.hdf5", "r") as file:
        rows = [demo["actions"][:].tolist() for demo in file["data"].values()]
        assert rows == [[8], [9]]


def test_interrupted_cache_clear_blocks_state_retry(tmp_path: Path) -> None:
    cfg = ActionStateRecorderManagerCfg()
    cfg.dataset_export_dir_path = str(tmp_path)
    env = Mock(num_envs=1)
    env.cfg = Mock(seed=42, env_name="test", _resume_hdf5_recording=False)
    with closing(StreamingRecorderManager(cfg, env)) as manager:
        manager.get_episode(0).data = {"actions": torch.tensor([7])}
        error = TimeoutError("cache clear interrupted")
        with (
            patch.object(manager, "_clear_episode_cache", side_effect=error),
            pytest.raises(TimeoutError, match="cache clear"),
        ):
            manager.export_episodes()
        with pytest.raises(RuntimeError, match="interrupted"):
            manager.export_episodes()
    with h5py.File(tmp_path / "dataset.hdf5", "r") as file:
        assert list(file["data"]) == ["demo_0"]
        assert file["data/demo_0/actions"][:].tolist() == [7]


def test_reset_restarts_stream_threshold(tmp_path: Path) -> None:
    cfg = ActionStateRecorderManagerCfg()
    cfg.dataset_export_dir_path = str(tmp_path)
    env = Mock(num_envs=1)
    env.cfg = Mock(seed=42, env_name="test", _resume_hdf5_recording=False)
    env.action_manager.action = torch.tensor([7])
    env.obs_buf = {"policy": torch.tensor([7])}
    with closing(StreamingRecorderManager(cfg, env)) as manager:
        manager.flush_steps = 2
        manager.record_pre_step()
        manager.reset(slice(None))
        manager.record_pre_step()
        assert not manager.get_episode(0).is_empty()
        manager.record_pre_step()
        assert manager.get_episode(0).is_empty()


@pytest.fixture
def robot_recorder(
    tmp_path: Path,
) -> tuple[LeRobotRecorderManager, Mock]:
    factory = "lerobot.common.datasets.lerobot_dataset.LeRobotDataset.create"
    with patch(factory) as create:
        recorder = LeRobotRecorderManager(
            repo_id="local/test", root=str(tmp_path / "robot")
        )
    create.return_value.image_writer = None
    _set_mock_lerobot_paths(create.return_value)
    return recorder, create.return_value


def test_discard_after_interrupted_first_frame(
    robot_recorder: tuple[LeRobotRecorderManager, Mock],
) -> None:
    append = Mock(wraps=DiskFrameBuffer.append)

    def interrupt(*args: object) -> None:
        append(*args)
        raise TimeoutError("interrupted append")

    recorder, dataset = robot_recorder
    with closing(recorder):
        recorder.enable_disk_buffering()
        recorder.start_recording()
        with (
            patch.object(DiskFrameBuffer, "append", interrupt),
            pytest.raises(TimeoutError, match="interrupted append"),
        ):
            recorder.record_frame({}, torch.full((1, 14), 7))
        recorder.discard_episode()
        recorder.record_frame({}, torch.full((1, 14), 8))
        assert recorder.save_episode()
    calls = dataset.add_frame.call_args_list
    assert [call.args[0]["action"][0] for call in calls] == [8]


def test_lerobot_thread_start_failure(
    robot_recorder: tuple[LeRobotRecorderManager, Mock],
) -> None:
    recorder, dataset = robot_recorder
    with closing(recorder):
        recorder.start_recording()
        recorder.record_frame({}, torch.full((1, 14), 7))
        with (
            patch.object(
                Thread, "start", side_effect=RuntimeError("start failed")
            ),
            pytest.raises(RuntimeError, match="start failed"),
        ):
            recorder.save_episode()
        assert recorder.episode_count == 0
        assert recorder.save_episode()
    assert recorder.episode_count == 1
    dataset.save_episode.assert_called_once()


def test_rejected_lerobot_only_export_is_not_counted(
    robot_recorder: tuple[LeRobotRecorderManager, Mock],
) -> None:
    cfg = ActionStateRecorderManagerCfg()
    cfg.dataset_export_mode = DatasetExportMode.EXPORT_NONE
    recorder, _ = robot_recorder
    env = Mock(num_envs=1, lerobot_recorder=recorder)
    env.cfg = Mock(seed=42, env_name="test", _mode="mimicgen")
    env.cfg._mimic_total_episode_target = 1
    with (
        closing(recorder),
        closing(ManualControlRecorderManager(cfg, env)) as manager,
    ):
        recorder.start_recording()
        episode = manager.get_episode(0)
        episode.success = True
        episode.data = {"actions": torch.tensor([7])}
        with pytest.raises(RuntimeError, match=r"LeRobot.*env 0"):
            manager.export_episodes()
        assert manager.exported_successful_episode_count == 0
        assert recorder.episode_count == 0


def test_interrupted_lerobot_submission_blocks_next_episode(
    robot_recorder: tuple[LeRobotRecorderManager, Mock],
) -> None:
    recorder, dataset = robot_recorder
    submit = Mock(wraps=ThreadPoolExecutor.submit)

    def interrupt(*args: object, **kwargs: object) -> None:
        submit(*args, **kwargs)
        raise TimeoutError("interrupted submission")

    with closing(recorder):
        recorder.start_recording()
        recorder.record_frame({}, torch.arange(42).reshape(3, 14))
        assert recorder.save_episode(0)
        recorder.wait_for_pending_saves()
        with (
            patch.object(ThreadPoolExecutor, "submit", interrupt),
            pytest.raises(TimeoutError, match="interrupted submission"),
        ):
            recorder.save_episode(1)
        with pytest.raises(RuntimeError, match="interrupted"):
            recorder.save_episode(2)
    assert dataset.save_episode.call_count == 2


@pytest.mark.parametrize("last", [0, 1])
def test_paired_actions_match_before_quarantine(path: Path, last: int) -> None:
    root = path.parent
    (root / "meta").mkdir()
    info = {"chunks_size": 1, "data_path": "{episode_chunk}.parquet"}
    (root / "meta/info.json").write_text(json.dumps(info))
    arrow = import_module("pyarrow")
    parquet = import_module("pyarrow.parquet")
    with h5py.File(path, "w") as file:
        for index in range(3):
            file[f"data/demo_{index}/actions"] = [[0], [index], [9]]
    for index in range(2):
        rows = [[index], [9]][: 2 - last]
        table = arrow.table({"action": rows})
        parquet.write_table(table, root / f"{index}.parquet")
    validate_paired_actions(str(path), str(root), 2, 1, last)
    wrong = arrow.table({"action": [[8], [9]][: 2 - last]})
    parquet.write_table(wrong, root / "1.parquet")
    with pytest.raises(ValueError, match="episode 1"):
        validate_paired_actions(str(path), str(root), 2, 1, last)
    with h5py.File(path, "r") as file:
        assert list(file["data"]) == ["demo_0", "demo_1", "demo_2"]


def test_retry_interrupted_stream_reset(tmp_path: Path) -> None:
    cfg = ActionStateRecorderManagerCfg()
    cfg.dataset_export_dir_path = str(tmp_path)
    env = Mock(num_envs=1)
    env.cfg = Mock(seed=42, env_name="test", _resume_hdf5_recording=False)
    env.action_manager.action = torch.tensor([7])
    env.obs_buf = {"policy": torch.tensor([7])}
    with closing(StreamingRecorderManager(cfg, env)) as manager:
        manager.flush_steps = 1
        manager.record_pre_step()
        delete = h5py.Group.__delitem__

        def interrupt(group: object, name: str) -> None:
            delete(group, name)
            raise InterruptedError("reset interrupted")

        with (
            patch.object(h5py.Group, "__delitem__", interrupt),
            pytest.raises(InterruptedError, match="reset interrupted"),
        ):
            manager.reset()
        manager.reset()
        env.action_manager.action = torch.tensor([8])
        manager.record_pre_step()
        manager.get_episode(0).success = True
        manager.export_episodes()
    with h5py.File(tmp_path / "dataset.hdf5", "r") as file:
        assert file["data/demo_0/actions"][:].tolist() == [8]
        assert file["data"].attrs["total"] == 1
