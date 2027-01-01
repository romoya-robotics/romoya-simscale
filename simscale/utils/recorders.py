"""HDF5 streaming recorders and the direct LeRobot v2 dataset writer."""
import enum
import ctypes
import errno
import hashlib
import copy
import json
import os
import re
import stat
import struct
import sys
import tempfile
import traceback
import h5py
from collections import deque
from collections.abc import Callable, Iterator
from fractions import Fraction
from functools import cached_property, partial
from io import BytesIO
from itertools import zip_longest
from pathlib import Path
from threading import Lock, RLock
from concurrent.futures import Future, ThreadPoolExecutor, wait
from contextlib import ExitStack, contextmanager, nullcontext
from typing import TYPE_CHECKING, BinaryIO, Mapping, Sequence

import numpy as np
import torch
import cv2
from lerobot.common.datasets.lerobot_dataset import LeRobotDatasetMetadata
from lerobot.common.datasets.video_utils import encode_video_frames
from PIL import Image

from isaaclab.utils import configclass
from isaaclab.utils.datasets import HDF5DatasetFileHandler, EpisodeData
from isaaclab.managers import RecorderManager, RecorderTerm, RecorderTermCfg, DatasetExportMode
from isaaclab.envs import ManagerBasedEnv
from isaaclab.envs.mdp.recorders.recorders_cfg import ActionStateRecorderManagerCfg

from simscale.configs.schema import RecordingCfg
from simscale.datasets.lerobot import LeRobotDataset
from simscale.datasets.metadata import PENDING_FLUSH, PENDING_TABLE_FLUSH, check_lerobot_flush, is_finalized_success
from simscale.robot.spec import get_robot
from simscale.utils.video_tools import working_video_tools_on_path
from simscale.utils.frame_buffer import DiskFrameBuffer
from simscale.utils.replay import copy_permissions

if TYPE_CHECKING:
    import pyarrow as pa


class StreamWriteMode(enum.Enum):
    """Whether an episode write appends a partial chunk or finalizes the last chunk."""
    APPEND = 0  # Append a partial record (mid-episode flush)
    LAST = 1    # Write the final record of the episode


def _copy_episode_data_for_writer(value):
    """Own compact snapshots without copying other environments' tensor storage.

    Recorded samples can be row views of shared batch snapshots. Tensor deepcopy
    copies their entire backing storage; stack the time axis once per field to
    copy only this episode's rows. The writer already accepts stacked tensors.
    """
    if isinstance(value, dict):
        return {key: _copy_episode_data_for_writer(item) for key, item in value.items()}
    if isinstance(value, list) and value and all(isinstance(item, torch.Tensor) for item in value):
        return torch.stack(value)
    if isinstance(value, torch.Tensor):
        return value.clone()
    return copy.deepcopy(value)


class StreamingHDF5DatasetFileHandler(HDF5DatasetFileHandler):
    """HDF5 file handler that appends episode data incrementally via a background writer.

    Datasets are created with an unbounded leading dimension and chunked along it, so episode
    chunks can be appended as they are recorded instead of buffering a whole episode in memory.
    """

    def __init__(self, resume: bool = False):
        """Initialize the handler with default chunking, no compression, and a background writer.

        Compression options (see the ``compression`` property):
            - "gzip": high compression ratio (50-80%), high latency (CPU-intensive).
            - "lzf": moderate compression ratio (30-50%), low latency (fast algorithm).
            - None: no compression, minimum latency but largest file size.
        """
        super().__init__()
        self._resume = resume
        self._chunks_length = 100
        self._compression = None
        self._writer = self.SingleThreadHDF5DatasetWriter(self)

    def create(self, file_path: str, env_name: str = None):
        """Create a new state dataset, or append to a valid one in resume mode."""
        if self._hdf5_file_stream is not None:
            raise RuntimeError("HDF5 dataset file stream is already in use")
        normalized_path = file_path if file_path.endswith(".hdf5") else f"{file_path}.hdf5"
        if self._resume and os.path.isfile(normalized_path):
            with h5py.File(normalized_path, "r") as dataset:
                keep_count = self._keep_count_if_repair_needed(dataset)
            if keep_count is not None:
                from simscale.datasets.metadata import QuarantineReason, quarantine_state_suffix

                quarantine_state_suffix(normalized_path, keep_count, QuarantineReason.INTERRUPTED)
            self.open(normalized_path, mode="r+")
            print(
                f"[HDF5Recorder] Resuming {normalized_path} at "
                f"demo_{self._demo_count}"
            )
            return
        super().create(file_path, env_name=env_name)

    @staticmethod
    def _keep_count_if_repair_needed(dataset: h5py.File) -> int | None:
        from simscale.datasets.metadata import sample_total_is_current

        def state_series_is_complete(group: h5py.Group, expected_length: int) -> bool:
            lengths = []
            group.visititems(
                lambda _name, item: lengths.append(int(item.shape[0]))
                if isinstance(item, h5py.Dataset) and item.shape else None
            )
            return bool(lengths) and all(length == expected_length for length in lengths)

        data = dataset["data"]
        expected_names = [f"demo_{index}" for index in range(len(data))]
        if set(data) != set(expected_names):
            raise ValueError(
                f"Cannot resume state HDF5 with non-contiguous episode names: {dataset.filename}"
            )

        total_samples = 0
        for episode_index, name in enumerate(expected_names):
            episode = data[name]
            num_samples = int(episode.attrs.get("num_samples", -1))
            actions = episode.get("actions")
            processed_actions = episode.get("processed_actions")
            incomplete = (
                num_samples <= 0
                or actions is None
                or processed_actions is None
                or int(actions.shape[0]) != num_samples
                or int(processed_actions.shape[0]) != num_samples
                or not is_finalized_success(episode)
                or "initial_state" not in episode
                or "states" not in episode
                or (
                    "states" in episode
                    and not state_series_is_complete(episode["states"], num_samples)
                )
            )
            if incomplete:
                if episode_index != len(expected_names) - 1:
                    raise ValueError(
                        f"Cannot resume state HDF5 because non-final {name} is "
                        f"incomplete: {dataset.filename}"
                    )
                return episode_index
            total_samples += num_samples

        if not sample_total_is_current(data, total_samples):
            return len(expected_names)
        return None

    class SingleThreadHDF5DatasetWriter:
        """Serializes episode writes onto a single background thread to keep HDF5 access ordered."""

        def __init__(self, file_handler: "StreamingHDF5DatasetFileHandler") -> None:
            """Initialize the writer with a single-worker executor bound to ``file_handler``.

            Args:
                file_handler (StreamingHDF5DatasetFileHandler): Owning handler whose chunking and
                    compression settings the writes use.
            """
            self.executor = ThreadPoolExecutor(max_workers=1)
            self.file_handler = file_handler
            self._started = False
            self._interrupted = False
            self._terminal_error: BaseException | None = None

        def _raise_if_failed(self) -> None:
            if self._terminal_error is not None:
                raise RuntimeError(f"HDF5 recording failed: {self._terminal_error}") from self._terminal_error

        def require_uninterrupted(self) -> None:
            if self._interrupted:
                raise RuntimeError("HDF5 save interrupted. Close and reopen the dataset before continuing.")

        def write_episode(
            self, episode: EpisodeData, write_mode: StreamWriteMode, *, on_accept: Callable[[], None] | None = None
        ) -> None:
            """Submit an episode write with an independently owned, compact data snapshot.

            Start the worker before queuing data because a failed thread start leaves its task queued.

            Args:
                episode (EpisodeData): Episode data to append.
                write_mode (StreamWriteMode): LAST blocks for the result (final chunk); APPEND
                    returns after submitting the chunk.
                on_accept: Caller-side bookkeeping after submission or successful finalization.
            """
            self._raise_if_failed()
            self.require_uninterrupted()
            episode_copy = copy.copy(episode)
            episode_copy.data = _copy_episode_data_for_writer(episode.data)
            if not self._started:
                self.executor.submit(self._raise_if_failed).result()
                self._started = True
            try:
                future = self.executor.submit(self._do_write_episode, episode_copy, write_mode)
                error = future.exception() if write_mode == StreamWriteMode.LAST else None
                if error is None and on_accept is not None:
                    on_accept()
            except BaseException:
                self._interrupted = True
                raise
            if error is not None:
                raise error

        def _do_write_episode(self, episode: EpisodeData, write_mode: StreamWriteMode) -> None:
            """Append (or create) and extend the episode's datasets, then flush to disk.

            Args:
                episode (EpisodeData): Episode data; nested dicts are written as nested groups.
                write_mode (StreamWriteMode): Append a chunk or finalize the episode.
            """
            self._raise_if_failed()
            handler = self.file_handler
            rollback = ExitStack()
            rollback.callback(handler.flush)
            committing_demo = None

            def set_attribute(group: h5py.Group, key: str, value: int | bool) -> None:
                attrs = group.attrs
                if key in attrs:
                    rollback.callback(attrs.__setitem__, key, attrs[key])
                else:
                    rollback.callback(attrs.pop, key, None)
                attrs[key] = value

            def create_dataset_helper(group: h5py.Group, key: str, value: dict | list | torch.Tensor) -> None:
                if isinstance(value, dict):
                    if key not in group:
                        rollback.callback(group.pop, key, None)
                        key_group = group.create_group(key)
                    else:
                        key_group = group[key]
                    for sub_key, sub_value in value.items():
                        create_dataset_helper(key_group, sub_key, sub_value)
                else:
                    if isinstance(value, list):
                        data = torch.stack(value).cpu().numpy()
                    else:
                        data = value.cpu().numpy()
                    if key not in group:
                        rollback.callback(group.pop, key, None)
                        dataset = group.create_dataset(
                            key,
                            shape=data.shape,
                            maxshape=(None, *data.shape[1:]),
                            chunks=(self.file_handler.chunks_length, *data.shape[1:]),
                            dtype=data.dtype,
                            compression=self.file_handler.compression,
                        )
                        dataset[0: data.shape[0]] = data
                    else:
                        dataset = group[key]
                        start = dataset.shape[0]
                        rollback.callback(dataset.resize, start, axis=0)
                        dataset.resize(start + data.shape[0], axis=0)
                        dataset[start:] = data

            try:
                data_group = handler._hdf5_data_group
                name = f"demo_{handler._demo_count}"
                if episode.is_empty() and (write_mode == StreamWriteMode.APPEND or name not in data_group):
                    return
                create_dataset_helper(data_group, name, episode.data)
                demo = data_group[name]
                if write_mode == StreamWriteMode.APPEND and "_in_progress" not in demo.attrs:
                    set_attribute(demo, "_in_progress", True)
                num_samples = len(demo.get("actions", ()))
                set_attribute(demo, "num_samples", num_samples)
                if episode.seed is not None:
                    set_attribute(demo, "seed", episode.seed)
                if episode.success is not None:
                    set_attribute(demo, "success", episode.success)
                if write_mode == StreamWriteMode.LAST:
                    set_attribute(data_group, "total", data_group.attrs["total"] + num_samples)
                    if "_in_progress" in demo.attrs:
                        handler.flush()
                        committing_demo = demo
                        del demo.attrs["_in_progress"]
                handler.flush()
            except BaseException as error:
                try:
                    if committing_demo is not None:
                        committing_demo.attrs["_in_progress"] = True
                    rollback.close()
                except BaseException as rollback_error:
                    self._terminal_error = rollback_error
                    raise rollback_error from error
                if write_mode == StreamWriteMode.APPEND:
                    self._terminal_error = error
                raise

            rollback.pop_all()
            if write_mode == StreamWriteMode.LAST:
                handler._demo_count += 1

        def shutdown(self) -> None:
            """Wait for all queued writes to finish and shut the executor down."""
            self.executor.shutdown(wait=True)
            if self._terminal_error is not None:
                error, self._terminal_error = self._terminal_error, None
                raise error

    @property
    def demo_count(self) -> int:
        """An interrupted save can still advance the count before its frames are queued."""
        self._writer.require_uninterrupted()
        return super().demo_count

    @property
    def chunks_length(self) -> int:
        """HDF5 chunk size along the time axis, in samples."""
        return self._chunks_length

    @chunks_length.setter
    def chunks_length(self, chunks_length: int):
        self._chunks_length = chunks_length

    @property
    def compression(self) -> str | None:
        """HDF5 dataset compression filter ("gzip", "lzf", or None for uncompressed)."""
        return self._compression

    @compression.setter
    def compression(self, compression: str | None):
        self._compression = compression

    def write_episode(
        self, episode: EpisodeData, write_mode: StreamWriteMode, *, on_accept: Callable[[], None] | None = None
    ) -> None:
        """Append an episode to its demo group, updating sample counts and metadata.

        Each episode is stored under a ``demo_<index>`` group. On the finalizing
        (StreamWriteMode.LAST) write, the global total-sample count and demo count are advanced.
        APPEND returns after submission. LAST waits for queued writes.
        The optional on_accept callback runs on the caller thread at that point.

        An empty LAST finalizes pending chunks without creating an empty episode.
        Snapshot errors occur before submission and leave the writer usable.
        A failed LAST can be retried after rollback. If submission, the wait,
        or on_accept is interrupted, close and reopen the dataset to check what was saved.
        A background APPEND failure or rollback failure blocks further writes
        and is reported on close.
        """
        self._raise_if_not_initialized()
        self._writer.write_episode(episode, write_mode, on_accept=on_accept)

    def _discard_pending(self) -> None:
        self._writer.require_uninterrupted()
        self._writer.executor.submit(self._writer._raise_if_failed).result()
        self._hdf5_data_group.pop(f"demo_{self._demo_count}", None)

    def close(self) -> None:
        """Flush the background writer and close the underlying HDF5 file."""
        try:
            self._writer.shutdown()
        finally:
            super().close()


class StreamingRecorderManager(RecorderManager):
    """Recorder manager that streams episodes to HDF5 in chunks instead of buffering whole episodes.

    The writer has one open episode. Only single-environment EXPORT_ALL runs stream
    partial chunks. Other runs buffer each episode until its final export.
    """

    def __init__(self, cfg: object, env: ManagerBasedEnv) -> None:
        """Install the streaming file handler and configure chunking/compression.

        Args:
            cfg (object): Recorder manager configuration. Its ``dataset_file_handler_class_type``
                is overridden to use the streaming HDF5 handler.
            env (ManagerBasedEnv): Environment being recorded.

        Raises:
            AssertionError: If ``cfg.dataset_export_mode`` is not one of EXPORT_ALL, EXPORT_NONE,
                or EXPORT_SUCCEEDED_ONLY.
        """
        # Append to an existing HDF5 file only when the caller requests resume.
        resume_existing = bool(getattr(env.cfg, "_resume_hdf5_recording", False))

        class ConfiguredStreamingHDF5DatasetFileHandler(StreamingHDF5DatasetFileHandler):
            def __init__(self):
                super().__init__(resume=resume_existing)

        cfg.dataset_file_handler_class_type = ConfiguredStreamingHDF5DatasetFileHandler

        super().__init__(cfg, env)

        assert self.cfg.dataset_export_mode in [
            DatasetExportMode.EXPORT_ALL, 
            DatasetExportMode.EXPORT_NONE,
            DatasetExportMode.EXPORT_SUCCEEDED_ONLY,  # For MimicGen data generation
        ], "only support EXPORT_NONE|EXPORT_ALL|EXPORT_SUCCEEDED_ONLY"

        self._env_steps_record = torch.zeros(self._env.num_envs)
        self._flush_steps = 100
        self._has_pending_chunks = False
        self._compression = None
        if self._dataset_file_handler is not None:
            self._dataset_file_handler.chunks_length = self._flush_steps
            self._dataset_file_handler.compression = self._compression

    @property
    def flush_steps(self) -> int:
        """Number of buffered steps per environment before a chunk is flushed to disk."""
        return self._flush_steps

    @flush_steps.setter
    def flush_steps(self, flush_steps: int) -> None:
        self._flush_steps = flush_steps
        if self._dataset_file_handler is not None:
            self._dataset_file_handler.chunks_length = self._flush_steps

    @property
    def compression(self) -> str | None:
        """HDF5 compression filter passed through to the streaming file handler."""
        return self._compression

    @compression.setter
    def compression(self, compression: str | None):
        self._compression = compression
        if self._dataset_file_handler is not None:
            self._dataset_file_handler.compression = self._compression

    def __str__(self) -> str:
        """Return a human-readable summary of the recorder manager."""
        msg = "[Enhanced] StreamingRecorderManager. \n"
        msg += super().__str__()
        return msg

    def reset(self, env_ids: Sequence[int] | torch.Tensor | slice | None = None) -> dict[str, torch.Tensor]:
        """Discard state and paired frames for only the environments starting new trials."""
        if env_ids is None:
            selected = list(range(self._env.num_envs))
        elif isinstance(env_ids, slice):
            selected = list(range(self._env.num_envs)[env_ids])
        elif isinstance(env_ids, torch.Tensor):
            selected = env_ids.tolist()
        else:
            selected = list(env_ids)

        if self._has_pending_chunks and 0 in selected:
            self._dataset_file_handler._discard_pending()
            self._has_pending_chunks = False
        self._env_steps_record[selected] = 0
        recorder = getattr(self._env, "lerobot_recorder", None)
        if recorder is not None and getattr(self._env.cfg, "_mode", None) == "mimicgen":
            for env_id in selected:
                recorder.discard_episode(env_id=env_id)
        return super().reset(selected)

    def start_episode(self) -> None:
        """Clear the recording buffers and capture the current scene before the first action."""
        env_ids = list(range(self._env.num_envs))
        self.reset(env_ids)
        self.record_post_reset(env_ids)

    def record_pre_step(self) -> None:
        """Record pre-step data and flush any environment that has reached ``flush_steps``."""
        self._env_steps_record += 1
        super().record_pre_step()
        self.export_episodes(from_step=True)

    def export_episodes(self, env_ids: Sequence[int] | None = None, from_step: bool = False) -> None:
        """Export buffered episode data per environment, honoring the configured export mode.

        For EXPORT_SUCCEEDED_ONLY, failed episodes are discarded without writing. When called
        from a step, only a single EXPORT_ALL environment can flush a partial chunk.

        Args:
            env_ids (Sequence[int] or None): Environment indices to export; None exports all.
            from_step (bool): True when called mid-episode from ``record_pre_step``.
        """
        if len(self.active_terms) == 0:
            return

        if from_step and (
            self._env.num_envs != 1 or self.cfg.dataset_export_mode != DatasetExportMode.EXPORT_ALL
        ):
            return

        if env_ids is None:
            env_ids = list(range(self._env.num_envs))
        if isinstance(env_ids, torch.Tensor):
            env_ids = env_ids.tolist()

        for env_id in env_ids:
            if env_id not in self._episodes or (from_step and self._env_steps_record[env_id] < self._flush_steps):
                continue
            if not self._episodes[env_id].is_empty() or (not from_step and self._has_pending_chunks):
                if self._env.cfg.seed is not None:
                    self._episodes[env_id].seed = self._env.cfg.seed
                mode = self.cfg.dataset_export_mode
                if mode == DatasetExportMode.EXPORT_ALL or (
                    mode == DatasetExportMode.EXPORT_SUCCEEDED_ONLY and self._episodes[env_id].success
                ):
                    write_mode = StreamWriteMode.APPEND if from_step else StreamWriteMode.LAST
                    self._dataset_file_handler.write_episode(
                        self._episodes[env_id], write_mode, on_accept=partial(self._finish_export, env_id, from_step)
                    )
                else:
                    self._finish_export(env_id, from_step)

    def _finish_export(self, env_id: int, from_step: bool) -> None:
        if self.cfg.dataset_export_mode != DatasetExportMode.EXPORT_NONE:
            self._has_pending_chunks = from_step
            self._clear_episode_cache([env_id])
        if not from_step:
            counts = (
                self._exported_successful_episode_count
                if self._episodes[env_id].success
                else self._exported_failed_episode_count
            )
            counts[env_id] = counts.get(env_id, 0) + 1

    def _clear_episode_cache(self, env_ids: Sequence[int] | None = None) -> None:
        """Drop the buffered episode data and reset the step counter for the given environments.

        Args:
            env_ids (Sequence[int] or None): Environment indices to clear; None clears all.
        """
        if env_ids is None:
            env_ids = list(range(self._env.num_envs))
        for env_id in env_ids:
            self._episodes[env_id].data = {}
            self._env_steps_record[env_id] = 0

class ManualControlRecorderManager(StreamingRecorderManager):
    """HDF5 recorder that supports both manual teleoperation control and MimicGen modes.

    Manual mode: records only when _recording_active is True; call start_recording()
    to begin and save_trajectory() to export.
    MimicGen mode: records whenever datagen_config is present; MimicGen handles
    export via export_episodes().
    """

    def __init__(self, cfg, env):
        """Initialize the recorder and enable manual-control mode by default.

        Args:
            cfg (object): Recorder manager configuration.
            env (ManagerBasedEnv): Environment being recorded.
        """
        super().__init__(cfg, env)
        self._manual_control = True

    def _should_record(self) -> bool:
        """Return True if the current mode requires recording."""
        if hasattr(self._env, 'cfg') and hasattr(self._env.cfg, 'datagen_config') and self._env.cfg.datagen_config is not None:
            return True
        if hasattr(self._env, '_recording_active') and self._env._recording_active:
            return True
        return False

    def record_pre_step(self) -> None:
        """Increment step counter and record pre-step data when active."""
        self._env_steps_record += 1
        if self._should_record():
            super(StreamingRecorderManager, self).record_pre_step()

    def record_post_step(self) -> None:
        """Record post-step data when active."""
        if self._should_record():
            super(StreamingRecorderManager, self).record_post_step()

    def record_pre_reset(self, env_ids=None, force_export_or_skip=None) -> None:
        """Suppress auto-export on reset in MimicGen mode; MimicGen manages export manually."""
        if hasattr(self._env, 'cfg') and hasattr(self._env.cfg, 'datagen_config') and self._env.cfg.datagen_config is not None:
            force_export_or_skip = False
        super(StreamingRecorderManager, self).record_pre_reset(env_ids, force_export_or_skip)

    def record_post_reset(self, env_ids=None) -> None:
        """Record initial state after reset."""
        super(StreamingRecorderManager, self).record_post_reset(env_ids)

    def export_episodes_manual(self, env_ids=None):
        """Manually export episodes for teleoperation/replay workflows."""
        return self.export_episodes(env_ids, from_step=False)

    def export_episodes(self, env_ids=None, from_step=False):
        """Export accepted MimicGen episodes to HDF5 and optional LeRobot.

        MimicGen always uses one success decision for every configured output: a
        successful episode below the requested target is written to the state HDF5
        and, when attached, the LeRobot recorder. Failed and parallel overshoot
        episodes are discarded from both. Non-MimicGen callers retain the normal
        streaming HDF5 behavior used by teleoperation and annotation.

        Args:
            env_ids: Environment indices to export. None exports all environments.
            from_step: Whether called from a mid-step export path.
        """
        is_mimicgen = (
            hasattr(self._env, 'cfg') and
            getattr(self._env.cfg, '_mode', None) == 'mimicgen' and
            hasattr(self._env.cfg, 'datagen_config') and
            self._env.cfg.datagen_config is not None
        )
        if is_mimicgen:
            # Success is only known when DataGenerator finalizes the trial. Do not
            # stream an undecided partial episode into the succeeded-only HDF5.
            if from_step:
                return

            if env_ids is None:
                env_ids = list(range(self._env.num_envs))
            elif isinstance(env_ids, torch.Tensor):
                env_ids = env_ids.tolist()

            # Cap each output at the requested *total* episode count. In resume mode
            # generation_num_trials is only the number of additional successes to run,
            # while _mimic_total_episode_target remains the final size on disk.
            target = getattr(self._env.cfg, "_mimic_total_episode_target", None)
            if target is None:
                target = getattr(self._env.cfg.datagen_config, "generation_num_trials", None)
            lerobot_recorder = getattr(self._env, 'lerobot_recorder', None)
            for env_id in env_ids:
                if env_id in self._episodes and not self._episodes[env_id].is_empty():
                    episode_succeeded = self._episodes[env_id].success
                    hdf5_count = (
                        self._dataset_file_handler.demo_count
                        if self._dataset_file_handler is not None else None
                    )
                    lerobot_count = (
                        lerobot_recorder.episode_count if lerobot_recorder is not None else None
                    )
                    if hdf5_count is not None and lerobot_count is not None and hdf5_count != lerobot_count:
                        raise RuntimeError(
                            f"Resume required after unmatched saves: HDF5={hdf5_count}, LeRobot={lerobot_count}"
                        )
                    save_hdf5 = self._dataset_file_handler is not None and (
                        target is None or hdf5_count < target
                    )
                    save_lerobot = lerobot_recorder is not None and (
                        target is None or lerobot_count < target
                    )
                    target_reached = not save_hdf5 and not save_lerobot
                    if episode_succeeded and not target_reached:
                        if save_hdf5:
                            # The parent writes/finalizes this one episode, updates its
                            # accounting, and clears only this environment's state cache.
                            super().export_episodes([env_id], from_step=False)
                        if save_lerobot:
                            accepted = lerobot_recorder.save_episode(env_id=env_id, encode_videos=False)
                            if not accepted:
                                raise RuntimeError(f"LeRobot rejected the episode for env {env_id}")
                        if save_hdf5:
                            print(f"[HDF5Recorder] Saved successful MimicGen episode (env {env_id})")
                        else:
                            self._clear_episode_cache([env_id])
                            self._exported_successful_episode_count[env_id] = (
                                self._exported_successful_episode_count.get(env_id, 0) + 1
                            )
                    elif episode_succeeded and target_reached:
                        if lerobot_recorder is not None:
                            lerobot_recorder.discard_episode(env_id=env_id)
                        self._clear_episode_cache([env_id])
                        print(f"[Recorder] Reached target of {target} episodes; "
                              f"discarding extra successful MimicGen episode (env {env_id})")
                    else:
                        if lerobot_recorder is not None:
                            lerobot_recorder.discard_episode(env_id=env_id)
                        if self._dataset_file_handler is not None:
                            # EXPORT_SUCCEEDED_ONLY clears the failed state episode
                            # without writing it and updates failure accounting.
                            super().export_episodes([env_id], from_step=False)
                        else:
                            self._clear_episode_cache([env_id])
                            self._exported_failed_episode_count[env_id] = (
                                self._exported_failed_episode_count.get(env_id, 0) + 1
                            )
                        print(f"[Recorder] Discarded failed MimicGen episode (env {env_id})")
        else:
            super().export_episodes(env_ids, from_step)


@contextmanager
def _open_regular_file(path: Path) -> Iterator[BinaryIO]:
    def opener(name: str, flags: int) -> int:
        return os.open(name, flags | os.O_NONBLOCK | os.O_NOFOLLOW)

    with open(path, "rb", opener=opener) as source:
        if not stat.S_ISREG(os.fstat(source.fileno()).st_mode):
            raise OSError(f"Expected a regular file: {path}")
        yield source


def _error_details(error: BaseException) -> str:
    return "".join(traceback.format_exception_only(error)).rstrip()


def _numeric_stat(value: object) -> bool:
    return all(map(_numeric_stat, value)) if isinstance(value, list) else type(value) in (int, float)


def _check_stat_fields(path: Path, meta: "LeRobotDatasetMetadata") -> None:
    required = ("mean", "std", "min", "max")
    stats = meta.stats or {}
    for feature, spec in meta.features.items():
        if "float" in spec["dtype"] and feature not in stats:
            raise ValueError(f"{path} is missing statistics for {feature!r}")
    for feature, values in stats.items():
        if missing := set(required).difference(values if isinstance(values, dict) else ()):
            raise ValueError(f"{path} feature {feature!r} is missing statistics {sorted(missing)}")
        shape = (3, 1, 1) if feature in meta.camera_keys else tuple(meta.features.get(feature, {}).get("shape", ()))
        for key, value in values.items():
            if not isinstance(value, torch.Tensor) or not value.numel() or not torch.isfinite(value).all():
                raise ValueError(f"{path} feature {feature!r} requires nonempty finite {key}")
            if shape and key in (*required, "q01", "q99") and tuple(value.shape) != shape:
                raise ValueError(f"{path} feature {feature!r} has invalid {key} shape {tuple(value.shape)}")


def _metadata_record(path: Path, data: bytes, line: int = 1) -> dict:
    try:
        record = json.loads(data.decode("utf-8"))
    except ValueError as exc:
        raise ValueError(f"Invalid JSON in {path} at record {line}: {exc}") from exc
    if not isinstance(record, dict):
        raise ValueError(f"Expected an object in {path} at record {line}")
    return record


def _read_task_map(path: Path, source: BinaryIO) -> dict[int, str]:
    tasks = {}
    for line, data in enumerate(source, 1):
        row = _metadata_record(path, data, line)
        index = row.get("task_index")
        if type(index) is not int or index in tasks or not isinstance(row.get("task"), str):
            raise ValueError(f"Invalid task in {path} at record {line}: {row}")
        tasks[index] = row["task"]
    if not tasks or len(set(tasks.values())) != len(tasks) or any(i not in tasks for i in range(len(tasks))):
        raise ValueError(f"{path} requires unique tasks and consecutive task_index values from zero, got {tasks!r}")
    return tasks


@contextmanager
def _report_io_path(path: Path) -> Iterator[None]:
    try:
        yield
    except OSError as exc:
        if exc.errno is not None and (exc.filename is None or isinstance(exc.filename, int)):
            exc.filename = str(path)
        raise


def _sync_file(descriptor: int, path: Path) -> None:
    try:
        os.fsync(descriptor)
    except OSError as exc:
        raise OSError(exc.errno, exc.strerror or str(exc), str(path)) from exc


def _sync_directory(directory: Path) -> None:
    descriptor = os.open(directory, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        _sync_file(descriptor, directory)
    finally:
        with _report_io_path(directory):
            os.close(descriptor)


def _sync_media(path: Path, root: Path, synced: set[Path]) -> None:
    with _report_io_path(path), _open_regular_file(path) as source:
        _sync_file(source.fileno(), path)
    for directory in path.parents:
        if directory in synced:
            break
        _sync_directory(directory)
        synced.add(directory)
        if directory == root.parent:
            break


def _same_info(saved: dict, current: dict, camera_keys: Sequence[str]) -> bool:
    normalized = json.loads(json.dumps(current))
    return json.dumps(saved, sort_keys=True) == json.dumps(normalized, sort_keys=True) and all(
        tuple(saved["features"][key].get("names") or ()) == tuple(current["features"][key].get("names") or ())
        for key in camera_keys
    )


_FRAME_NAME = re.compile(r"frame_([0-9]{6}|[1-9][0-9]{6,})\.png")
_CLEANUP_SUFFIXES = (".pending-cleanup", ".mp_", ".parque_")
_MEDIA_SUFFIXES = (".mp4", ".parquet")


def _media_digest(path: Path) -> tuple[os.stat_result, bytes]:
    with _report_io_path(path), _open_regular_file(path) as source:
        return os.fstat(source.fileno()), hashlib.file_digest(source, "sha256").digest()


def _has_camera_frames(folder: Path, length: int) -> bool:
    with os.scandir(folder) as entries:
        matches = (_FRAME_NAME.fullmatch(entry.name) for entry in entries)
        return any(match and int(match[1]) < length for match in matches)


def _register_media(identities: dict[tuple[int, int], Path], path: Path, saved: os.stat_result) -> None:
    other = identities.setdefault((saved.st_dev, saved.st_ino), path)
    if other != path:
        kind = "Camera video" if path.suffix == ".mp4" else "Dataset table"
        raise ValueError(f"{kind} {path} shares a file with {other}")


def _check_camera_key(key: str) -> None:
    if (
        not isinstance(key, str) or key in ("", ".", "..") or "\x00" in key or "::" in key
        or Path(key).name != key or key.endswith(_CLEANUP_SUFFIXES + _MEDIA_SUFFIXES)
    ):
        raise ValueError(f"Unsafe camera key: {key!r}")


def _channels_first(key: str, feature: dict) -> bool:
    names = feature.get("names")
    if names is None or (isinstance(names, (list, tuple, dict)) and not names):
        return False
    if not isinstance(names, (list, tuple, dict)):
        raise ValueError(f"Invalid axis names for {key}: {names!r}")
    axes = tuple("channels" if name == "channel" else name for name in names)
    if feature["dtype"] == "image" and axes == ("channels", "height", "width"):
        return True
    if axes != ("height", "width", "channels"):
        raise ValueError(f"Invalid {feature['dtype']} axis names for {key}: {names!r}")
    return False


def _camera_layout(key: str, feature: dict) -> tuple[tuple[int, int], list[str]]:
    dtype, shape = feature["dtype"], feature.get("shape")
    first = _channels_first(key, feature)
    if (not isinstance(shape, (list, tuple)) or len(shape) != 3
            or any(type(size) is not int for size in shape) or shape[0 if first else 2] != 3):
        expected = "(3, height, width)" if first else "(height, width, 3)"
        raise ValueError(f"{key} {dtype} shape must be {expected} with integer dimensions, got {shape!r}")
    height, width = shape[1:] if first else shape[:2]
    if width <= 0 or height <= 0 or (dtype == "video" and (width % 2 or height % 2)):
        raise ValueError(f"Invalid {dtype} size {width}x{height} for {key}. Dimensions must be positive and video dimensions must also be even.")
    axes = ["channels", "height", "width"] if first else ["height", "width", "channels"]
    return (height, width), axes


def _file_state(saved: os.stat_result) -> tuple[int, ...]:
    return saved.st_dev, saved.st_ino, saved.st_nlink, saved.st_size, saved.st_mtime_ns, saved.st_ctime_ns


def _local_replay_mount(mounts: BinaryIO, device: int) -> bool:
    number = f"{os.major(device)}:{os.minor(device)}".encode()
    local = {b"ext2", b"ext3", b"ext4", b"xfs", b"tmpfs"}
    return any(
        line.split()[2] == number and line.split(b" - ", 1)[1].split()[0] in local
        for line in mounts
    )


class _ReplayMediaWatch:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.prefix = 0
        self.events = None
        self.identities: dict[tuple[int, int], Path] = {}
        self._folders: dict[Path, int] = {}
        self._names: set[tuple[int, str]] = set()
        self._resources = ExitStack()
        try:
            import select
            from inotify_simple import INotify, flags

            self.root_state = root.stat()
            mounts = self._resources.enter_context(open("/proc/self/mountinfo", "rb"))
            self._mounts = select.poll()
            self._mounts.register(mounts, select.POLLPRI)
            if not _local_replay_mount(mounts, self.root_state.st_dev):
                return
            self._mask = (
                flags.ONLYDIR | flags.DONT_FOLLOW | flags.ATTRIB | flags.DELETE | flags.DELETE_SELF
                | flags.MOVE_SELF | flags.MOVED_FROM | flags.MOVED_TO
            )
            events = INotify(nonblocking=True)
            self._resources.callback(events.close)
            self._video_mask = flags.DONT_FOLLOW | flags.MODIFY | flags.CLOSE_WRITE | flags.ATTRIB
            self._folders[root] = events.add_watch(root, self._mask)
            self.events = events
        except (ImportError, OSError):
            return
        finally:
            if self.events is None:
                self._resources.close()

    def watch(self, path: Path, device: int, *, video: bool) -> bool:
        if device != self.root_state.st_dev:
            return False
        folder = self.root
        try:
            for part in path.relative_to(self.root).parts:
                self._names.add((self._folders[folder], part))
                folder /= part
                if folder == path:
                    if video:
                        self.events.add_watch(path, self._video_mask)
                elif folder not in self._folders:
                    self._folders[folder] = self.events.add_watch(folder, self._mask)
                    if folder.stat().st_dev != device:
                        return False
        except OSError:
            return False
        return True

    def changed(self) -> bool:
        if self.events is None:
            return False
        try:
            return bool(
                self._mounts.poll(0) or not os.path.samestat(self.root_state, self.root.stat())
                or any(not event.name or (event.wd, event.name) in self._names for event in self.events.read(timeout=0))
            )
        except OSError:
            return True

    def close(self) -> None:
        self.events = None
        self.prefix = 0
        self._resources.close()


class _InvalidCameraVideo(RuntimeError):
    pass


def _check_training_tables(meta: LeRobotDatasetMetadata, count: int, *, appending: bool = False) -> None:
    from lerobot.common.datasets.utils import DEFAULT_PARQUET_PATH

    if meta.data_path == DEFAULT_PARQUET_PATH:
        return

    if appending and count > 1:
        previous = meta.get_data_file_path(count - 2)
        current = meta.get_data_file_path(count - 1)
        same_split = re.sub("[0-9]", "0", str(previous)) == re.sub("[0-9]", "0", str(current))
        if not same_split and previous.parent == current.parent != Path("data/data"):
            suffix = r"(?:^|(?<=[-._ ]))[0-9a-fA-F]+\Z"
            same_split = re.sub(suffix, "0", previous.stem) == re.sub(suffix, "0", current.stem)
        if same_split:
            if not (meta.root / current).is_file():
                raise ValueError(f"Missing dataset media: {meta.root / current}")
            return

    from glob import has_magic

    from datasets.data_files import EmptyDatasetError, get_data_patterns, resolve_pattern

    root = meta.root.resolve()
    folder = str(root / "data")
    try:
        patterns = get_data_patterns(folder).get("train", [])
    except EmptyDatasetError as exc:
        raise ValueError(f"No visible tables for data_path={meta.data_path!r}") from exc
    training = []
    for pattern in patterns:
        try:
            training.extend(resolve_pattern(pattern, base_path=folder))
        except FileNotFoundError:
            if not has_magic(pattern):
                raise
    expected = dict.fromkeys(str(root / meta.get_data_file_path(index)) for index in range(count))
    loaded = (path for path in training if path in expected)
    for table, actual in zip_longest(expected, loaded):
        if table != actual:
            raise ValueError(f"LeRobot train split expected {table}, got {actual}")


def _check_fps(fps: object, source: str | Path) -> None:
    if isinstance(fps, bool) or not isinstance(fps, (int, float)) or not 0 < fps < float("inf"):
        raise ValueError(f"{source} has invalid fps={fps!r}")


def _ffmpeg_rate(fps: float) -> Fraction:
    """Bound both terms of the frame rate to FFmpeg's av_parse_video_rate limit."""
    limit = 1_001_000
    rate = Fraction(str(fps))
    if not Fraction(1, limit) <= rate <= limit:
        raise ValueError(f"Frame rate outside FFmpeg range: {fps} fps")
    if rate > 1:
        return 1 / (1 / rate).limit_denominator(limit)
    return rate.limit_denominator(limit)


def _raise_io_error(path: Path, error: Exception) -> None:
    if isinstance(error, OSError) and error.errno is not None:
        error.filename = error.filename or str(path)
        raise error


def _publish_video(candidate: Path, video: Path) -> None:
    try:
        video.hardlink_to(candidate)
    except OSError as exc:
        if exc.errno not in (errno.ENOTSUP, errno.EPERM, errno.ENOSYS):
            raise
        rename = getattr(ctypes.CDLL(None, use_errno=True), "renameat2", None)
        if rename is None:
            raise
        at_fdcwd, rename_noreplace = -100, 1
        if rename(at_fdcwd, os.fsencode(candidate), at_fdcwd, os.fsencode(video), rename_noreplace):
            code = ctypes.get_errno()
            raise OSError(code, os.strerror(code), str(video)) from exc


class RecordingDataset(LeRobotDataset):
    flush_failed = False

    @contextmanager
    def flushing(self, name: str = PENDING_FLUSH) -> Iterator[Path]:
        marker = self.root / name
        try:
            marker.touch(exist_ok=False)
            _sync_directory(marker.parent)
            try:
                yield marker
            except ValueError:
                marker.unlink(missing_ok=True)
                raise
        except BaseException as error:
            self.flush_failed |= not isinstance(error, ValueError)
            raise

    @cached_property
    def pending_videos(self) -> set[Path]:
        return set()

    def _save_episode_table(self, episode_buffer: dict, episode_index: int) -> None:
        super()._save_episode_table(episode_buffer, episode_index)
        _check_training_tables(self.meta, episode_index + 1, appending=True)
        root = self.root.resolve()
        table = root / self.meta.get_data_file_path(episode_index)
        with self.flushing(PENDING_TABLE_FLUSH) as marker:
            _sync_media(table, root, set())
            marker.unlink()

    def check_times(
        self, detail: str, start: int, table_s: np.ndarray, ticks: np.ndarray, step_s: Fraction, *, video: bool,
    ) -> None:
        if self.meta.video_keys and table_s.dtype.kind != "f":
            raise ValueError(f"Video lookup requires floating-point timestamps, got {table_s.dtype}. {detail}")
        limit_s = self.tolerance_s
        expected_s = ticks.astype(np.float64) * step_s.numerator / step_s.denominator if video else ticks / self.fps
        gaps_s = np.abs(table_s - expected_s)
        matches = gaps_s < limit_s
        for i in np.flatnonzero(np.abs(gaps_s - limit_s) <= 4 * np.spacing(np.abs(expected_s) + limit_s)):
            gap_s = abs(Fraction(table_s[i].item()) - int(ticks[i]) * step_s)
            matches[i] = gap_s < Fraction(str(limit_s)) if video else gap_s <= Fraction(str(limit_s))
        if video:
            matches &= np.abs(np.subtract(table_s, expected_s, dtype=np.float32)) < limit_s
        if not matches.all():
            first = int(matches.argmin())
            raise ValueError(f"row {start + first}: {table_s[first].item()} s, expected {int(ticks[first]) * step_s} s. {detail}")

    def _episode_times_s(self, episode_index: int) -> np.ndarray:
        import pyarrow as pa
        import pyarrow.parquet as pq

        path = self.root / self.meta.get_data_file_path(episode_index)
        try:
            with _open_regular_file(path) as source, pq.ParquetFile(source) as table:
                times_s = table.read(columns=["timestamp"]).column("timestamp").to_numpy()
        except (OSError, ValueError, KeyError, pa.ArrowException) as exc:
            _raise_io_error(path, exc)
            raise ValueError(f"Cannot read dataset media {path}: {exc}") from exc
        length = self.meta.episodes[episode_index]["length"]
        if len(times_s) != length:
            raise ValueError(f"Dataset media {path} has {len(times_s)} rows, expected {length}")
        return times_s

    def publication_marker(self, episode_index: int, key: str) -> Path:
        return self.root / "images" / key / f".publishing-{episode_index}"

    def encode_episode_videos(self, episode_index: int) -> dict[str, str]:
        """Escape literal percent signs before LeRobot appends FFmpeg's frame_%06d.png pattern."""
        paths: dict[str, str] = {}
        table_s = None
        for key in self.meta.video_keys:
            video = self.root / self.meta.get_video_file_path(episode_index, key)
            paths[key] = str(video)
            if video.is_file() and video not in self.pending_videos:
                continue
            if table_s is None:
                table_s = self._episode_times_s(episode_index)
            folder = self._get_image_file_path(episode_index, key, 0).parent
            escaped = Path(str(folder).replace("%", "%%"))
            video.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(
                prefix=f".encoding-episode-{episode_index}-", dir=video.parent.resolve(strict=True)
            ) as staging:
                marker = self.publication_marker(episode_index, key)
                marker.mkdir(exist_ok=True)
                if marker.is_symlink() or any(marker.iterdir()):
                    raise ValueError(f"Expected an empty publication marker directory: {marker}")
                with self.flushing() as flush:
                    _sync_directory(marker.parent)
                    flush.unlink()
                candidate = Path(staging) / "video.MP4"
                encode_video_frames(escaped, candidate, _ffmpeg_rate(self.fps), vcodec="libx264")
                ticks, step_s = LeRobotRecorderManager.check_camera_video(self, candidate, key, len(table_s))
                self.check_times(f"Video timestamp mismatch for episode {episode_index} camera {key}",
                                  0, table_s, ticks, step_s, video=True)
                _publish_video(candidate, video)
                marker.rmdir()
                self.pending_videos.discard(video)
        return paths


class LeRobotRecorderManager:
    """Writes observations and actions directly to a LeRobot v2 dataset.

    Saves observations and actions frame-by-frame to LeRobot parquet + video format.
    Episode saving runs in a single background worker when ``async_save`` is
    enabled, or in the caller's thread otherwise. The worker processes queued
    saves sequentially.

    Usage:
        1. Initialize the recorder and call start_recording().
        2. Call record_frame() each step with observation data.
        3. Call save_episode() when episode completes.
        4. Call consolidate() to encode videos or consolidate(run_compute_stats=True) to also compute statistics.
        5. Call close() when finished.
    """

    def __init__(
        self,
        repo_id: str,
        root: str,
        fps: float = 30,
        features: dict = None,
        robot_type: str = "YAM",
        task_name: str = "PutPotOnCooktop-v0",
        use_videos: bool = True,
        image_writer_processes: int = 0,
        image_writer_threads: int = 4,
        discard_first_n_frames: int = 0,
        discard_last_n_frames: int = 0,
        async_save: bool = True,
        max_pending_saves: int = 16,
        image_downsample_factor: int = 1,
        base_width: int = 320,
        base_height: int = 240,
        robot_spec=None,
        resume: bool = False,
    ):
        """Initialize LeRobot recorder manager.

        Args:
            repo_id: Repository ID for the dataset (e.g., "user/dataset_name").
            root: Root directory to save the dataset.
            fps: Requested frames per second. Video recordings use FFmpeg's representable rate.
            features: Feature definitions. None uses the default bimanual YAM features.
            robot_type: Robot type string embedded in dataset metadata.
            task_name: Task name for episode metadata.
            use_videos: Encode frames as video (True) or save raw images (False).
            image_writer_processes: Processes for async image writing.
            image_writer_threads: Threads for async image writing.
            discard_first_n_frames: Frames to drop from the start of each episode.
            discard_last_n_frames: Frames to drop from the end of each episode.
            async_save: If True, serialize episodes in a background thread.
            max_pending_saves: Maximum queued async saves before blocking.
            image_downsample_factor: Spatial downsampling factor applied at record time.
            base_width: Camera sensor render width; recorded width = base_width // factor.
            base_height: Camera sensor render height.
            robot_spec: Task-resolved robot spec that owns the active camera list.
            resume: Append to an existing, structurally complete LeRobot dataset.
        """
        if type(image_downsample_factor) is not int or image_downsample_factor <= 0:
            raise ValueError(f"image_downsample_factor must be a positive integer, got {image_downsample_factor!r}")
        recording = RecordingCfg(
            discard_first_n_frames=discard_first_n_frames,
            discard_last_n_frames=discard_last_n_frames,
        )
        self._base_width = base_width
        self._base_height = base_height
        self._robot_spec = robot_spec or get_robot("yam")
        self.repo_id = repo_id
        self.root = Path(root).absolute()
        self._flush_marker = self.root / PENDING_FLUSH
        for folder in (self.root, self.root.resolve()):
            if any(marker in str(folder) for marker in ("::", "$", "*", "?", "[")):
                raise ValueError(f"Ambiguous recording root for Datasets: {folder}")
        _check_fps(fps, "LeRobot recorder")
        self.fps = fps
        has_video = (bool(self._robot_spec.camera_names) if features is None
                     else any(feature["dtype"] == "video" for feature in features.values()))
        if has_video:
            rate = _ffmpeg_rate(fps)
            if float(rate) != fps:
                self.fps = float(rate)
        self.task_name = task_name
        self.use_videos = use_videos
        self._episode_count = 0
        self._first_resumed_episode: int | None = None
        self._recording_active = False
        # Per-environment episode buffers, keyed by env_id, so parallel trials in
        # different environments are recorded as separate episodes.
        self._episode_frames = {}        # env_id -> list[frame dict]
        self._episode_frame_index = {}   # env_id -> frames seen this episode
        self._replay_episode_buffers = {}

        self._frame_spool = None

        self._discard_first_n_frames = recording.discard_first_n_frames
        self._discard_last_n_frames = recording.discard_last_n_frames

        self._image_downsample_factor = image_downsample_factor

        self._max_pending_saves = max_pending_saves
        self._pending_saves: list[Future[None]] = []
        self._save_error: BaseException | None = None
        self._save_worker_started = False
        self._save_interrupted = False
        self._media_paths_lock = Lock()
        self._metadata_write_lock = RLock()
        self._image_writer_lock = Lock()
        self._replay_watch: _ReplayMediaWatch | None = None
        self._last_replay_media: dict[Path, bytes] = {}
        self._verified_episode_history: tuple[bytes, int] = (b"", 0)
        self._verified_videos: set[Path] = set()
        self._synced_videos: dict[Path, tuple[int, ...]] = {}
        self._checked_video_links: dict[Path, tuple[int, ...]] = {}
        self._checked_image_tables: dict[Path, tuple[tuple[int, ...], bytes]] = {}
        self._media_path_signature = None
        self._validated_media_count = 0
        self._validated_media_paths: dict[Path, str] = {}
        self._validated_media_owners: dict[tuple[int, str | None], Path] = {}
        # Single worker ensures saves are sequential (LeRobot requires ordered episodes).
        self._save_executor = ThreadPoolExecutor(max_workers=1) if async_save else None
        # Replay saves episode metadata synchronously, then encodes the completed
        # episode while the simulator renders the next one. Keeping this separate
        # from _save_executor avoids racing LeRobot's ordered metadata writes.
        self._replay_encode_executor = None
        self._replay_save_error: BaseException | None = None
        self._replay_origin = None, None
        self._pending_replay_encodes: deque[Future[bool]] = deque()

        if features is None:
            features = self._get_default_bimanual_features(image_downsample_factor)

        features = features.copy()
        self._camera_sizes = {}
        for key, feature in features.items():
            if feature["dtype"] in ("image", "video"):
                _check_camera_key(key)
                self._camera_sizes[key], axes = _camera_layout(key, feature)
                features[key] = {**feature, "names": axes}
        self.features = features

        if resume and self.root.exists():
            check_lerobot_flush(self.root)
            self._check_metadata_targets()
            info_path = self.root / "meta" / "info.json"
            if info_path.is_file():
                try:
                    with info_path.open() as stream:
                        info = json.load(stream)
                        existing_episode_count = info["total_episodes"]
                except (KeyError, TypeError, ValueError) as exc:
                    raise ValueError(f"Cannot read total_episodes in {info_path}: {exc}") from exc
                if type(existing_episode_count) is not int or existing_episode_count < 0:
                    raise ValueError(f"Invalid total_episodes in {info_path}: {existing_episode_count!r}")
                if existing_episode_count:
                    self._camera_sizes = self._check_resume_info(info_path, info)
                else:
                    episodes_path = info_path.with_name("episodes.jsonl")
                    if episodes_path.exists() and episodes_path.stat().st_size:
                        raise ValueError(f"{episodes_path} is not empty, expected zero episodes")
                    if self.root.is_symlink():
                        raise ValueError(f"Cannot back up a symlink. Resume from the dataset directory instead: {self.root}")
                    if self.root.name == "..":
                        raise ValueError(f"Cannot back up {self.root}. Use the actual dataset path.")
                    backup = Path(tempfile.mkdtemp(prefix=".interrupted-", dir=self.root.parent.resolve(strict=True)))
                    self.root.rename(backup / "dataset")
                    print(f"[LeRobotRecorder] Preserved interrupted dataset {self.root} at {backup / 'dataset'}")

        if self.root.is_dir() and not any(self.root.iterdir()):
            self.root.rmdir()  # LeRobot creates its own output directory.
        elif self.root.exists() and not resume:
            raise FileExistsError(f"Output already exists: {self.root}. Choose a new dataset directory.")

        if resume and self.root.exists():
            if not (self.root / "meta" / "info.json").is_file():
                raise ValueError(
                    f"Cannot resume LeRobot dataset without meta/info.json: {self.root}"
                )
            load_id = "local/dataset" if repo_id.startswith("local/") else repo_id
            try:
                meta = LeRobotDatasetMetadata(load_id, self.root, local_files_only=True)
            except (AttributeError, KeyError, TypeError, ValueError) as exc:
                from lerobot.common.datasets.utils import load_episodes, load_info, load_stats, load_tasks

                for name, load in (
                    ("info.json", load_info), ("stats.json", load_stats),
                    ("tasks.jsonl", load_tasks), ("episodes.jsonl", load_episodes),
                ):
                    try:
                        load(self.root)
                    except (AttributeError, KeyError, TypeError, ValueError) as error:
                        raise ValueError(f"Cannot read {self.root / 'meta' / name}: {error}") from error
                raise ValueError(f"Invalid dataset metadata in {self.root}: {exc}") from exc
            if meta.fps != fps and (not meta.video_keys or meta.fps != float(_ffmpeg_rate(fps))):
                raise ValueError(f"Cannot resume LeRobot dataset with fps={meta.fps}; requested {fps}")
            self.fps = meta.fps
            self._prepare_episode_media(meta)
            print(f"[LeRobotRecorder] Loading existing dataset at {self.root}")
            self.dataset = RecordingDataset(
                repo_id=load_id,
                root=str(self.root),
                download_videos=False,
                local_files_only=True,
            )
            self.dataset.repo_id = self.dataset.meta.repo_id = repo_id
            self._validate_resume_compatibility(features, robot_type)
            self._quarantine_interrupted_videos()
            self._episode_count = self.dataset.meta.total_episodes
            self._first_resumed_episode = self._episode_count
            self.dataset.episode_buffer = self.dataset.create_episode_buffer()
            if image_writer_processes or image_writer_threads:
                self.dataset.start_image_writer(
                    image_writer_processes,
                    image_writer_threads,
                )
            print(
                f"[LeRobotRecorder] Resuming at episode {self._episode_count} "
                f"({self.dataset.meta.total_frames} existing frames)"
            )
        else:
            if self.fps != fps:
                print(f"[LeRobotRecorder] Using {self.fps} fps for video and timestamps (requested {fps})")
            print(f"[LeRobotRecorder] Creating LeRobotDataset at {self.root}")
            self.dataset = RecordingDataset.create(
                repo_id=repo_id,
                fps=self.fps,
                root=str(self.root),
                robot_type=robot_type,
                features=features,
                use_videos=use_videos,
                image_writer_processes=image_writer_processes,
                image_writer_threads=image_writer_threads,
            )

        self._storage_dtypes = {key: np.dtype(getattr(column, "feature", column).dtype)
                                for key, column in self.dataset.hf_features.items() if key in ("action", "observation.state")}
        self._image_keys = {
            f"{name}_camera_rgb": f"observation.images.{self._robot_spec.camera_lerobot_key(name)}"
            for name in self._robot_spec.camera_names
        }
        self._observation_keys = {src for src, dst in self._image_keys.items() if dst in self._camera_sizes}
        if "observation.state" in self._storage_dtypes:
            self._bimanual_state = tuple(self.dataset.meta.features["observation.state"]["shape"]) == (14,)
            self._observation_keys.update(("left_arm_joint_pos", "right_arm_joint_pos",
                                           "left_gripper_state", "right_gripper_state"))
        print(f"[LeRobotRecorder] Initialized with {len(features)} features")

    def _check_resume_info(self, path: Path, info: dict) -> dict[str, tuple[int, int]]:
        from lerobot.common.datasets.lerobot_dataset import CODEBASE_VERSION
        from lerobot.common.datasets.utils import check_version_compatibility

        version = info.get("codebase_version")
        try:
            check_version_compatibility(self.repo_id, version, CODEBASE_VERSION)
        except (AttributeError, IndexError, TypeError, ValueError) as exc:
            raise ValueError(f"{path} has invalid codebase_version={version!r}") from exc
        if "robot_type" not in info:
            raise ValueError(f"{path} is missing robot_type")
        _check_fps(info.get("fps"), path)
        for name in ("total_chunks", "total_tasks", "total_videos"):
            value = info.get(name)
            if type(value) is not int or value < 0:
                raise ValueError(f"{path} has invalid {name}={value!r}")

        tasks = path.with_name("tasks.jsonl")
        with _open_regular_file(tasks) as source:
            count = len(_read_task_map(tasks, source))
        if info["total_tasks"] != count:
            raise ValueError(f"{path} has total_tasks={info['total_tasks']!r}, expected {count}")

        camera_sizes = {}
        features = info.get("features")
        if not isinstance(features, dict):
            raise ValueError(f"Invalid features in {path}: {features!r}")
        for key, feature in features.items():
            if not isinstance(feature, dict) or not isinstance(feature.get("dtype"), str):
                raise ValueError(f"{path} feature {key!r} has invalid dtype: {feature!r}")
            shape = feature.get("shape")
            if not isinstance(shape, list) or not all(type(size) is int and size > 0 for size in shape):
                raise ValueError(f"{path} feature {key!r} has invalid shape: {shape!r}")
            dtype = feature["dtype"]
            if dtype in ("image", "video"):
                camera_sizes[key], _ = _camera_layout(f"{path} feature {key!r}", feature)
            elif len(shape) != 1:
                raise ValueError(f"{path} feature {key!r} has dtype={dtype!r} with shape={shape!r}")
        return camera_sizes

    def _validate_resume_compatibility(self, features: dict, robot_type: str) -> None:
        """Ensure new frames have the same schema as the interrupted dataset."""
        existing_robot_type = self.dataset.meta.robot_type
        if existing_robot_type != robot_type:
            raise ValueError(
                f"Cannot resume LeRobot robot_type={existing_robot_type!r}; "
                f"requested {robot_type!r}"
            )

        existing_features = self.dataset.meta.features
        if set(features) - set(existing_features):
            missing = sorted(set(features) - set(existing_features))
            raise ValueError(f"Cannot resume LeRobot dataset missing features: {missing}")
        for key, requested in features.items():
            existing = existing_features[key]
            if (
                existing.get("dtype") != requested.get("dtype")
                or tuple(existing.get("shape", ())) != tuple(requested.get("shape", ()))
            ):
                raise ValueError(
                    f"Cannot resume LeRobot feature {key!r}: existing "
                    f"dtype/shape={existing.get('dtype')}/{existing.get('shape')}, requested "
                    f"{requested.get('dtype')}/{requested.get('shape')}"
                )

            if requested["dtype"] == "image" and _channels_first(key, existing) != _channels_first(key, requested):
                raise ValueError(
                    f"Cannot resume LeRobot feature {key!r} with different channel order: "
                    f"existing names={existing.get('names')}, requested names={requested.get('names')}"
                )

        existing_tasks = set(self.dataset.meta.tasks.values())
        if self.dataset.meta.total_episodes and self.task_name not in existing_tasks:
            raise ValueError(
                f"Cannot resume LeRobot dataset with a different task description. "
                f"Existing={sorted(existing_tasks)!r}, requested={self.task_name!r}"
            )

    def _validate_media_paths(self, meta: "LeRobotDatasetMetadata", episode_count: int) -> None:
        root = self.root.resolve()
        video_keys = tuple(meta.video_keys)
        for key in meta.camera_keys:
            _check_camera_key(key)
        try:
            chunks = meta.chunks_size
            signature = (root, meta.data_path, meta.video_path, video_keys, chunks)
        except KeyError as exc:
            raise ValueError(f"meta/info.json is missing {exc}") from exc
        if type(chunks) is not int or chunks <= 0:
            raise ValueError(f"meta/info.json has invalid chunks_size={chunks!r}")
        reserved = (root / "images", root / ".resume_quarantine", root / "meta")
        with self._media_paths_lock:
            same_metadata = signature == self._media_path_signature
            known = self._validated_media_paths if same_metadata else {}
            start = self._validated_media_count if same_metadata else 0
            additions: dict[Path, str] = {}
            owners: dict[tuple[int, str | None], Path] = {}
            for index in range(start, episode_count):
                for camera in (None, *video_keys):
                    kind = "data_path" if camera is None else "video_path"
                    try:
                        if camera is None:
                            relative = meta.get_data_file_path(index)
                        else:
                            relative = meta.get_video_file_path(index, camera)
                    except (AttributeError, IndexError, KeyError, TypeError, ValueError) as exc:
                        raise ValueError(f"meta/info.json has invalid {kind}={meta.info.get(kind)!r}: {exc}") from exc
                    owner = f"{kind} for episode {index}"
                    if camera is not None:
                        owner += f" camera {camera}"
                    if any(part.endswith(_MEDIA_SUFFIXES) for part in relative.parts[:-1]):
                        raise ValueError(f"{owner} has a directory counted as media: {relative}")
                    if relative.is_absolute() or ".." in relative.parts:
                        raise ValueError(f"{owner} is not a canonical relative path: {relative}")
                    path = root / relative
                    suffix = ".mp4" if kind == "video_path" else ".parquet"
                    if path.suffix != suffix:
                        raise ValueError(f"{owner} must end in {suffix}: {path}")
                    if any(path.is_relative_to(folder) for folder in reserved):
                        raise ValueError(f"{owner} is inside a reserved folder: {path}")
                    if path.resolve() != path:
                        raise ValueError(f"{owner} goes through a symlink: {path}")
                    try:
                        path.lstat()
                    except FileNotFoundError:
                        pass
                    except NotADirectoryError as exc:
                        raise ValueError(f"{owner} has a non-directory parent: {path}") from exc
                    if kind == "data_path" and ("::" in str(relative) or "$" in str(relative)):
                        raise ValueError(f"{owner} is ambiguous for Datasets: {relative}")
                    if kind == "data_path" and relative.parent.parent != Path("data"):
                        raise ValueError(f"{owner} must match data/*/*.parquet: {path}")
                    if kind == "data_path" and index:
                        previous = index - 1, None
                        prior_path = owners.get(previous) or self._validated_media_owners[previous]
                        if path.as_posix() < prior_path.as_posix():
                            raise ValueError(f"{owner} breaks episode order: {path} sorts before {prior_path}")
                    if kind == "video_path" and path.is_relative_to(root / "data"):
                        raise ValueError(f"{owner} must stay outside data/: {path}")
                    if (other := additions.get(path) or known.get(path)) is not None:
                        raise ValueError(f"{owner} shares destination {path} with {other}")
                    additions[path] = owner
                    owners[index, camera] = path
            if same_metadata:
                self._validated_media_paths.update(additions)
                self._validated_media_owners.update(owners)
            else:
                if self._replay_watch is not None:
                    self._replay_watch.close()
                    self._replay_watch = None
                self._validated_media_paths, self._validated_media_owners = additions, owners
            self._validated_media_count = max(start, episode_count)
            self._media_path_signature = signature

    def _prepare_episode_media(self, meta: "LeRobotDatasetMetadata") -> None:
        import pyarrow as pa
        import pyarrow.parquet as pq

        if len(meta.episodes) != meta.total_episodes:
            raise ValueError(
                f"meta/episodes.jsonl has {len(meta.episodes)} entries, expected {meta.total_episodes}"
            )
        total_frames = 0
        for index, episode in enumerate(meta.episodes):
            location = f"meta/episodes.jsonl line {index + 1}"
            if not isinstance(episode, dict):
                raise ValueError(f"Invalid record in {location}: {episode!r}")
            number = episode.get("episode_index")
            if type(number) is not int or number != index:
                raise ValueError(f"{location} has episode_index={number!r}, expected {index}")
            length = episode.get("length")
            if type(length) is not int or length <= 0:
                raise ValueError(f"{location} has invalid length={length!r}")
            total_frames += length
        reported = meta.info.get("total_frames")
        if type(reported) is not int or reported != total_frames:
            raise ValueError(f"meta/info.json has total_frames={reported!r}, expected {total_frames}")
        total_videos = len(meta.video_keys) * meta.total_episodes
        reported = meta.info["total_videos"]
        if reported != total_videos:
            raise ValueError(f"meta/info.json has total_videos={reported!r}, expected {total_videos}")
        self._validate_media_paths(meta, meta.total_episodes + 1)
        self._check_cleanup_markers(self.root / "images", self.root / ".resume_quarantine")
        for index, episode in enumerate(meta.episodes):
            table = self._require_episode_table(meta, index)
            try:
                footer = pq.read_metadata(table)
                schema = footer.schema.to_arrow_schema()
                if schema.get_field_index("timestamp") >= 0 and schema.field("timestamp").type == pa.uint64():
                    with pq.ParquetFile(table) as source:
                        for batch in source.iter_batches(columns=["timestamp"]):
                            batch.column(0).cast(pa.int64())
            except (OSError, ValueError, pa.ArrowException) as exc:
                _raise_io_error(table, exc)
                raise ValueError(f"Cannot read schema or timestamps in {table}: {exc}") from exc
            if footer.num_rows != episode["length"]:
                rows = "row" if footer.num_rows == 1 else "rows"
                raise ValueError(f"{table} has {footer.num_rows} {rows}, expected {episode['length']}")
            self._check_table_schema(meta, table, schema)
            self._check_embedded_images(meta, index)
        self._quarantine_orphaned_episode_artifacts(meta)
        self._check_live_media(meta)

    def _check_cleanup_markers(self, *folders: Path, consolidating: bool = False) -> None:
        pending = []
        for folder in folders:
            self._require_unlinked_path(folder)
            if folder.exists():
                pending.append(folder)
        while pending:
            with os.scandir(pending.pop()) as entries:
                for entry in entries:
                    if consolidating and entry.name.endswith(_MEDIA_SUFFIXES):
                        raise ValueError(f"Unexpected dataset media: {entry.path}")
                    if entry.name.endswith(_CLEANUP_SUFFIXES):
                        raise ValueError(f"Interrupted cleanup media: {entry.path}")
                    if entry.is_dir(follow_symlinks=False):
                        pending.append(Path(entry.path))

    def _check_live_media(self, meta: "LeRobotDatasetMetadata") -> None:
        root = self.root.resolve()
        committed = meta.total_episodes
        pending = [root]
        found: set[Path] = set()
        links: set[Path] = set()
        identities: dict[tuple[int, int], Path] = {}
        checked_links = {}
        while pending:
            folder = pending.pop()
            with os.scandir(folder) as entries:
                for entry in entries:
                    if folder == root and entry.name in ("images", ".resume_quarantine"):
                        continue
                    path = folder / entry.name
                    if entry.is_symlink():
                        links.add(path)
                    if entry.is_dir(follow_symlinks=False):
                        if entry.name.endswith(_MEDIA_SUFFIXES):
                            raise ValueError(f"Dataset media is not a regular file: {path}")
                        pending.append(path)
                        continue
                    if path.is_relative_to(root / "data"):
                        if entry.name != ".DS_Store" or not entry.is_file(follow_symlinks=False):
                            found.add(path)
                    if entry.name.endswith(_MEDIA_SUFFIXES):
                        if not entry.is_file(follow_symlinks=False) and not entry.is_symlink():
                            raise ValueError(f"Dataset media is not a regular file: {path}")
                        found.add(path)
                        saved = entry.stat(follow_symlinks=False)
                        if saved.st_nlink > 1 and entry.name.endswith(".mp4"):
                            checked_links[path] = _file_state(saved)
                        _register_media(identities, path, saved)

        self._validate_media_paths(meta, committed)
        with self._media_paths_lock:
            if links:
                for path in self._validated_media_paths:
                    if path in links or not links.isdisjoint(path.parents):
                        raise ValueError(f"Episode media path changed through a symlink: {path}")
            unexpected = found.difference(self._validated_media_paths)
            for index in range(committed):
                table = self._validated_media_owners[index, None]
                if table not in found:
                    raise ValueError(f"Missing dataset media: {table}")
            if self._validated_media_count > committed:
                next_table = self._validated_media_owners[committed, None]
                if next_table in found:
                    unexpected.add(next_table)
                for key in meta.video_keys:
                    video = self._validated_media_owners[committed, key]
                    if video in found:
                        unexpected.add(video)
        if unexpected:
            raise ValueError(f"Unexpected dataset media: {min(unexpected)}")
        self._checked_video_links = checked_links

    @staticmethod
    def _check_table_schema(meta: "LeRobotDatasetMetadata", path: Path, schema: "pa.Schema") -> None:
        from lerobot.common.datasets.utils import get_hf_features_from_features

        expected = get_hf_features_from_features(meta.features).arrow_schema
        for column in expected:
            index = schema.get_field_index(column.name)
            actual = schema.field(index).type if index >= 0 else "missing or duplicated"
            if actual != column.type:
                raise ValueError(f"Invalid schema in {path}: got {actual}, expected column {column.name} of type {column.type}")
        if len(schema) != len(expected):
            raise ValueError(f"Unexpected columns in {path}: {set(schema.names) - set(expected.names)}")

    def _require_episode_table(
        self, meta: "LeRobotDatasetMetadata", episode_index: int
    ) -> Path:
        path = self.root / meta.get_data_file_path(episode_index)
        self._require_unlinked_path(path)
        if not path.is_file():
            raise ValueError(f"Missing dataset media: {path}")
        return path

    def _check_video_clock(self, episode_index: int, frames: int) -> None:
        if not self.dataset.meta.video_keys:
            return
        fps = self.dataset.fps
        rate = _ffmpeg_rate(fps)
        if rate.denominator == 1 and rate.numerator == fps:
            return
        tolerance_s = self.dataset.tolerance_s
        error = (
            f"Episode {episode_index} with {frames} frames at {rate} fps would drift out of sync "
            f"with the saved rate of {fps} fps"
        )
        drift_per_frame_s = abs(1 / rate - 1 / Fraction(str(fps)))
        if (frames - 1) * drift_per_frame_s >= Fraction(str(tolerance_s)):
            raise ValueError(error)

    def _quarantine_interrupted_videos(self) -> None:
        interrupted: list[tuple[Path, str]] = []
        first_index = 0
        for episode_index, episode in enumerate(self.dataset.meta.episodes):
            expected_frames = episode["length"]
            self._check_video_clock(episode_index, expected_frames)
            timestamps_s = {}
            for video_key in self.dataset.meta.video_keys:
                video_path = self.dataset.root / self.dataset.meta.get_video_file_path(
                    episode_index,
                    video_key,
                )
                detail = f"Missing video {video_path}"
                marker = self.dataset.publication_marker(episode_index, video_key)
                if marker.exists(follow_symlinks=False):
                    if video_path.exists(follow_symlinks=False):
                        raise ValueError(f"Unconfirmed video publication: {video_path}. Check {marker}")
                    self.dataset.pending_videos.add(video_path)
                if video_path.is_file():
                    try:
                        timestamps_s[video_key] = self.check_camera_video(self.dataset, video_path, video_key, expected_frames)
                        self._verified_videos.add(video_path)
                        continue
                    except _InvalidCameraVideo as exc:
                        detail = str(exc)
                        interrupted.append((video_path, detail))

                try:
                    self._check_camera_sequence(episode_index, video_key, expected_frames)
                except OSError as exc:
                    raise ValueError(f"Cannot rebuild camera video: {detail}: {exc}") from exc

            rebuilding = len(timestamps_s) < len(self.dataset.meta.video_keys)
            self._check_episode_rows(episode_index, timestamps_s, first_index, rebuilding=rebuilding)
            first_index += expected_frames

        for video_path, detail in interrupted:
            quarantine_path = self._quarantine_artifact(video_path)
            print(f"[LeRobotRecorder] {detail}. Quarantined at {quarantine_path} for rebuild")

    def _require_unlinked_path(self, path: Path) -> None:
        if path.resolve() != self.root.resolve() / path.relative_to(self.root):
            raise ValueError(f"Dataset path goes through a symlink: {path}")

    def _check_write_target(self, path: Path, *, allow_existing: bool = False) -> None:
        self._require_unlinked_path(path)
        try:
            saved = path.lstat()
        except FileNotFoundError:
            return
        if not allow_existing:
            raise ValueError(f"Dataset write target already exists: {path}")
        if not stat.S_ISREG(saved.st_mode) or saved.st_nlink != 1:
            raise ValueError(f"Dataset write target must be a regular file without links: {path}")

    def _check_metadata_targets(self) -> None:
        for name in (
            "info.json", "episodes.jsonl", "tasks.jsonl", "stats.json",
            "embodiment.json", "modality.json", "metadata.json",
            "replay_sources.jsonl", "replay_sources.jsonl.tmp",
        ):
            self._check_write_target(self.root / "meta" / name, allow_existing=True)

    def _quarantine_artifact(self, path: Path) -> Path:
        self._require_unlinked_path(path)
        parent = self.root / ".resume_quarantine"
        relative = path.parent.relative_to(self.root)
        if not any(part.endswith(_CLEANUP_SUFFIXES) for part in relative.parts):
            parent /= relative
        self._require_unlinked_path(parent)
        parent.mkdir(parents=True, exist_ok=True)
        limit = os.pathconf(parent, "PC_NAME_MAX")
        name = path.name
        index = 0
        while True:
            suffix = f".interrupted.{index}" if index else ".interrupted"
            while name and 0 < limit < len(os.fsencode(name + suffix)):
                name = name[1:]
            candidate = parent / (name + suffix)
            if not candidate.exists() and not candidate.is_symlink():
                return path.rename(candidate)
            index += 1

    def _quarantine_orphaned_episode_artifacts(self, meta: "LeRobotDatasetMetadata") -> None:
        """Move files for a non-durable next episode aside before appending.

        Images and parquet are written before LeRobot advances total_episodes.
        A kill in that small window can leave files for the next index even though
        the episode was never committed to metadata. Keeping those files in place
        could mix stale PNGs into the replacement episode's video.
        """
        durable_count = meta.total_episodes
        committed = {self.root / meta.get_data_file_path(i) for i in range(durable_count)}
        committed.update(
            self.root / meta.get_video_file_path(i, key)
            for i in range(durable_count) for key in meta.video_keys
        )
        for folder in ("images", "data", "videos", ".resume_quarantine"):
            self._require_unlinked_path(self.root / folder)
        next_table = self.root / meta.get_data_file_path(durable_count)
        backup = self._quarantine_artifact(next_table) if next_table.is_file() else None
        try:
            _check_training_tables(meta, durable_count)
        except BaseException:
            if backup is not None:
                self._check_write_target(next_table)
                backup.rename(next_table)
            raise
        if backup is not None:
            print(f"[LeRobotRecorder] Quarantined non-durable episode artifact {next_table} -> {backup}")

        next_paths = {
            self.root / meta.get_video_file_path(durable_count, key) for key in meta.video_keys
        }
        candidates = [path for path in next_paths if path.is_file()]
        for camera in (self.root / "images").glob("*"):
            self._require_unlinked_path(camera)
            candidates.extend(camera.glob("episode_*"))
        candidates += list((self.root / "data").glob("chunk-*/episode_*.parquet"))
        candidates += list((self.root / "videos").glob("chunk-*/*/episode_*.mp4"))

        for path in dict.fromkeys(candidates):
            if path in committed:
                continue
            stem = path.name.removesuffix(".parquet").removesuffix(".mp4")
            index_text = stem.removeprefix("episode_")
            if path not in next_paths and (not re.fullmatch("[0-9]+", index_text) or int(index_text) < durable_count):
                continue
            quarantine_path = self._quarantine_artifact(path)
            print(
                f"[LeRobotRecorder] Quarantined non-durable episode artifact "
                f"{path} -> {quarantine_path}"
            )

    def _get_default_bimanual_features(self, image_downsample_factor: int = 1) -> dict:
        """Return default feature definitions for the bimanual YAM robot.

        The recorded image resolution is the camera sensor resolution
        (``self._base_width`` x ``self._base_height``) divided by
        ``image_downsample_factor``.

        Args:
            image_downsample_factor: Spatial downsampling factor applied to the sensor
                resolution (1 = record at the sensor resolution).
        """
        base_width, base_height = self._base_width, self._base_height
        width = base_width // image_downsample_factor
        height = base_height // image_downsample_factor

        def make_image_feature(fps: float = 30.0):
            """Build video feature descriptor for a single RGB camera."""
            return {
                "dtype": "video",
                "shape": [height, width, 3],
                "names": ["height", "width", "channels"],
                "video_info": {
                    "video.height": height,
                    "video.width": width,
                    "video.codec": "libx264",
                    "video.pix_fmt": "yuv420p",
                    "video.is_depth_map": False,
                    "video.fps": fps,
                    "video.channels": 3,
                    "has_audio": False,
                },
            }

        return {
            "action": {
                "dtype": "float32",
                "shape": (14,),
                "names": [
                    "left_joint1.pos", "left_joint2.pos", "left_joint3.pos",
                    "left_joint4.pos", "left_joint5.pos", "left_joint6.pos",
                    "left_finger.pos",
                    "right_joint1.pos", "right_joint2.pos", "right_joint3.pos",
                    "right_joint4.pos", "right_joint5.pos", "right_joint6.pos",
                    "right_finger.pos",
                ]
            },
            "observation.state": {
                "dtype": "float32",
                "shape": (14,),
                "names": [
                    "left_joint1.pos", "left_joint2.pos", "left_joint3.pos",
                    "left_joint4.pos", "left_joint5.pos", "left_joint6.pos",
                    "left_finger.pos",
                    "right_joint1.pos", "right_joint2.pos", "right_joint3.pos",
                    "right_joint4.pos", "right_joint5.pos", "right_joint6.pos",
                    "right_finger.pos",
                ]
            },
            # One RGB video feature per configured camera (key from the robot config).
            **{f"observation.images.{self._robot_spec.camera_lerobot_key(name)}": make_image_feature(self.fps)
               for name in self._robot_spec.camera_names},
        }

    def _check_unfinished_replay(self, env_id: int | None = None) -> None:
        slots = self._replay_episode_buffers or {0: self.dataset.episode_buffer}
        buffers = slots.values() if env_id is None else (slots.get(env_id, {}),)
        if not self._pending_saves and any("size" in buffer and buffer["size"] for buffer in buffers):
            self._raise_if_save_failed()
            self._check_replay_encodes(wait=False)
            raise RuntimeError("Save the unfinished replay episode or close the recorder before continuing")

    def start_recording(self):
        """Open a recording session and clear all per-environment frame buffers.

        Frames are buffered separately per environment so that parallel data
        generation (one independent trial per environment) can be de-interleaved
        into separate episodes. The session remains open across per-environment
        episode saves. Finish any flushed replay episode before restarting.
        """
        self._check_unfinished_replay()
        for frames in self._episode_frames.values():
            if isinstance(frames, DiskFrameBuffer):
                frames.close()
        self._recording_active = True
        self._episode_frames = {}        # env_id -> list[frame dict]
        self._episode_frame_index = {}   # env_id -> frames seen this episode
        self._replay_episode_buffers = {}
        print(f"[LeRobotRecorder] Started recording (next episode index {self._episode_count})")

    def start_streamed_replay_batch(self, env_ids: Sequence[int]) -> None:
        """Reserve ordered dataset episodes for simultaneously rendered environments.

        Args:
            env_ids (Sequence[int]): Distinct environment slots in output episode order.
                Every reserved episode must contain frames and be saved in this order.
        """
        if self._frame_spool is not None:
            raise ValueError("Disk spooling and streamed replay are separate modes")
        if self._replay_episode_buffers:
            raise RuntimeError("Save the current replay batch before starting another")
        if not env_ids or len(set(env_ids)) != len(env_ids):
            raise ValueError("Replay environment slots must be nonempty and distinct")
        self.start_recording()
        self._replay_episode_buffers = {
            env_id: self.dataset.create_episode_buffer(episode_index=self._episode_count + index)
            for index, env_id in enumerate(env_ids)
        }

    def enable_disk_buffering(self) -> None:
        """Use temporary disk files for RGB/action frames before recording starts.

        Serialized values remain lossless. Native LeRobot export and encoding
        run after each successful episode, with a bounded image-writer queue.
        Existing callers retain in-memory recording unless they opt in.
        """
        if self._recording_active:
            raise RuntimeError("Configure disk buffering before starting recording")
        if self._frame_spool is None:
            root = self.root.resolve(strict=True) if self.root.name == ".." else self.root
            self._frame_spool = tempfile.TemporaryDirectory(
                prefix="lerobot_frames_", dir=root.parent.resolve(strict=True)
            )
        print(f"[LeRobotRecorder] Disk frame buffering: {self._frame_spool.name}")

    def is_recording(self) -> bool:
        """Return True while a recording session is open."""
        return self._recording_active

    def _ensure_env_buffer(self, env_id: int) -> None:
        """Create the frame buffer and frame counter for ``env_id`` if absent."""
        if env_id not in self._episode_frames:
            self._episode_frames[env_id] = (
                DiskFrameBuffer(Path(self._frame_spool.name)) if self._frame_spool else []
            )
            self._episode_frame_index[env_id] = 0

    def _reset_env_buffer(self, env_id: int) -> None:
        """Clear one environment's frame buffer and reset its frame counter."""
        frames = self._episode_frames.pop(env_id, None)
        if isinstance(frames, DiskFrameBuffer):
            frames.close()
        self._episode_frame_index.pop(env_id, None)

    def record_frame(self, obs_dict: Mapping[str, object], action: torch.Tensor, env_ids: Sequence[int] | None = None) -> None:
        """Buffer one ``(observation_t, action_t)`` frame per environment.

        Each environment's slice is appended to that environment's own episode
        buffer, so concurrent trials in different environments stay separate.
        The caller must invoke this before advancing physics with ``action``;
        observations returned by that step are ``observation_{t+1}`` and must
        be paired with the following action instead.

        Args:
            obs_dict: Current pre-step observation dict from the environment. The consumed entries
                (``left_arm_joint_pos``, ``right_arm_joint_pos``, the gripper states,
                and the camera RGB tensors) are batched with a leading environment
                dimension, i.e. shape ``(num_envs, ...)``.
            action: Action tensor of shape ``(num_envs, width)`` (default width 14). A flat action
                is treated as a single environment.
            env_ids (Sequence[int] | None): Slots to record from the full observation
                and action batches. None records all slots.
        """
        if not self._recording_active:
            return

        policy_obs = obs_dict.get("policy", obs_dict)
        # Transfer each observation batch once, independently of the slot count.
        policy_obs = {
            key: value.detach().cpu().numpy() if isinstance(value, torch.Tensor) else value
            for key, value in policy_obs.items() if key in self._observation_keys
        }

        shape = np.shape(action)
        num_envs = 1 if len(shape) == 1 else shape[0]
        actions_np = None
        if "action" in self.dataset.features:
            values = action.detach().cpu().numpy() if isinstance(action, torch.Tensor) else np.asarray(action)
            actions_np = values[None, :] if values.ndim == 1 else values

        for env_id in range(num_envs) if env_ids is None else env_ids:
            self._ensure_env_buffer(env_id)
            # Drop the first N frames of each episode.
            if self._episode_frame_index[env_id] < self._discard_first_n_frames:
                self._episode_frame_index[env_id] += 1
                continue
            self._episode_frames[env_id].append(self._build_frame(policy_obs, actions_np, env_id))
            self._episode_frame_index[env_id] += 1

    def _build_frame(self, policy_obs: dict, actions_np: np.ndarray | None, env_id: int) -> dict:
        """Build one LeRobot frame dict for a single environment.

        Args:
            policy_obs: The ``policy`` observation group, batched over environments.
            actions_np: Batched actions, or None if the dataset omits actions.
            env_id: Environment index whose slice is extracted.

        Returns:
            A frame with numeric and RGB data, or a partial frame with a shape error.
        """
        frame = {}
        if actions_np is not None:
            frame["action"] = actions_np[env_id].copy()

        def _env_slice(value):
            if value is None:
                return None
            if isinstance(value, torch.Tensor):
                value = value.cpu().numpy()
            else:
                value = np.asarray(value)
            return value[env_id] if value.ndim >= 1 else value

        left_joint_pos = _env_slice(policy_obs.get("left_arm_joint_pos"))
        right_joint_pos = _env_slice(policy_obs.get("right_arm_joint_pos"))
        left_gripper = _env_slice(policy_obs.get("left_gripper_state"))
        right_gripper = _env_slice(policy_obs.get("right_gripper_state"))

        target = self._storage_dtypes.get("observation.state")
        if target is not None and left_joint_pos is not None and right_joint_pos is not None:
            if self._bimanual_state:
                arms = left_joint_pos.shape, right_joint_pos.shape
                grippers = getattr(left_gripper, "shape", None), getattr(right_gripper, "shape", None)
                if not (
                    arms == ((7,), (7,)) and grippers == (None, None)
                    or arms == ((6,), (6,)) and grippers[0] in ((), (1,)) and grippers[1] in ((), (1,))
                ):
                    frame["_shape_error"] = (
                        "observation.state", f"has arms {arms} and grippers {grippers}. "
                        "Expected two (7,) arms or two (6,) arms with one scalar or (1,) gripper each",
                    )
                    return frame
            join_dtype = object if target.kind in "iu" else None
            if left_gripper is not None and right_gripper is not None:
                state = np.concatenate([
                    left_joint_pos,
                    left_gripper if left_gripper.ndim >= 1 else [left_gripper],
                    right_joint_pos,
                    right_gripper if right_gripper.ndim >= 1 else [right_gripper],
                ], dtype=join_dtype)
            else:
                state = np.concatenate([left_joint_pos, right_joint_pos], dtype=join_dtype)
            frame["observation.state"] = state

        image_keys = self._image_keys.items()

        for src_key, dst_key in image_keys:
            if dst_key in self._camera_sizes and src_key in policy_obs:
                img = policy_obs[src_key]
                if isinstance(img, torch.Tensor):
                    img = img.cpu().numpy()
                else:
                    img = np.asarray(img)
                if img.ndim == 4:
                    img = img[env_id]
                factor = self._image_downsample_factor
                if img.ndim != 3 or img.shape[2] != 3 or min(img.shape[:2]) < factor:
                    height, width = self._camera_sizes[dst_key]
                    frame["_shape_error"] = (
                        dst_key, f"has input shape {img.shape}. Expected {width}x{height} RGB after downsampling by {factor}",
                    )
                    return frame
                if img.dtype != np.uint8:
                    if img.max() <= 1.0:
                        img = (img * 255).astype(np.uint8)
                    else:
                        img = img.astype(np.uint8)
                if self._image_downsample_factor > 1:
                    h, w = img.shape[:2]
                    new_h = h // self._image_downsample_factor
                    new_w = w // self._image_downsample_factor
                    img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
                frame[dst_key] = img.copy()

        return frame

    def flush_replay_frames(
        self,
        *,
        wait_for_images: bool = True,
        max_pending_images: int = 240,
        env_ids: Sequence[int] | None = None,
    ) -> None:
        """Write replay RGB frames with one shared, bounded image-writer queue.

        Keep the trailing discard window in memory. LeRobot writes images to
        disk and retains only paths and low-dimensional values in its buffer.
        A replay loop can leave the image writer running while it renders the
        next batch, but waits once its queue reaches ``max_pending_images``.

        Args:
            wait_for_images (bool): Drain pending writes before returning.
            max_pending_images (int): Queue threshold checked before each frame;
                one frame's camera images may exceed it before the next check.
            env_ids (Sequence[int] | None): Slots to flush. None selects all reserved
                replay slots, or slot zero for single-environment replay.
        """
        self._check_replay_encodes(wait=False)
        if self._frame_spool is not None:
            raise ValueError("Disk buffering and streamed replay are separate recording modes")
        self.wait_for_pending_saves()
        self._raise_if_save_failed()
        buffers = self._replay_episode_buffers
        if not buffers and any(frames for env_id, frames in self._episode_frames.items() if env_id != 0):
            new_frames = len(self._episode_frames.get(0, ())) > self._discard_last_n_frames
            if new_frames or not self.dataset.episode_buffer["size"] or env_ids is None or tuple(env_ids) != (0,):
                raise ValueError("Streaming replay supports one environment at a time")
        if max_pending_images < 1:
            raise ValueError("max_pending_images must be positive")
        slots = list(buffers) if buffers else [0]
        if env_ids is not None:
            slots = list(env_ids)
        previous_buffer = self.dataset.episode_buffer
        for env_id in slots:
            buffer = buffers[env_id] if buffers else previous_buffer
            initial_size = buffer["size"]
            frames = self._episode_frames.get(env_id, [])
            try:
                if buffers:
                    self.dataset.episode_buffer = buffers[env_id]
                elif env_id != 0:
                    raise ValueError("Reserve batched replay slots before flushing")
                count = max(0, len(frames) - self._discard_last_n_frames)
                for index in range(count):
                    writer = getattr(self.dataset, "image_writer", None)
                    if writer is not None:
                        try:
                            full = writer.queue.qsize() >= max_pending_images
                        except (AttributeError, NotImplementedError):
                            full = True
                        if full:
                            self.dataset._wait_image_writer()
                    self._add_checked_frame(frames[index], first_in_flush=index == 0)
            except ValueError as exc:
                if self.dataset.flush_failed:
                    traceback.clear_frames(exc.__traceback__)
                    self.wait_for_pending_replay_encodes()
                raise
            finally:
                self.dataset.episode_buffer = previous_buffer
                del frames[:buffer["size"] - initial_size]
                del frames
        # Bound both the recorder buffer and the asynchronous PNG writer queue.
        # Bound the writer queue even when its size is unavailable.
        should_wait = wait_for_images
        image_writer = getattr(self.dataset, "image_writer", None)
        if not should_wait and image_writer is not None:
            try:
                should_wait = image_writer.queue.qsize() >= max_pending_images
            except (AttributeError, NotImplementedError):
                should_wait = True
        if should_wait:
            self.dataset._wait_image_writer()

    def save_streamed_replay_episode(self, max_pending_video_encodes: int = 1, *, env_id: int = 0) -> bool:
        """Finish a streamed replay episode and queue video encoding.

        Episode table/metadata writes stay synchronous and ordered. Video encoding
        and removal of that episode's temporary PNGs run in one background worker,
        overlapping with rendering of the next episode. The bounded pending count
        limits local scratch to approximately the active batch plus the episodes
        being encoded.

        Args:
            max_pending_video_encodes (int): Maximum queued/computing episode encodes.
            env_id (int): Reserved slot to save, in reservation order. Batched replay
                holds at most one batch plus pending encodes in temporary PNG files.
        """
        self._check_replay_encodes(max_pending_video_encodes, wait=False)
        buffers = self._replay_episode_buffers
        if buffers and (env_id not in buffers or buffers[env_id]["episode_index"] != self._episode_count):
            raise ValueError("Save replay slots in their reserved episode order")
        self.flush_replay_frames(wait_for_images=True, env_ids=[env_id])
        if buffers:
            self.dataset.episode_buffer = buffers[env_id]
        count = self.dataset.episode_buffer["size"]
        if not count:
            if buffers:
                raise ValueError("Reserved replay episode has no retained frames")
            self._reset_env_buffer(0)
            return False
        self._check_camera_images()
        self._check_replay_encodes(max_pending_video_encodes)
        episode_buffer = self.dataset.episode_buffer
        episode_index = int(episode_buffer["episode_index"])
        try:
            self._save_checked_episode(episode_index, encode_videos=False)
            self._episode_count += 1
            buffers.pop(env_id, None)
            self._reset_env_buffer(env_id)
            self._queue_replay_episode_encode(episode_index)
            print(f"[LeRobotRecorder] Saved streamed replay episode {episode_index} ({count} frames); queued video encoding")
            return True
        except BaseException as exc:
            meta = self.dataset.meta
            metadata_advanced = meta.total_episodes > episode_index
            if not metadata_advanced and "size" in episode_buffer:
                if isinstance(exc, ValueError) and self.dataset.flush_failed:
                    self.wait_for_pending_replay_encodes()
                raise
            self._replay_save_error = exc
            origin = traceback.extract_tb(exc.__traceback__, limit=-1)[0]
            exc.add_note(f"Streamed replay save failed for episode {episode_index} at {origin.filename}:{origin.lineno}")
            self._replay_origin = None, exc.__context__
            if metadata_advanced and self._episode_count == episode_index:
                try:
                    self._check_saved_metadata(meta)
                except Exception as check:
                    exc.add_note(f"Cannot verify saved metadata: {_error_details(check)}")
                else:
                    self._episode_count = len(meta.episodes)
            self._reap_replay_encodes(max_pending=1)
            raise

    def _reap_replay_encodes(self, max_pending: int | None) -> BaseException | None:
        pending = self._pending_replay_encodes
        while pending and (pending[0].done() or (max_pending is not None and len(pending) >= max_pending)):
            error = pending[0].exception()
            if error is not None:
                if self._replay_origin[0] is None:
                    self._replay_origin = error.__traceback__, error.__context__
                if self._replay_save_error is not None:
                    details = _error_details(error)
                    error.add_note(f"Replay save also failed: {_error_details(self._replay_save_error)}")
                    self._replay_save_error.add_note(f"Replay encode also failed: {details}")
                    self._replay_save_error = None
                return error
            pending.popleft()
        return self._replay_save_error

    def _check_replay_encodes(self, max_pending: int = 1, *, wait: bool = True) -> None:
        if max_pending < 1:
            raise ValueError("max_pending_video_encodes must be at least 1")
        if (error := self._reap_replay_encodes(max_pending if wait else None)) is not None:
            if sys.exception() is error:
                raise
            origin, error.__context__ = self._replay_origin
            raise error.with_traceback(origin)

    def _queue_replay_episode_encode(self, episode_index: int) -> None:
        previous = next(reversed(self._pending_replay_encodes), None)
        registered = False
        handoff = Lock()

        def encode() -> bool:
            with handoff:
                if not registered:
                    return False
            if previous is not None and (previous.exception() is not None or not previous.result()):
                return False
            self.encode_replay_episode_and_cleanup(episode_index)
            return True

        with handoff:
            if self._replay_encode_executor is None:
                self._replay_encode_executor = ThreadPoolExecutor(max_workers=1)
            future = self._replay_encode_executor.submit(encode)
            self._pending_replay_encodes.append(future)
            registered = True

    def _check_camera_sequence(self, episode_index: int, key: str, expected_frames: int, *, sync: bool = False) -> None:
        height, width = self._camera_sizes[key]
        image_dir = self.dataset._get_image_file_path(episode_index, key, 0).parent
        self._require_unlinked_path(image_dir)
        image_count = sum(1 for _ in image_dir.glob("frame_*.png"))
        for frame_index in range(expected_frames):
            path = self.dataset._get_image_file_path(episode_index, key, frame_index)
            if path.is_symlink():
                raise OSError(f"Unsafe camera image symlink: {path}")
            image = None
            try:
                with _report_io_path(path), _open_regular_file(path) as image:
                    data = image.read()
                    if sync:
                        _sync_file(image.fileno(), path)
            except FileNotFoundError as exc:
                if image is not None:
                    raise
                raise OSError(f"Missing {path}, PNGs {image_count}/{expected_frames}") from exc
            self._check_camera_png(data, path, height, width)
        if image_count != expected_frames:
            raise OSError(f"{image_dir} has PNGs {image_count}/{expected_frames}")
        if sync:
            for directory in (image_dir, image_dir.parent, image_dir.parent.parent):
                _sync_directory(directory)

    @staticmethod
    def _check_camera_png(data: bytes, path: Path, height: int, width: int) -> None:
        header = b"\x89PNG\r\n\x1a\n\0\0\0\rIHDR"
        if len(data) < 26 or not data.startswith(header):
            raise OSError(f"Invalid PNG header in {path}: {data[:26]!r}")
        w, h, depth, color = struct.unpack_from(">IIBB", data, len(header))
        if (w, h, depth, color) != (width, height, 8, 2):
            raise OSError(f"{path} is {w}x{h}, {depth}-bit color type {color}. Expected {width}x{height} 8-bit RGB")
        if not data.endswith(b"\0\0\0\0IEND\xae\x42\x60\x82"):
            raise OSError(f"Incomplete camera image: {path}")
        try:
            frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
        except cv2.error as exc:
            raise OSError(f"Cannot decode camera image {path}: {exc}") from exc
        if frame is None or frame.dtype != np.uint8 or frame.shape != (height, width, 3):
            actual = "no pixels" if frame is None else f"{frame.shape} {frame.dtype}"
            raise OSError(f"Cannot decode {path} as a {width}x{height} 8-bit RGB image. Got {actual}")

    @staticmethod
    def check_camera_video(dataset: LeRobotDataset, path: Path, key: str, expected_frames: int) -> tuple[np.ndarray, Fraction]:
        """Validate the video and return exact timestamps as integer ticks and seconds per tick."""
        import av

        height, width = dataset.meta.features[key]["shape"][:2]
        fps = Fraction(str(dataset.fps))
        tolerance_s = Fraction(str(dataset.tolerance_s))
        try:
            with av.open(str(path)) as video:
                streams = len(video.streams.video), len(video.streams.audio)
                if streams != (1, 0):
                    raise _InvalidCameraVideo(f"Video and audio stream counts {streams} in {path}, expected (1, 0)")
                stream = video.streams.video[0]
                if stream.codec_context is None:
                    raise RuntimeError(f"No decoder available for {path}")
                brand = video.metadata.get("major_brand")
                if "mp4" not in video.format.name.split(",") or brand not in ("isom", "mp41", "mp42"):
                    raise _InvalidCameraVideo(f"Expected MP4 in {path}, got {video.format.name} with brand {brand!r}")
                if stream.frames != expected_frames:
                    raise _InvalidCameraVideo(f"Video {path} reports {stream.frames}/{expected_frames} frames")
                rate = stream.average_rate
                if rate != _ffmpeg_rate(dataset.fps):
                    raise _InvalidCameraVideo(f"Video {path} has {rate} fps, expected {dataset.fps}")
                codec = stream.codec_context.name
                stream.codec_context.options = {"err_detect": "explode"}
                ticks: list[int] = []
                for decoded, frame in enumerate(video.decode(stream)):
                    if frame.is_corrupt:
                        raise _InvalidCameraVideo(f"Corrupt frame {decoded} in {path}")
                    if codec != "h264" or frame.format.name != "yuv420p":
                        raise _InvalidCameraVideo(f"Unexpected {codec} {frame.format.name} in {path}, expected h264 yuv420p")
                    if (frame.height, frame.width) != (height, width):
                        raise _InvalidCameraVideo(f"{path} frame {decoded} is {frame.width}x{frame.height}, expected {width}x{height}")
                    pts_s = None if frame.pts is None or frame.time_base is None else frame.pts * frame.time_base
                    expected_s = Fraction(decoded, fps)
                    if frame.time_base != stream.time_base:
                        raise _InvalidCameraVideo(f"{path} frame {decoded} time base {frame.time_base}, expected {stream.time_base}")
                    if pts_s is None or abs(pts_s - expected_s) >= tolerance_s:
                        raise _InvalidCameraVideo(f"{path} frame {decoded} timestamp {pts_s} s, expected {expected_s} s")
                    ticks.append(frame.pts)
                if len(ticks) != expected_frames:
                    raise _InvalidCameraVideo(f"Decoded {len(ticks)}/{expected_frames} frames from {path}")
                return np.asarray(ticks), Fraction(stream.time_base)
        except (av.error.InvalidDataError, av.error.EOFError) as exc:
            raise _InvalidCameraVideo(f"Cannot decode camera video {path}: {exc}") from exc
        except (OSError, av.FFmpegError) as exc:
            raise RuntimeError(f"Cannot read camera video {path}: {exc}") from exc

    def _check_video_links(self, video: Path, saved: os.stat_result) -> None:
        if saved.st_nlink > 1 and self._checked_video_links.get(video.resolve()) != _file_state(saved):
            with self._metadata_write_lock:
                self._check_live_media(self.dataset.meta)

    def _check_episode_for_cleanup(self, episode_index: int, first_index: int) -> dict[Path, os.stat_result]:
        media = {}
        meta = self.dataset.meta
        expected_rows = meta.episodes[episode_index]["length"]
        timestamps_s = {}
        for key in meta.video_keys:
            video = self.root / meta.get_video_file_path(episode_index, key)
            self._require_unlinked_path(video)
            if not video.is_file():
                raise ValueError(f"Missing or invalid camera video: {video}")
            saved = video.stat()
            media[video] = saved
            self._check_video_links(video, saved)
            timestamps_s[key] = self.check_camera_video(self.dataset, video, key, expected_rows)
            self._verified_videos.add(video)
        path, state = self._check_episode_rows(episode_index, timestamps_s, first_index)
        media[path] = state
        return media

    def _check_embedded_images(
        self, meta: LeRobotDatasetMetadata, episode_index: int, snapshot: tuple[os.stat_result, bytes] | None = None,
    ) -> None:
        image_keys = meta.image_keys
        if not image_keys:
            return

        import pyarrow as pa
        import pyarrow.parquet as pq
        from datasets import Features, Image
        from lerobot.common.datasets.utils import DEFAULT_IMAGE_PATH

        def image_path(key: str, frame: int) -> Path:
            return self.root / DEFAULT_IMAGE_PATH.format(
                episode_index=episode_index, image_key=key, frame_index=frame,
            )

        path = self._require_episode_table(meta, episode_index)
        images_with_sources = set()
        for key in meta.camera_keys:
            folder = image_path(key, 0).parent
            self._require_unlinked_path(folder)
            if key in image_keys and folder.exists():
                images_with_sources.add(key)
        saved, digest = snapshot or _media_digest(path)
        state = _file_state(saved), digest
        if self._checked_image_tables.get(path) == state and not images_with_sources:
            return
        rows = 0
        try:
            with _open_regular_file(path) as source, pq.ParquetFile(source) as table:
                features = Features.from_arrow_schema(table.schema_arrow)
                for key in image_keys:
                    feature = features.get(key)
                    if not isinstance(feature, Image) or feature.decode is not True or feature.mode not in (None, "RGB"):
                        raise ValueError(f"{key} must decode to RGB, got {feature!r}")
                for batch in table.iter_batches(columns=image_keys, batch_size=16):
                    for key in image_keys:
                        height, width = self._camera_sizes[key]
                        for frame, image in enumerate(batch.column(key), rows):
                            png = image_path(key, frame)
                            data = image["bytes"].as_py() if image.is_valid else None
                            if not data:
                                raise ValueError(f"Missing embedded image bytes for {png}")
                            self._check_camera_png(data, png, height, width)
                            try:
                                with features[key].decode_example({"bytes": data, "path": None}) as decoded:
                                    if decoded.size != (width, height) or decoded.mode != "RGB":
                                        raise ValueError(
                                            f"{png} decodes to {decoded.width}x{decoded.height} {decoded.mode}, "
                                            f"expected {width}x{height} RGB"
                                        )
                            except (OSError, SyntaxError) as exc:
                                raise ValueError(f"Cannot decode embedded image {png}: {exc}") from exc
                            if key not in images_with_sources:
                                continue
                            try:
                                with _open_regular_file(png) as source_png:
                                    if source_png.read() != data:
                                        raise ValueError(f"Embedded image differs from {png}")
                            except FileNotFoundError:
                                continue
                    rows += batch.num_rows
        except (OSError, ValueError, KeyError, TypeError, AttributeError, pa.ArrowException) as exc:
            _raise_io_error(path, exc)
            raise ValueError(f"Cannot read embedded images from {path}: {exc}") from exc
        self._checked_image_tables[path] = state

    @staticmethod
    def _check_rows(
        detail: str, start: int, actual: np.ndarray, expected: int | float | np.ndarray, matches: np.ndarray,
    ) -> None:
        if matches.all():
            return
        first = int(matches.argmin())
        target = expected[first] if isinstance(expected, np.ndarray) else expected
        raise ValueError(f"row {start + first}: {actual[first]}, expected {target}. {detail}")

    def _check_timestamp_spacing(self, episode_index: int, start: int, times_s: np.ndarray) -> None:
        if len(times_s) < 2:
            return
        limit_s = self.dataset.tolerance_s
        floating = times_s.dtype.kind == "f"
        times_s = times_s.astype(np.float64 if floating else np.int64, copy=False)
        gaps_s = np.diff(times_s)
        step_s = 1 / self.dataset.fps
        errors_s = np.abs(gaps_s - step_s)
        matches = errors_s <= limit_s
        for i in np.flatnonzero(np.abs(errors_s - limit_s) <= 4 * np.spacing(step_s + limit_s)):
            gap_s = Fraction(times_s[i + 1].item()) - Fraction(times_s[i].item())
            matches[i] = abs(gap_s - 1 / Fraction(str(self.dataset.fps))) <= Fraction(str(limit_s))
        self._check_rows(
            f"Wrong timestamp spacing for episode {episode_index}",
            start + 1, gaps_s, step_s, matches,
        )
        reader_gaps_s = np.diff(times_s.astype(np.float32, copy=False)) if floating else gaps_s.astype(np.float32)
        reader_step_s = np.float32(step_s)
        self._check_rows(f"Wrong timestamp spacing for episode {episode_index} in LeRobot (float32)",
                         start + 1, reader_gaps_s, float(reader_step_s), np.abs(reader_gaps_s - reader_step_s) <= limit_s)

    def _check_episode_rows(
        self, episode_index: int, timestamps_s: dict[str, tuple[np.ndarray, Fraction]], first_index: int, *, rebuilding: bool = False,
    ) -> tuple[Path, os.stat_result]:
        import pyarrow as pa
        import pyarrow.parquet as pq

        meta = self.dataset.meta
        expected_rows = meta.episodes[episode_index]["length"]
        path = self._require_episode_table(meta, episode_index)
        rows = 0
        previous_s = np.empty(0, dtype=np.float32)
        rate = _ffmpeg_rate(self.dataset.fps) if rebuilding else None
        image_keys = meta.image_keys
        tasks = meta.episodes[episode_index].get("tasks", [])
        task_source = f"episode {episode_index} in {self.root / 'meta/episodes.jsonl'}"
        valid = isinstance(tasks, list) and all(isinstance(task, str) for task in tasks)
        declared = {i for i, task in meta.tasks.items() if task in tasks} if valid else set()
        if not declared or len(declared) != len(tasks):
            raise ValueError(f"Invalid tasks for {task_source} (table {path}): {tasks!r}")
        used: set[int] = set()
        try:
            with _open_regular_file(path) as source, pq.ParquetFile(source) as table:
                state = os.fstat(source.fileno())
                if image_keys and self._checked_image_tables[path][0] != _file_state(state):
                    raise ValueError(f"Embedded image table changed after validation: {path}")
                self._check_table_schema(meta, path, table.schema_arrow)
                columns = [name for name in table.schema_arrow.names if name not in image_keys]
                for batch in table.iter_batches(columns=columns):
                    for name, column in zip(batch.schema.names, batch.columns, strict=True):
                        if isinstance(column, pa.FixedSizeListArray) and not column.null_count:
                            values, width = column.flatten(), column.type.list_size
                        else:
                            values, width = column, 1
                        if values.null_count:
                            row = rows + values.is_null().index(True).as_py() // width
                            raise ValueError(f"row {row}: Null value in {name} for episode {episode_index}")
                        if pa.types.is_floating(values.type):
                            finite = np.isfinite(values.to_numpy())
                            if not finite.all():
                                position = int(finite.argmin())
                                raise ValueError(
                                    f"row {rows + position // width}: Nonfinite value "
                                    f"in {name} for episode {episode_index}: {values[position].as_py()}"
                                )
                    frames = np.arange(rows, rows + batch.num_rows)
                    episodes = batch.column("episode_index").to_numpy()
                    self._check_rows(
                        f"Wrong episode_index for episode {episode_index}",
                        rows, episodes, episode_index, episodes == episode_index,
                    )
                    indices = batch.column("frame_index").to_numpy()
                    self._check_rows(
                        f"Wrong frame_index for episode {episode_index}",
                        rows, indices, frames, indices == frames,
                    )
                    indices = batch.column("index").to_numpy()
                    expected_indices = frames + first_index
                    self._check_rows(
                        f"Wrong index for episode {episode_index}",
                        rows, indices, expected_indices, indices == expected_indices,
                    )
                    task_indices = batch.column("task_index")
                    used.update(task_indices.unique().to_pylist())
                    if not used <= declared:
                        first = next(i for i, task in enumerate(task_indices.to_numpy()) if task not in declared)
                        raise ValueError(
                            f"row {rows + first}: {task_indices[first].as_py()}, expected one of {sorted(declared)}. "
                            f"Wrong task_index for episode {episode_index}"
                        )
                    times_s = batch.column("timestamp").to_numpy()
                    self.dataset.check_times(
                        f"Wrong timestamp for episode {episode_index}",
                        rows, times_s, frames, 1 / Fraction(str(meta.fps)), video=False,
                    )
                    self._check_timestamp_spacing(
                        episode_index, rows - len(previous_s), np.concatenate((previous_s, times_s)) if rows else times_s,
                    )
                    previous_s = times_s[-1:]
                    if rate is not None:
                        self.dataset.check_times(
                            f"Video timestamp mismatch for episode {episode_index} rebuilt at {rate} fps",
                            rows, times_s, frames, 1 / rate, video=True,
                        )
                    for key, (ticks, step_s) in timestamps_s.items():
                        batch_ticks = ticks[rows:rows + batch.num_rows]
                        detail = f"Video timestamp mismatch for episode {episode_index} camera {key}"
                        if len(batch_ticks) != len(times_s):
                            raise ValueError(f"{len(ticks)} timestamps for {table.metadata.num_rows} rows. {detail}")
                        self.dataset.check_times(detail, rows, times_s, batch_ticks, step_s, video=True)
                    rows += batch.num_rows
        except (OSError, ValueError, KeyError, pa.ArrowException) as exc:
            _raise_io_error(path, exc)
            raise ValueError(f"Cannot read dataset media {path}: {exc}") from exc
        if rows != expected_rows:
            raise ValueError(f"Dataset media {path} has {rows} rows, expected {expected_rows}")

        if used != declared:
            raise ValueError(f"Missing task_index {sorted(declared - used)} in {path} declared by {task_source}")
        return path, state

    def _check_saved_metadata(
        self, meta: "LeRobotDatasetMetadata", *, sync: bool = False, check_stats: bool = False,
        replay_media: dict[Path, os.stat_result] | None = None,
    ) -> dict[Path, os.stat_result]:
        from lerobot.common.datasets.utils import flatten_dict

        info, stats = self.root / "meta/info.json", self.root / "meta/stats.json"
        episodes, tasks = self.root / "meta/episodes.jsonl", self.root / "meta/tasks.jsonl"
        self._check_metadata_targets()
        with ExitStack() as stack:
            files = {path: stack.enter_context(_open_regular_file(path)) for path in (info, episodes, tasks)}
            if (check_stats or sync) and (meta.stats or stats.exists()):
                files[stats] = stack.enter_context(_open_regular_file(stats))
            states = {path: os.fstat(source.fileno()) for path, source in files.items()}
            if stats in files:
                saved_stats = _metadata_record(stats, files[stats].read())
                _check_stat_fields(stats, meta)
                for feature, fields in saved_stats.items():
                    loaded = (meta.stats or {}).get(feature)
                    if not isinstance(fields, dict) or not loaded or fields.keys() != loaded.keys():
                        raise ValueError(f"{stats} feature {feature!r} does not match loaded statistics")
                saved = flatten_dict(saved_stats)
                expected = flatten_dict(meta.stats or {})
                if saved.keys() != expected.keys():
                    raise ValueError(f"{stats} does not match loaded statistics")
                for key, value in expected.items():
                    try:
                        if not _numeric_stat(saved[key]):
                            raise ValueError("Expected numeric values")
                        actual = torch.tensor(saved[key])
                        if not torch.isfinite(actual).all():
                            raise ValueError(f"Expected finite values, got {saved[key]}")
                    except (TypeError, ValueError, RuntimeError, OverflowError) as exc:
                        raise ValueError(f"Invalid statistic {key} in {stats}: {exc}") from exc
                    if not torch.equal(actual, value):
                        raise ValueError(f"Statistic {key} in {stats} does not match loaded statistics")
            saved_info = _metadata_record(info, files[info].read())
            if not _same_info(saved_info, meta.info, meta.camera_keys):
                raise ValueError(f"{info} does not match loaded metadata")
            records = files[episodes]
            count = 0
            replay = replay_media is not None
            if replay:
                history = records.read()
                prefix, count = self._verified_episode_history
                if prefix and not prefix.endswith(b"\n") and history != prefix:
                    prefix += b"\n"
                if not history.startswith(prefix):
                    prefix, count = b"", 0
                records = BytesIO(history[len(prefix):])
            rows = [_metadata_record(episodes, data, i) for i, data in enumerate(records, count + 1)]
            total = count + len(rows)
            if total != meta.total_episodes:
                raise ValueError(f"{episodes} has {total} entries, expected {meta.total_episodes} from {info}")
            if json.dumps(rows, sort_keys=True) != json.dumps(meta.episodes[count:], sort_keys=True):
                raise ValueError(f"{episodes} does not match loaded episodes")
            if _read_task_map(tasks, files[tasks]) != meta.tasks:
                raise ValueError(f"{tasks} does not match loaded tasks")
            if replay_media is not None:
                self._check_replay_media(replay_media)
            if sync:
                for path, source in files.items():
                    _sync_file(source.fileno(), path)
        if replay:
            self._verified_episode_history = history, total
        return states

    def _episode_sources(self, episodes: range) -> dict[Path, tuple[int, str, os.stat_result]]:
        meta = self.dataset.meta
        image_dirs = {}
        for index in episodes:
            for key in meta.camera_keys:
                folder = self.dataset._get_image_file_path(index, key, 0).parent
                self._require_unlinked_path(folder)
                if folder.is_dir():
                    with os.scandir(folder) as entries:
                        non_files = {entry.name for entry in entries if not entry.is_file(follow_symlinks=False)}
                    if non_files:
                        for frame in range(meta.episodes[index]["length"]):
                            path = self.dataset._get_image_file_path(index, key, frame)
                            if path.name in non_files:
                                raise ValueError(f"Expected a regular camera image: {path}")
                    image_dirs[folder] = (index, key, folder.lstat())
        return image_dirs

    def _cleanup_verified_images(
        self, media: dict[Path, os.stat_result], image_dirs: Mapping[Path, tuple[int, str, os.stat_result]],
        *, replay: bool,
    ) -> None:
        self._check_cleanup_markers(*image_dirs)
        self._require_unlinked_path(self._flush_marker)
        with ExitStack() as flush:
            flush.enter_context(self.dataset.flushing())
            self._flush_and_remove_images(flush, media, image_dirs, replay=replay)

    def _flush_and_remove_images(
        self, flush: ExitStack, media: dict[Path, os.stat_result],
        image_dirs: Mapping[Path, tuple[int, str, os.stat_result]], *, replay: bool,
    ) -> None:
        meta = self.dataset.meta
        root = self.root.resolve()
        directories = {root.parent, root, root / "meta"}
        directories.update(folder.parent for folder in image_dirs)
        for path, before in media.items():
            self._require_unlinked_path(path)
            with _open_regular_file(path) as source:
                if _file_state(before) != _file_state(os.fstat(source.fileno())):
                    raise ValueError(f"Dataset media changed after validation: {path}")
                _sync_file(source.fileno(), path)
            parent = root / path.relative_to(self.root).parent
            while parent not in directories:
                directories.add(parent)
                parent = parent.parent
        with self._metadata_write_lock, flush.pop_all() as active_flush:
            resolved = media if root == self.root else {
                root / path.relative_to(self.root): state for path, state in media.items()
            }
            metadata = self._check_saved_metadata(meta, sync=True, replay_media=resolved if replay else None)
            for directory in sorted(directories, key=lambda path: len(path.parts), reverse=True):
                _sync_directory(directory)
            if not replay:
                self._check_live_media(meta)
            stats = self.root / "meta/stats.json"
            if stats not in metadata:
                self._check_write_target(stats)
            for path, before in (media | metadata).items():
                self._require_unlinked_path(path)
                if _file_state(before) != _file_state(path.lstat()):
                    kind = "Camera video" if path.suffix == ".mp4" else "Dataset file"
                    raise ValueError(f"{kind} changed after validation: {path}")
            for folder, (_, _, before) in image_dirs.items():
                self._require_unlinked_path(folder)
                if _file_state(before) != _file_state(folder.lstat()):
                    raise ValueError(f"Camera image directory changed after validation: {folder}")
            self._flush_marker.unlink()
            try:
                _sync_directory(self._flush_marker.parent)
            except BaseException as error:
                try:
                    self._flush_marker.touch(exist_ok=False)
                    _sync_directory(self._flush_marker.parent)
                except OSError as restore_error:
                    raise error from restore_error
                raise
            active_flush.close()
            self._synced_videos.update((p, _file_state(s)) for p, s in resolved.items() if p.suffix == ".mp4")
            self._remove_verified_images(image_dirs)

    def _remove_verified_images(self, image_dirs: Mapping[Path, tuple[int, str, os.stat_result]]) -> None:
        meta = self.dataset.meta
        for folder, (index, key, _) in image_dirs.items():
            for frame in range(meta.episodes[index]["length"]):
                self.dataset._get_image_file_path(index, key, frame).unlink(missing_ok=True)
            if any(folder.iterdir()):
                print(f"[LeRobotRecorder] Kept additional files in {folder}")
            else:
                folder.rmdir()

    def _check_replay_media(self, current: dict[Path, os.stat_result]) -> None:
        meta = self.dataset.meta
        self._validate_media_paths(meta, meta.total_episodes)
        watch = self._replay_watch or _ReplayMediaWatch(self.root.resolve())
        self._replay_watch = None
        try:
            if watch.identities and watch.changed():
                watch.close()
            start = watch.prefix
            missing = self._scan_replay_media(current, start, watch if watch.events is not None else None)
            if watch.changed() or (start and watch.events is None):
                watch.close()
                missing = self._scan_replay_media(current, 0, None)
            elif watch.events is not None:
                watch.prefix = missing[0][0] if missing else meta.total_episodes
            self._check_write_target(self.root / meta.get_data_file_path(meta.total_episodes))
            self._check_pending_replay_sources(missing)
            if watch.events is not None:
                self._replay_watch = watch
        except BaseException:
            watch.close()
            raise

    def _scan_replay_media(
        self, current: dict[Path, os.stat_result], start: int, watch: _ReplayMediaWatch | None,
    ) -> list[tuple[int, str, Path]]:
        meta = self.dataset.meta
        missing: list[tuple[int, str, Path]] = []
        synced: set[Path] = set()
        identities = watch.identities if watch is not None else {}
        parents: set[Path] = set()
        keys = (None, *meta.video_keys)
        with self._media_paths_lock:
            for index in range(start, meta.total_episodes):
                for key in keys:
                    path = self._validated_media_owners[index, key]
                    parent = path.parent
                    if parent not in parents:
                        if parent.resolve() != parent:
                            raise ValueError(f"Episode media path changed through a symlink: {path}")
                        parents.add(parent)
                    try:
                        saved = current.get(path) or path.lstat()
                    except FileNotFoundError as exc:
                        if key is not None:
                            missing.append((index, key, path))
                            continue
                        raise ValueError(f"Missing dataset media: {path}") from exc
                    if not stat.S_ISREG(saved.st_mode):
                        raise ValueError(f"Dataset media is not a regular file: {path}")
                    if watch is not None and not watch.watch(path, saved.st_dev, video=key is not None):
                        watch.close()
                        watch = None
                    _register_media(identities, path, saved)
                    if key is not None and path not in current and self._synced_videos.get(path) != _file_state(saved):
                        _sync_media(path, self.root.resolve(), synced)
                        self._synced_videos[path] = _file_state(saved)
        return missing

    def _check_pending_replay_sources(self, missing: list[tuple[int, str, Path]]) -> None:
        meta = self.dataset.meta
        for index, key, video in missing:
            try:
                self._check_camera_sequence(index, key, meta.episodes[index]["length"], sync=True)
            except OSError as exc:
                if exc.errno is not None or exc.filename is not None:
                    raise
                raise ValueError(f"Cannot rebuild missing camera video {video}: {exc}") from exc

    def _check_encoding_sources(self, episode_index: int, first: int) -> None:
        meta = self.dataset.meta
        existing = {}
        for key in meta.video_keys:
            video = self.root / meta.get_video_file_path(episode_index, key)
            self._require_unlinked_path(video)
            try:
                saved = video.lstat()
            except FileNotFoundError:
                folder = self.dataset._get_image_file_path(episode_index, key, 0).parent
                if video in self._verified_videos and not folder.exists():
                    raise ValueError(f"Missing camera video {video} and source folder {folder}")
                video.parent.mkdir(parents=True, exist_ok=True)
                self._check_write_target(video)
                if not os.access(video.parent, os.W_OK | os.X_OK):
                    raise PermissionError(f"Cannot create camera video {video}")
                self._check_camera_sequence(episode_index, key, meta.episodes[episode_index]["length"])
                self.dataset.pending_videos.add(video)
                continue
            if video in self.dataset.pending_videos:
                raise ValueError(f"Dataset write target already exists: {video}")
            if not stat.S_ISREG(saved.st_mode):
                raise ValueError(f"Camera video must be a regular file: {video}")
            self._check_video_links(video, saved)
            existing[key] = video
        if existing and len(existing) < len(meta.video_keys):
            length = meta.episodes[episode_index]["length"]
            timestamps_s = {key: self.check_camera_video(self.dataset, path, key, length) for key, path in existing.items()}
            self._check_episode_rows(episode_index, timestamps_s, first, rebuilding=True)

    def finish_replay_resume(self) -> None:
        """Verify all resumed episodes before removing any of their source images."""
        self.wait_for_pending_saves()
        self._raise_if_save_failed()
        self.wait_for_pending_replay_encodes()
        if self._first_resumed_episode:
            self._encode_replay_episodes(range(self._first_resumed_episode), resume=True)
            print("[LeRobotRecorder] Batch cleanup complete")

    def encode_replay_episode_and_cleanup(self, episode_index: int) -> None:
        if not 0 <= episode_index < self.dataset.meta.total_episodes:
            raise ValueError(f"Unknown replay episode: {episode_index}")
        self._encode_replay_episodes(range(episode_index, episode_index + 1))
        print(f"[LeRobotRecorder] Verified replay episode {episode_index}")

    def _encode_replay_episodes(self, episodes: range, *, resume: bool = False) -> None:
        self._require_unlinked_path(self._flush_marker)
        with self._metadata_write_lock:
            check_lerobot_flush(self.root, failed=self.dataset.flush_failed)
        meta = self.dataset.meta
        first = sum(meta.episodes[i]["length"] for i in range(episodes.start))
        media = {}
        image_dirs = {}
        for index in episodes:
            files, sources, digests = self._verify_replay_episode(index, first)
            media.update(files)
            image_dirs.update(sources)
            first += meta.episodes[index]["length"]
            if resume:
                print(f"[LeRobotRecorder] Verified replay episode {index} media. Batch cleanup pending.")
        self._cleanup_verified_images(media, image_dirs, replay=True)
        self._last_replay_media = digests

    def _verify_replay_episode(
        self, episode_index: int, first: int,
    ) -> tuple[dict[Path, os.stat_result], dict[Path, tuple[int, str, os.stat_result]], dict[Path, bytes]]:
        meta = self.dataset.meta
        sources = self._episode_sources(range(episode_index, episode_index + 1))
        table = self._require_episode_table(meta, episode_index)
        media: dict[Path, os.stat_result] = {}
        digests: dict[Path, bytes] = {}
        snapshot = _media_digest(table)
        media[table], digests[table] = snapshot
        self._check_embedded_images(meta, episode_index, snapshot)
        self._check_encoding_sources(episode_index, first)
        length = meta.episodes[episode_index]["length"]
        has_frames = any(_has_camera_frames(folder, length) for folder in sources)
        if has_frames:
            with working_video_tools_on_path():
                self.dataset.encode_episode_videos(episode_index)
        else:
            self._check_cleanup_markers(*sources)
            sources.clear()
        for key in meta.video_keys:
            video = self.root / meta.get_video_file_path(episode_index, key)
            media[video], digests[video] = _media_digest(video)
        if has_frames or digests != self._last_replay_media:
            self._check_episode_for_cleanup(episode_index, first)
        return media, sources, digests

    def wait_for_pending_replay_encodes(self) -> None:
        """Wait for outstanding video encodes and surface worker failures."""
        self._check_replay_encodes()

    def save_episode(self, env_id: int = 0, encode_videos: bool = False) -> bool:
        """Save one environment's buffered episode to disk.

        Only the given environment's buffer is flushed and cleared; the recording
        session stays open so other environments keep accumulating their own
        episodes. The last ``discard_last_n_frames`` frames are dropped. With
        ``async_save=True`` the episode count includes queued saves. A failed
        worker start leaves the frames buffered for retry. A failed write stops
        the queue and surfaces on the next save, drain, or close.

        Args:
            env_id: Environment index whose buffered episode to save.
            encode_videos: Encode video inline (default False; done in consolidate).

        Returns:
            True for a submitted save. False if inactive or the buffer was empty or
            fully consumed by ``discard_last_n_frames``.
        """
        if not self._recording_active:
            print("[LeRobotRecorder] No active recording to save")
            return False

        while self._pending_saves and (
            self._pending_saves[0].done() or len(self._pending_saves) >= self._max_pending_saves
        ):
            error = self._pending_saves[0].exception()
            self._pending_saves.pop(0)
            if error is not None:
                raise error
        self._raise_if_save_failed()
        self._check_unfinished_replay()
        self.wait_for_pending_replay_encodes()

        frames = self._episode_frames.get(env_id, [])
        valid_end = len(frames) - self._discard_last_n_frames
        if valid_end <= 0:
            print(
                f"[LeRobotRecorder] No frames left for env {env_id}: "
                f"{len(frames)} buffered, discard_last_n_frames={self._discard_last_n_frames}"
            )
            self._reset_env_buffer(env_id)
            return False

        if self._save_executor is not None and not self._save_worker_started:
            self._save_executor.submit(self._raise_if_save_failed).result()
            self._save_worker_started = True

        if isinstance(frames, DiskFrameBuffer):
            frames_to_save = frames.take(valid_end)
            self._episode_frames.pop(env_id)
        else:
            frames_to_save = frames[:valid_end]
            if self._save_executor is not None:
                frames_to_save = copy.deepcopy(frames_to_save)

        self._reset_env_buffer(env_id)
        try:
            if self._save_executor is None:
                self._do_save_episode_sync(frames_to_save, encode_videos)
            else:
                future = self._save_executor.submit(self._do_save_episode_sync, frames_to_save, encode_videos)
                self._pending_saves.append(future)
            self._episode_count += 1
        except BaseException:
            self._save_interrupted = True
            raise
        if self._save_executor is not None:
            print(f"[LeRobotRecorder] Queued episode {self._episode_count - 1} (env {env_id}, {valid_end} frames)")
        return True

    def _raise_if_save_failed(self) -> None:
        if self._save_error is not None:
            self.wait_for_pending_saves()
            raise RuntimeError(
                f"Cannot continue after LeRobot save failure: {self._save_error}"
            ) from self._save_error
        if self._save_interrupted:
            raise RuntimeError("LeRobot save interrupted. Close and reopen the dataset before continuing.")

    def _add_checked_frame(self, frame: dict, *, first_in_flush: bool = False) -> None:
        with self._image_writer_lock:
            self._write_frame(frame, first_in_flush)

    def _write_frame(self, frame: dict, first_in_flush: bool) -> None:
        check_lerobot_flush(self.root, failed=self.dataset.flush_failed, check_disk=False)
        buffer = self.dataset.episode_buffer
        if "_shape_error" in frame:
            key, detail = frame["_shape_error"]
            raise ValueError(f"{key} episode {buffer['episode_index']} frame {buffer['size']} {detail}")
        for key, dtype in self._storage_dtypes.items():
            if (values := frame.get(key)) is None:
                raise ValueError(f"Missing {key} for episode {buffer['episode_index']} frame {buffer['size']}")
            expected = tuple(self.dataset.meta.features[key]["shape"])
            if values.shape != expected:
                raise ValueError(f"{key} episode {buffer['episode_index']} frame {buffer['size']} "
                                 f"has shape {values.shape}. Expected {expected}")
            valid = np.isfinite(values.astype(float) if values.dtype == object else values)
            reason = "Nonfinite"
            if dtype.kind in "biu" and values.dtype != dtype and valid.all():
                low, high = (0, 1) if dtype.kind == "b" else (np.iinfo(dtype).min, np.iinfo(dtype).max)
                valid = np.array([low <= v <= high and v == int(v) for v in values.tolist()])
                reason = "Invalid boolean" if dtype.kind == "b" else "Invalid integer"
            if values.dtype != dtype and valid.all():
                with np.errstate(over="ignore"):
                    frame = {**frame, key: values.astype(dtype)}
                valid = np.isfinite(frame[key])
            if not valid.all():
                i = valid.argmin()
                raise ValueError(f"{reason} value in {key} for episode {buffer['episode_index']} frame {buffer['size']}: "
                                 f"{key}[{i}]={values[i]} as {dtype}")
        for key in self.dataset.meta.camera_keys:
            if (image := frame.get(key)) is not None:
                height, width = self._camera_sizes[key]
                if image.shape != (height, width, 3):
                    raise ValueError(f"{key} episode {buffer['episode_index']} frame {buffer['size']} has shape {image.shape}. "
                                     f"Expected {width}x{height} RGB")
                if height in (1, 3):
                    frame = {**frame, key: Image.fromarray(image)}
            path = self.dataset._get_image_file_path(buffer["episode_index"], key, buffer["size"])
            self._check_write_target(path)
            if first_in_flush or buffer["size"] == 0:
                path.parent.mkdir(parents=True, exist_ok=True)
                tempfile.NamedTemporaryFile(dir=path.parent.resolve(strict=True)).close()
        self.dataset.add_frame(frame)

    def _check_camera_images(self) -> None:
        buffer = self.dataset.episode_buffer
        keys = self.dataset.meta.camera_keys
        for key in keys:
            paths = buffer[key]
            if len(paths) != buffer["size"]:
                raise ValueError(f"Camera {key} has {len(paths)} frames, expected {buffer['size']}")
        check = partial(self._check_camera_sequence, buffer["episode_index"], expected_frames=buffer["size"])
        if len(keys) == 1:
            check(keys[0])
        elif keys:
            with ThreadPoolExecutor(max_workers=2) as pool:
                list(pool.map(check, keys))

    def _episode_targets(self, episode_index: int) -> list[Path]:
        root = self.root.resolve()
        with self._media_paths_lock:
            return [
                self.root / self._validated_media_owners[episode_index, key].relative_to(root)
                for key in (None, *self.dataset.meta.video_keys)
            ]

    def _save_checked_episode(self, episode_index: int, *, encode_videos: bool) -> None:
        import pyarrow as pa

        meta = self.dataset.meta
        buffer = self.dataset.episode_buffer
        self._check_video_clock(episode_index, buffer["size"])
        dtype = self.dataset.hf_features["timestamp"].dtype
        for start in range(0, len(buffer["timestamp"]), 65536):
            raw_s = buffer["timestamp"][start:start + 65537]
            times_s = (pa.array(raw_s, type=dtype).cast(pa.int64()).to_numpy()
                       if dtype.startswith(("int", "uint")) else np.asarray(raw_s, dtype=dtype))
            self._check_timestamp_spacing(episode_index, start, times_s)
            frames = np.arange(start, start + len(times_s))
            if meta.video_keys:
                self.dataset.check_times(f"Video timestamp drift for episode {episode_index}", start, times_s,
                                          frames, 1 / _ffmpeg_rate(meta.fps), video=True)
            self.dataset.check_times(f"Wrong timestamp for episode {episode_index}", start, times_s,
                                      frames, 1 / Fraction(str(meta.fps)), video=False)
        self._validate_media_paths(meta, episode_index + 1)
        tools = working_video_tools_on_path() if encode_videos and meta.video_keys else nullcontext()
        with tools, self._metadata_write_lock:
            check_lerobot_flush(self.root, failed=self.dataset.flush_failed, check_disk=False)
            self._check_metadata_targets()
            table, *targets = self._episode_targets(episode_index)
            self._check_write_target(table)
            for target in targets:
                self._check_write_target(target)
            self._check_replay_encodes(wait=False)
            if episode_index == self._first_resumed_episode:
                path = self.root / "meta/episodes.jsonl"
                with path.open("r+b") as episodes:
                    if not episodes.seek(0, os.SEEK_END):
                        raise ValueError(f"Empty episode metadata: {path}")
                    episodes.seek(-1, os.SEEK_END)
                    if episodes.read(1) != b"\n":
                        episodes.write(b"\n")
            self.dataset.pending_videos.update(targets)
            self.dataset.save_episode(task=self.task_name, encode_videos=encode_videos)

    def _do_save_episode_sync(self, frames: list | DiskFrameBuffer, encode_videos: bool) -> None:
        try:
            if self._save_error is not None:
                return
            for frame in frames:
                self._add_checked_frame(frame)
                if isinstance(frames, DiskFrameBuffer):
                    writer = getattr(self.dataset, "image_writer", None)
                    if writer is not None and writer.queue.qsize() >= 240:
                        self.dataset._wait_image_writer()
            self.dataset._wait_image_writer()
            self._check_camera_images()
            episode_index = self.dataset.episode_buffer["episode_index"]
            self._save_checked_episode(int(episode_index), encode_videos=encode_videos)
            print(f"[LeRobotRecorder] Saved episode {episode_index} ({len(frames)} frames)")
        except BaseException as error:
            self._save_error = error
            raise
        finally:
            if isinstance(frames, DiskFrameBuffer):
                frames.close()

    def wait_for_pending_saves(self) -> None:
        """Drain all submitted episodes and report the first failed save."""
        if self._pending_saves:
            print(f"[LeRobotRecorder] Waiting for {len(self._pending_saves)} pending saves...")
            wait(self._pending_saves)
            pending, self._pending_saves = self._pending_saves, []
            for future in pending:
                future.result()

    def discard_episode(self, env_id: int = 0) -> None:
        """Discard one environment's buffered episode without saving.

        Flushed replay frames must be saved first. Other environments are unaffected.

        Args:
            env_id: Environment index whose buffered episode to discard.
        """
        if self._recording_active and env_id in self._episode_frames:
            self._check_unfinished_replay(env_id)
            self._reset_env_buffer(env_id)
            print(f"[LeRobotRecorder] Discarded current episode (env {env_id})")

    def consolidate(
        self,
        run_compute_stats: bool = False,
    ) -> None:
        """Encode videos and compute statistics. Waits for pending async saves first.

        Args:
            run_compute_stats: Whether to compute dataset statistics.
        """
        self.wait_for_pending_saves()
        self._raise_if_save_failed()
        self.wait_for_pending_replay_encodes()
        with self._image_writer_lock, self._metadata_write_lock:
            self._consolidate(run_compute_stats)

    def _consolidate(self, run_compute_stats: bool) -> None:
        self._check_metadata_targets()
        self._require_unlinked_path(self._flush_marker)
        check_lerobot_flush(self.root, failed=self.dataset.flush_failed)
        self._check_cleanup_markers(self.root / "images", self.root / ".resume_quarantine", consolidating=True)

        meta = self.dataset.meta
        self._check_live_media(meta)
        info = self.root / "meta/info.json"
        original = self._check_saved_metadata(meta, check_stats=not run_compute_stats)[info]
        sources = self._episode_sources(range(meta.total_episodes))
        first = 0
        for index in range(meta.total_episodes):
            self._check_embedded_images(meta, index)
            self._check_encoding_sources(index, first)
            first += meta.episodes[index]["length"]

        from lerobot.common.datasets.video_utils import get_video_info

        print("[LeRobotRecorder] Consolidating dataset...")
        with working_video_tools_on_path():
            media = {}
            first = 0
            for index, episode in enumerate(meta.episodes):
                self.dataset.encode_episode_videos(index)
                media.update(self._check_episode_for_cleanup(index, first))
                first += episode["length"]
            updated = copy.deepcopy(meta.info)
            for key in meta.video_keys:
                path = self.dataset.root / meta.get_video_file_path(0, key)
                feature = updated["features"][key]
                feature["info"] = get_video_info(path) | {"video.fps": float(_ffmpeg_rate(meta.fps))}
                if isinstance(feature.get("video_info"), dict):
                    feature["video_info"]["video.fps"] = feature["info"]["video.fps"]
            self._check_metadata_targets()
            with tempfile.TemporaryDirectory(dir=info.parent.resolve(strict=True), prefix=".video-info-") as directory:
                staged = Path(directory) / "meta/info.json"
                staged.parent.mkdir()
                previous_root, previous_info = meta.root, meta.info
                meta.root, meta.info = Path(directory), updated
                try:
                    self.dataset.consolidate(run_compute_stats=run_compute_stats, keep_image_files=True)
                finally:
                    meta.root, meta.info = previous_root, previous_info
                replacement = None
                if meta.video_keys:
                    with _report_io_path(staged), _open_regular_file(staged) as source:
                        if not _same_info(_metadata_record(staged, source.read()), updated, meta.camera_keys):
                            raise ValueError(f"{staged} does not match updated metadata")
                        with _report_io_path(info):
                            replacement = copy_permissions(info, original, source.fileno())
                        with self.dataset.flushing() as marker:
                            _sync_file(source.fileno(), staged)
                            source.close()
                            marker.unlink()
                current = self._check_saved_metadata(meta, check_stats=True)
                if _file_state(original) != _file_state(current[info]):
                    raise ValueError(f"Metadata changed during consolidation: {info}")
                if replacement is not None:
                    try:
                        staged.replace(info)
                        meta.info = updated
                    except BaseException as error:
                        try:
                            if os.path.samestat(replacement, info.lstat()):
                                meta.info = updated
                        except OSError as exc:
                            error.add_note(f"Cannot verify replacement of {info}: {exc}")
                        raise
        self._generate_custom_metadata()
        self._cleanup_verified_images(media, sources, replay=False)
        images = self.root / "images"
        camera_dirs = [images / key for key in meta.camera_keys]
        for folder in [*camera_dirs, images]:
            if folder.is_dir() and not any(folder.iterdir()):
                folder.rmdir()
        print(f"[LeRobotRecorder] Dataset consolidated: {self._episode_count} episodes")

    def _generate_custom_metadata(self):
        """Write supplementary metadata alongside the standard LeRobot files.

        embodiment.json describes the robot and recording rate. modality.json
        maps arm and gripper slices, camera views, and the task annotation to
        dataset features. metadata.json records feature statistics and video formats.
        """
        self._check_metadata_targets()
        meta_dir = Path(self.dataset.root) / "meta"
        meta_dir.mkdir(exist_ok=True)

        robot_type = self.dataset.meta.info.get("robot_type", "YAM")

        embodiment = {
            "robot_name": robot_type,
            "robot_type": robot_type,
            "record_frequency": float(self.fps),
            "body_controller_frequency": float(self.fps),
            "hand_controller_frequency": float(self.fps),
            "embodiment_tag": robot_type.lower()
        }
        with open(meta_dir / "embodiment.json", "w") as f:
            json.dump(embodiment, f, indent=4)

        features = self.dataset.meta.features
        modality = {
            "state": {},
            "action": {},
            "video": {},
            # annotation.human.task_description maps task_index for language-conditioned training.
            "annotation": {
                "human.task_description": {
                    "original_key": "task_index"
                }
            }
        }

        if "observation.state" in features:
            modality["state"]["left_arm"] = {"original_key": "observation.state", "start": 0, "end": 6}
            modality["state"]["left_gripper"] = {"original_key": "observation.state", "start": 6, "end": 7}
            modality["state"]["right_arm"] = {"original_key": "observation.state", "start": 7, "end": 13}
            modality["state"]["right_gripper"] = {"original_key": "observation.state", "start": 13, "end": 14}

        if "action" in features:
            modality["action"]["left_arm"] = {"original_key": "action", "start": 0, "end": 6}
            modality["action"]["left_gripper"] = {"original_key": "action", "start": 6, "end": 7}
            modality["action"]["right_arm"] = {"original_key": "action", "start": 7, "end": 13}
            modality["action"]["right_gripper"] = {"original_key": "action", "start": 13, "end": 14}

        for key in self.dataset.meta.video_keys:
            video_name = key.removeprefix("observation.images.")
            modality["video"][video_name] = {"original_key": key}

        with open(meta_dir / "modality.json", "w") as f:
            json.dump(modality, f, indent=4)

        metadata = {
            "dataset_name": self.dataset.repo_id,
            "dataset_statistics": {},
            "modalities": {},
            "embodiment": embodiment,
            "processing": {"rgb_encoding": "h264_video"} if modality["video"] else {},
            "version": "1.0"
        }

        if self.dataset.meta.stats:
            for key, stats in self.dataset.meta.stats.items():
                def tensor_to_list(tensor):
                    """Convert a tensor or array to a JSON-serializable list."""
                    if hasattr(tensor, "tolist"):
                        return tensor.tolist()
                    elif hasattr(tensor, "numpy"):
                        return tensor.numpy().tolist()
                    else:
                        return tensor

                metadata["dataset_statistics"][key] = {
                    "mean": tensor_to_list(stats["mean"]),
                    "std": tensor_to_list(stats["std"]),
                    "min": tensor_to_list(stats["min"]),
                    "max": tensor_to_list(stats["max"]),
                }

        metadata["modalities"]["video"] = {}
        for video_name, source in modality["video"].items():
            height, width, channels = features[source["original_key"]]["shape"]
            metadata["modalities"]["video"][video_name] = {
                "resolution": [height, width],
                "channels": channels,
                "fps": features[source["original_key"]]["info"]["video.fps"],
                "codec": "h264",
                "pixel_format": "yuv420p"
            }

        if "observation.state" in features:
            metadata["modalities"]["state"] = {
                "left_arm": {
                    "absolute": True,
                    "rotation_type": None,
                    "shape": [6],
                    "continuous": True,
                    "joint_names": ["left_joint1.pos", "left_joint2.pos", "left_joint3.pos",
                                   "left_joint4.pos", "left_joint5.pos", "left_joint6.pos"]
                },
                "left_gripper": {
                    "absolute": True,
                    "rotation_type": None,
                    "shape": [1],
                    "continuous": True,
                    "joint_names": ["left_finger.pos"]
                },
                "right_arm": {
                    "absolute": True,
                    "rotation_type": None,
                    "shape": [6],
                    "continuous": True,
                    "joint_names": ["right_joint1.pos", "right_joint2.pos", "right_joint3.pos",
                                   "right_joint4.pos", "right_joint5.pos", "right_joint6.pos"]
                },
                "right_gripper": {
                    "absolute": True,
                    "rotation_type": None,
                    "shape": [1],
                    "continuous": True,
                    "joint_names": ["right_finger.pos"]
                }
            }

        if "action" in features:
            metadata["modalities"]["action"] = {
                "left_arm": {
                    "absolute": True,
                    "rotation_type": None,
                    "shape": [6],
                    "continuous": True,
                    "joint_names": ["left_joint1.pos", "left_joint2.pos", "left_joint3.pos",
                                   "left_joint4.pos", "left_joint5.pos", "left_joint6.pos"]
                },
                "left_gripper": {
                    "absolute": True,
                    "rotation_type": None,
                    "shape": [1],
                    "continuous": True,
                    "joint_names": ["left_finger.pos"]
                },
                "right_arm": {
                    "absolute": True,
                    "rotation_type": None,
                    "shape": [6],
                    "continuous": True,
                    "joint_names": ["right_joint1.pos", "right_joint2.pos", "right_joint3.pos",
                                   "right_joint4.pos", "right_joint5.pos", "right_joint6.pos"]
                },
                "right_gripper": {
                    "absolute": True,
                    "rotation_type": None,
                    "shape": [1],
                    "continuous": True,
                    "joint_names": ["right_finger.pos"]
                }
            }

        with open(meta_dir / "metadata.json", "w") as f:
            json.dump(metadata, f, indent=4)

        print(f"[LeRobotRecorder] Generated custom metadata files in {meta_dir}")

    @property
    def episode_count(self) -> int:
        """Number of accepted episodes, including pending saves."""
        return self._episode_count

    def close(self) -> None:
        """Close both executors and release frames even if a save failed."""
        try:
            self.wait_for_pending_saves()
            self.wait_for_pending_replay_encodes()
        except BaseException as failure:
            try:
                self._release_resources()
            except Exception as cleanup:
                failure.add_note(f"Recorder shutdown failed: {_error_details(cleanup)}")
            replay = self._reap_replay_encodes(None)
            if replay is not None and replay is not failure:
                failure.add_note(f"Replay also failed: {_error_details(replay)}")
            raise
        self._release_resources()

    def _release_resources(self) -> None:
        if self._save_executor is not None:
            self._save_executor.shutdown(wait=True)
            self._save_executor = None
        if self._replay_encode_executor is not None:
            self._replay_encode_executor.shutdown(wait=True)
            self._replay_encode_executor = None
        watch, self._replay_watch = self._replay_watch, None
        try:
            if watch is not None:
                watch.close()
        finally:
            self._release_frames()

    def _release_frames(self) -> None:
        try:
            if getattr(self.dataset, "image_writer", None) is not None:
                self.dataset.stop_image_writer()
        finally:
            for env_id in tuple(self._episode_frames):
                self._reset_env_buffer(env_id)
            if self._frame_spool is not None:
                self._frame_spool.cleanup()
                self._frame_spool = None


# ============================================================================
# MimicGen recorder terms - capture datagen info during annotation replay
# ============================================================================

class PreStepDatagenInfoRecorder(RecorderTerm):
    """Recorder term that captures MimicGen datagen info (object/eef/target poses) each step."""

    def record_pre_step(self):
        """Record per-step datagen info.

        Returns:
            tuple: (key, dict) where key is "obs/datagen_info" and dict holds the
                object poses, per-eef poses, and target eef poses for this step.
        """
        eef_pose_dict = {}
        for eef_name in self._env.cfg.subtask_configs.keys():
            eef_pose_dict[eef_name] = self._env.get_robot_eef_pose(eef_name=eef_name)

        datagen_info = {
            "object_pose": self._env.get_object_poses(),
            "eef_pose": eef_pose_dict,
            "target_eef_pose": self._env.action_to_target_eef_pose(self._env.action_manager.action),
        }
        return "obs/datagen_info", datagen_info


@configclass
class PreStepDatagenInfoRecorderCfg(RecorderTermCfg):
    """Configuration for the datagen info recorder term."""
    class_type: type[RecorderTerm] = PreStepDatagenInfoRecorder


class PreStepSubtaskTermsObservationsRecorder(RecorderTerm):
    """Recorder term that records the subtask completion signals each step."""

    def record_pre_step(self):
        """Record per-step subtask termination signals.

        Returns:
            tuple: (key, signals) where key is "obs/datagen_info/subtask_term_signals".
        """
        return "obs/datagen_info/subtask_term_signals", self._env.get_subtask_term_signals()


@configclass
class PreStepSubtaskTermsObservationsRecorderCfg(RecorderTermCfg):
    """Configuration for the subtask terms observation recorder term."""
    class_type: type[RecorderTerm] = PreStepSubtaskTermsObservationsRecorder


@configclass
class MimicRecorderManagerCfg(ActionStateRecorderManagerCfg):
    """Mimic-specific recorder terms."""
    record_pre_step_datagen_info = PreStepDatagenInfoRecorderCfg()
    record_pre_step_subtask_term_signals = PreStepSubtaskTermsObservationsRecorderCfg()


def configure_annotation_recorder(env, output_dir: str, output_filename: str, auto_mode: bool):
    """Set up the annotation-specific recorder on an already-created environment.

    Replaces the default recorder_manager with one that records MimicGen
    datagen_info and (optionally) subtask termination signals.

    Args:
        env (ManagerBasedRLMimicEnv): The environment (already created via create_task_environment).
        output_dir (str): Directory for the output HDF5.
        output_filename (str): Base filename for the output HDF5 (without extension).
        auto_mode (bool): If True, record subtask_term_signals automatically.
    """
    recorder_cfg = MimicRecorderManagerCfg()
    if not auto_mode:
        # Disable automatic subtask signal recording in manual mode
        recorder_cfg.record_pre_step_subtask_term_signals = None

    recorder_cfg.dataset_export_dir_path = output_dir
    recorder_cfg.dataset_filename = output_filename
    recorder_cfg.export_in_record_pre_reset = False  # Manual export control

    env.recorder_manager = ManualControlRecorderManager(recorder_cfg, env)
