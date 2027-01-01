"""LeRobot v2 playback with direct PyAV decoding."""

from importlib import import_module
from inspect import signature
from pathlib import Path
from typing import Any, Self

import av
import numpy as np
import torch
from av.error import EOFError as AVEOFError
from av.error import InvalidDataError
from av.video.reformatter import VideoReformatter

_lerobot = import_module("lerobot.common.datasets.lerobot_dataset")


def _decode_video(
    path: Path, timestamps_s: list[float], tolerance_s: float,
) -> torch.Tensor:
    frames: dict[float, torch.Tensor] = {}
    limit_s = float(np.float32(tolerance_s))
    with av.open(str(path)) as video:
        if not video.streams.video:
            raise ValueError(f"No video stream in {path}")
        stream = video.streams.video[0]
        video.seek(round(min(timestamps_s) / stream.time_base), stream=stream)
        decoded = video.decode(stream)
        reformatter = VideoReformatter()
        before = after = None
        before_s = after_s = -float("inf")
        for target_s in sorted(set(timestamps_s)):
            while after_s < target_s:
                frame = next(decoded, None)
                if frame is None:
                    break
                if frame.pts is None:
                    raise ValueError(f"Missing frame timestamp in {path}")
                before, before_s = after, after_s
                after, after_s = frame, float(np.float32(frame.time))
            if abs(before_s - target_s) <= abs(after_s - target_s):
                nearest, time_s = before, before_s
            else:
                nearest, time_s = after, after_s
            if nearest is None or abs(time_s - target_s) >= limit_s:
                raise ValueError(
                    f"{path} has no frame within {tolerance_s} s "
                    f"of {target_s} s"
                )
            if nearest.is_corrupt:
                raise ValueError(f"Corrupt frame at {time_s} s in {path}")
            rgb = reformatter.reformat(
                nearest, format="rgb24", threads=1
            ).to_ndarray()
            frames[target_s] = torch.as_tensor(rgb).permute(2, 0, 1)
    batch = torch.stack([frames[t] for t in timestamps_s])
    return batch.squeeze(0).float().div_(255)


def _check_backend(backend: str | None) -> None:
    if backend is not None and backend != "pyav":
        raise ValueError(
            f"Unsupported video backend {backend!r}, expected 'pyav'"
        )


class LeRobotDataset(_lerobot.LeRobotDataset):
    @classmethod
    def create(cls, *args: object, **kwargs: object) -> Self:
        parent: Any = super()
        factory = parent.create
        arguments = signature(factory).bind(*args, **kwargs).arguments
        _check_backend(arguments.get("video_backend"))
        return factory(*args, **kwargs)

    def load_hf_dataset(self) -> object:
        data = _lerobot.LeRobotDataset.load_hf_dataset(self)
        if self.delta_timestamps is None:
            return data
        groups: dict[tuple[float, ...], list[str]] = {}
        for key, offsets_s in self.delta_timestamps.items():
            if not offsets_s:
                raise ValueError(f"Empty delta_timestamps for {key}")
            groups.setdefault(tuple(offsets_s), []).append(key)
        self._windows: list[tuple[list[str], Any]] = []
        for keys in groups.values():
            columns = dict.fromkeys(
                "timestamp" if key in self.meta.video_keys else key
                for key in keys
            )
            table = data.select_columns(list(columns))
            self._windows.append((keys, table))
        return data

    @property
    def video_backend(self) -> str:
        return "pyav"

    @video_backend.setter
    def video_backend(self, backend: str) -> None:
        _check_backend(backend)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        item: dict[str, Any] = self.hf_dataset[idx]
        episode = item["episode_index"].item()
        item["task"] = self.meta.tasks[item["task_index"].item()]
        times_s = {
            key: [item["timestamp"].item()] for key in self.meta.video_keys
        }
        if self.delta_indices is not None:
            if idx < 0:
                idx += len(self)
            position = (
                episode if self.episodes is None
                else self.episodes.index(episode)
            )
            indices, padding = self._get_query_indices(idx, position)
            item.update(padding)
            for keys, table in self._windows:
                batch = table[indices[keys[0]]]
                for key in keys:
                    if key in times_s:
                        times_s[key] = [float(t) for t in batch["timestamp"]]
                    else:
                        item[key] = torch.stack(batch[key])

        for key, timestamps_s in times_s.items():
            path = self.root / self.meta.get_video_file_path(episode, key)
            try:
                item[key] = _decode_video(path, timestamps_s, self.tolerance_s)
            except (InvalidDataError, AVEOFError) as exc:
                raise ValueError(f"Cannot decode {path}: {exc}") from exc
        if self.image_transforms is not None:
            for key in self.meta.camera_keys:
                item[key] = self.image_transforms(item[key])
        return item
