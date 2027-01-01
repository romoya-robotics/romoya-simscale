"""HDF5 episode metadata and portable asset references."""

import json
import os
import re
import shutil
import tempfile
from enum import StrEnum
from pathlib import Path

import h5py

PENDING_FLUSH = "meta/.pending-flush"
PENDING_TABLE_FLUSH = "meta/.pending-table-flush"


def check_lerobot_flush(root: Path, *, failed: bool | None = None, check_disk: bool = True) -> None:
    marker = root / PENDING_FLUSH
    table = root / PENDING_TABLE_FLUSH
    markers = (marker, table) if failed is None else (marker,)
    if failed or (check_disk and any(path.exists(follow_symlinks=False) for path in markers)):
        raise ValueError(f"Verify against a backup after an interrupted flush. Check for {marker} and {table}.")


def is_finalized_success(episode: h5py.Group) -> bool:
    """A streamed chunk can already carry a success flag before the final write."""
    return "_in_progress" not in episode.attrs and bool(episode.attrs.get("success", False))


def sample_total_is_current(data: h5py.Group, expected: int) -> bool:
    if "total" not in data.attrs:
        return False
    attr = data.attrs.get_id("total")
    return (
        attr.shape == ()
        and attr.dtype.name == "int64"
        and int(data.attrs["total"]) == expected
    )


class QuarantineReason(StrEnum):
    STATE_ONLY = "state_only"
    INTERRUPTED = "interrupted"


def _archive_episode(dataset: h5py.File, index: int, reason: QuarantineReason) -> str:
    quarantine = dataset.require_group("_resume_quarantine")
    name = f"demo_{index}"
    target = f"{name}.{reason}"
    suffix = 1
    while target in quarantine:
        target = f"{name}.{reason}.{suffix}"
        suffix += 1
    destination = f"_resume_quarantine/{target}"
    dataset.move(f"data/{name}", destination)
    return destination


def quarantine_state_suffix(
    path: str | os.PathLike[str],
    keep_count: int,
    reason: QuarantineReason = QuarantineReason.STATE_ONLY,
) -> None:
    """Publish the retained prefix and its archived suffix in one atomic replacement."""
    source = Path(path).resolve(strict=True)
    with h5py.File(source, "r") as dataset:
        data = dataset["data"]
        count = len(data)
        if not 0 <= keep_count <= count or set(data) != {f"demo_{i}" for i in range(count)}:
            raise ValueError(
                f"Cannot retain {keep_count} episodes in {source}: "
                f"expected {count} contiguous episodes and a valid prefix"
            )
        total = sum(int(data[f"demo_{i}"].attrs["num_samples"]) for i in range(keep_count))
        repair_total = not sample_total_is_current(data, total)
        if keep_count == count and not repair_total:
            return

    temporary = tempfile.NamedTemporaryFile(
        dir=source.parent, prefix=".simscale-resume-", suffix=".tmp", delete=False
    )
    try:
        with temporary:
            shutil.copy2(source, temporary.name)
            with h5py.File(temporary.name, "r+") as staged:
                destination = None
                for index in reversed(range(keep_count, count)):
                    destination = _archive_episode(staged, index, reason)
                if repair_total:
                    staged["data"].attrs["total"] = total
                staged.flush()
            os.fsync(temporary.fileno())
        os.replace(temporary.name, source)
    finally:
        Path(temporary.name).unlink(missing_ok=True)

    if reason is QuarantineReason.INTERRUPTED:
        if destination is not None:
            print(f"[HDF5Recorder] Quarantined incomplete demo_{keep_count} as /{destination}")
        if repair_total:
            print(f"[HDF5Recorder] Repaired total sample count to {total}")


def validate_paired_actions(
    state_file: str, root: str, count: int, first: int, last: int
) -> None:
    """Check the retained action rows before moving any unpaired state episodes."""
    import numpy as np
    import pyarrow.parquet as pq

    with open(os.path.join(root, "meta", "info.json")) as stream:
        info = json.load(stream)
    with h5py.File(state_file, "r") as state:
        for index in range(count):
            relative = info["data_path"].format(
                episode_chunk=index // info.get("chunks_size", 1000), episode_index=index
            )
            path = os.path.join(root, relative)
            table = pq.read_table(path, columns=["action"])
            expected = state[f"data/demo_{index}/actions"][first:-last if last else None]
            if not np.array_equal(expected, table["action"].to_pylist()):
                raise ValueError(f"Cannot resume: actions differ for episode {index} in {state_file} and {path}")


def _portable_asset_path(recorded_path: str) -> str:
    """Extract the final ``category/instance`` pair from a recorded asset path.

    HDF5 recordings may contain absolute or relative paths with POSIX or Windows
    separators. The final two components identify the asset on either platform.
    """
    if not isinstance(recorded_path, str):
        raise TypeError(
            f"Recorded asset path must be a string, got {type(recorded_path).__name__}"
        )

    components = [
        component
        for component in re.split(r"[/\\]+", recorded_path.strip())
        if component not in ("", ".")
    ]
    if len(components) < 2:
        raise ValueError(
            f"Recorded asset path must contain category and instance names: {recorded_path!r}"
        )

    category, instance = components[-2:]
    if category == ".." or instance == "..":
        raise ValueError(f"Invalid category/instance path: {recorded_path!r}")
    return f"{category}/{instance}"


def read_asset_paths(dataset_file, assets_root_path=None) -> dict[str, str]:
    """Read role-to-instance paths from the HDF5 data group.

    With an asset root, rebase each recorded path using its final category and
    instance names. This also accepts recordings made with absolute paths.
    Missing metadata raises KeyError. Invalid values raise ValueError.
    """
    with h5py.File(dataset_file, "r") as dataset:
        paths = json.loads(dataset["data"].attrs["ASSETS_INSTANCE_PATHS"])
    if not isinstance(paths, dict) or not all(isinstance(path, str) for path in paths.values()):
        raise ValueError(f"{dataset_file}: expected a mapping of object roles to asset paths")
    if assets_root_path is None:
        return paths
    return {
        role: os.path.join(assets_root_path, _portable_asset_path(path))
        for role, path in paths.items()
    }


def write_asset_paths(data_group: h5py.Group, asset_paths: dict[str, str]) -> None:
    """Store local scene instances as portable ``category/instance`` pairs.

    Relative paths refer to the working directory used to launch the simulator.
    A dataset containing episodes keeps its original asset identities when resumed.
    """
    key = "ASSETS_INSTANCE_PATHS"
    portable = {
        role: _portable_asset_path(os.path.abspath(path))
        for role, path in asset_paths.items()
    }
    if len(data_group) and key in data_group.attrs:
        prior = json.loads(data_group.attrs[key])
        if {role: _portable_asset_path(path) for role, path in prior.items()} != portable:
            raise ValueError("Output episodes already reference different asset instances")
    data_group.attrs[key] = json.dumps(portable, sort_keys=True)


def copy_source_metadata(
    source_file: str | os.PathLike[str],
    destination: h5py.Group,
    *,
    asset_paths: dict[str, str] | None = None,
) -> None:
    """Carry source metadata into an open output data group using the actual scene assets.

    Recorder-owned attributes such as total frames and environment ID keep their
    output values. A nonempty resumed dataset must reference the same instances.
    """
    if asset_paths is not None:
        write_asset_paths(destination, asset_paths)
    with h5py.File(source_file, "r") as source:
        for name, value in source["data"].attrs.items():
            if name not in destination.attrs:
                destination.attrs[name] = value
    destination.file.flush()


def copy_dataset_metadata(input_file: str, output_file: str, *, asset_paths=None):
    """Attach source metadata and the resolved scene assets to an existing output."""
    with h5py.File(output_file, "r+") as output:
        copy_source_metadata(input_file, output["data"], asset_paths=asset_paths)
