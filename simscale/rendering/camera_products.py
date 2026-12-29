"""Plan OVRTX tiles so each render product uses a single lens."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import groupby
from typing import TypedDict

INTRINSIC_ATTRIBUTES = (
    "focalLength",
    "horizontalAperture",
    "verticalAperture",
    "horizontalApertureOffset",
    "verticalApertureOffset",
)
LENS_ATTRIBUTES = (
    *INTRINSIC_ATTRIBUTES,
    "projection",
    "fStop",
    "focusDistance",
    "clippingRange",
)


class CameraTiles(TypedDict):
    num_envs: int
    width: int
    height: int
    data_types: tuple[str, ...]
    background_color: Sequence[float] | None
    isp_enabled: bool
    buffers: Mapping[str, object]
    lenses: Sequence[tuple[object, ...]]


@dataclass(frozen=True)
class TileSpan:
    sensor: str
    environments: slice
    tiles: slice


def group_camera_products(
    cameras: Mapping[str, CameraTiles], layout: str
) -> list[list[TileSpan]]:
    """Map output slices to tiles with matching lenses and formats."""
    groups: dict[tuple[object, ...], list[TileSpan]] = {}
    for name, cfg in cameras.items():
        color = cfg["background_color"]
        contract = (
            name if layout == "separate" else None,
            cfg["num_envs"],
            cfg["width"],
            cfg["height"],
            cfg["data_types"],
            tuple(color) if color is not None else None,
            cfg["isp_enabled"],
            frozenset(cfg["buffers"]),
        )
        start = 0
        for lens, run in groupby(cfg["lenses"]):
            count = sum(1 for _ in run)
            spans = groups.setdefault((*contract, lens), [])
            offset = spans[-1].tiles.stop if spans else 0
            spans.append(
                TileSpan(
                    name,
                    slice(start, start + count),
                    slice(offset, offset + count),
                )
            )
            start += count
    return list(groups.values())
