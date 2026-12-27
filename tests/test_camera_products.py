import pytest

from simscale.rendering.camera_products import (
    CameraTiles,
    TileSpan,
    group_camera_products,
)


def camera(*focal_lengths: float, width: int = 320) -> CameraTiles:
    return {
        "num_envs": len(focal_lengths),
        "width": width,
        "height": 240,
        "data_types": ("rgb",),
        "background_color": None,
        "isp_enabled": False,
        "buffers": {"rgb": ()},
        "lenses": [(length, 20, 15, 0, 0) for length in focal_lengths],
    }


@pytest.mark.parametrize("layout", ["auto", "combined"])
def test_different_lenses_require_distinct_products(layout: str) -> None:
    cameras = {"top": camera(24), "wrist": camera(24.12)}
    assert len(group_camera_products(cameras, layout)) == 2


def test_split_lenses_within_one_sensor() -> None:
    cameras = {"wrist": camera(24, 24.12, 24)}
    assert len(group_camera_products(cameras, "separate")) == 2


def test_matching_lenses_can_share_a_product() -> None:
    cameras = {"top": camera(24), "wrist": camera(24)}
    assert len(group_camera_products(cameras, "auto")) == 1
    assert len(group_camera_products(cameras, "separate")) == 2


def test_resolution_must_match() -> None:
    cameras = {"top": camera(24), "wrist": camera(24, width=640)}
    assert len(group_camera_products(cameras, "combined")) == 2


def test_repeated_lens_preserves_each_sensors_environment_order() -> None:
    cameras = {"top": camera(24, 24, 24), "wrist": camera(24, 24.12, 24)}
    assert group_camera_products(cameras, "auto") == [
        [
            TileSpan("top", slice(0, 3), slice(0, 3)),
            TileSpan("wrist", slice(0, 1), slice(3, 4)),
            TileSpan("wrist", slice(2, 3), slice(4, 5)),
        ],
        [TileSpan("wrist", slice(1, 2), slice(0, 1))],
    ]


def test_background_color_uses_channel_values() -> None:
    first = camera(24)
    first["background_color"] = [0.1, 0.2, 0.3]
    second = camera(24)
    second["background_color"] = (0.1, 0.2, 0.3)
    assert len(group_camera_products({"a": first, "b": second}, "auto")) == 1
    second["background_color"] = None
    assert len(group_camera_products({"a": first, "b": second}, "auto")) == 2
