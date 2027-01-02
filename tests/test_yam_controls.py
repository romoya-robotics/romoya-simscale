import math

import numpy as np
import pytest
from numpy.typing import NDArray

from scripts.yam_controls import check_control, freeze


def trace(width: int = 31) -> NDArray[np.float64]:
    run = np.zeros((3, width))
    run[:, [22, 29]] = 1
    run[-1, -1] = 1
    return run


@pytest.mark.parametrize(
    "offsets", [(0, 10, 20, 30, 40), (0, -20, 20, 10, -10)]
)
def test_control_uses_frozen_pairwise_span(offsets: tuple[int, ...]) -> None:
    runs = [trace() for _ in offsets]
    for run, offset in zip(runs, offsets, strict=True):
        run[1, 0] = offset / 1_000_000
    tolerances = freeze(runs)
    control = trace()
    control[1, 0] = 40e-6
    check_control(runs[0], control, tolerances)
    control[1, 0] = 41e-6
    with pytest.raises(ValueError, match=r"step 1.*left"):
        check_control(runs[0], control, tolerances)
    control[0, 0] = 2e-6
    with pytest.raises(ValueError, match="step 0"):
        check_control(runs[0], control, tolerances)


def test_shortest_rotation_and_noise_floor() -> None:
    first = trace()
    control = trace()
    control[:, 22] = -1
    control[0, 6] = 1e-6
    tolerances = freeze([first] * 5)
    check_control(first, control, tolerances)
    control[0, 19] = math.sin(0.51e-6)
    with pytest.raises(ValueError, match="rotation"):
        check_control(first, control, tolerances)


@pytest.mark.parametrize(
    ("column", "value"),
    [(0, 0.011), (15, 0.0011), (30, 0.0021), (29, 0), (26, np.nan), (-1, 1)],
)
def test_unstable_baseline(column: int, value: float) -> None:
    run = trace(33)
    run[0, column] = value
    with pytest.raises(ValueError, match="step 0"):
        freeze([trace(33)] * 4 + [run])


def test_object_position_uses_pairwise_euclidean_distance() -> None:
    a, b = trace(), trace()
    a[0, 16:18] = 0.0008
    b[0, 16:18] = -0.0008
    with pytest.raises(ValueError, match="position"):
        freeze([trace()] * 3 + [a, b])


def test_missing_or_failed_baselines() -> None:
    run = trace()
    for runs in ([run] * 4, [run] * 4 + [run[:1]]):
        with pytest.raises(ValueError):
            freeze(runs)
    run[-1, -1] = 0
    with pytest.raises(ValueError, match="success"):
        freeze([run] * 5)


@pytest.mark.parametrize(("column", "value"), [(30, np.inf), (-1, 1)])
def test_invalid_control(column: int, value: float) -> None:
    first, control = trace(33), trace(33)
    control[1, column] = value
    with pytest.raises(ValueError, match="step 1"):
        check_control(first, control, freeze([first] * 5))


def test_object_rotation_physical_limit() -> None:
    run = trace()
    run[1, 26:30] = [math.sin(0.006), 0, 0, math.cos(0.006)]
    with pytest.raises(ValueError, match=r"step 1.*rotation"):
        freeze([trace()] * 4 + [run])
