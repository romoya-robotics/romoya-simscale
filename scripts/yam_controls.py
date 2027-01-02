from itertools import combinations

import numpy as np
from numpy.typing import NDArray

type Trace = NDArray[np.float64]

ARM = [(f"joint {i} rad", 0.01) for i in range(1, 7)] + [
    ("finger 1 m", 0.001), ("finger 2 m", 0.001)
]
MEASUREMENTS = [
    (f"{side} {key}", cap) for side in ("left", "right") for key, cap in ARM
] + [
    ("object 1 position m", 0.002), ("object 1 rotation rad", 0.01),
    ("object 2 position m", 0.002), ("object 2 rotation rad", 0.01),
    ("drawer 1 m", 0.002), ("drawer 2 m", 0.002),
]


def _rotation_rad(a: Trace, b: Trace) -> Trace:
    with np.errstate(invalid="ignore", divide="ignore"):
        a = a / np.hypot.reduce(a, axis=1, keepdims=True)
        b = b / np.hypot.reduce(b, axis=1, keepdims=True)
    minus = np.linalg.norm(a - b, axis=1)
    plus = np.linalg.norm(a + b, axis=1)
    return 4 * np.arctan2(np.minimum(minus, plus), np.maximum(minus, plus))


def _errors(a: Trace, b: Trace) -> Trace:
    if a.ndim != 2 or not a.size or a.shape[1] not in (31, 33):
        raise ValueError(f"expected steps with 31 or 33 fields, got {a.shape}")
    if a.shape != b.shape:
        raise ValueError(f"expected trace {a.shape}, got {b.shape}")
    delta = np.abs(a - b)
    fields = [delta[:, :16]]
    for start in (16, 23):
        quat = slice(start + 3, start + 7)
        fields.append(np.linalg.norm(delta[:, start : start + 3], axis=1))
        fields.append(_rotation_rad(a[:, quat], b[:, quat]))
    success = a[:, -1]
    mismatch = (success != b[:, -1]) | ~np.isin(success, [0, 1])
    return np.column_stack([*fields, delta[:, 30:-1], mismatch])


def _check(first: Trace, errors: Trace, limits: Trace) -> None:
    if limits.shape != errors.shape:
        raise ValueError(f"expected limits {errors.shape}, got {limits.shape}")
    failures = np.argwhere(~(errors <= limits))
    if failures.size:
        step, index = map(int, failures[0])
        last = errors.shape[1] - 1
        field = "success" if index == last else MEASUREMENTS[index][0]
        raise ValueError(
            f"inconclusive at step {step}: {field} difference "
            f"{errors[step, index]}, limit {limits[step, index]}"
        )
    if first[-1, -1] != 1:
        raise ValueError(f"step {len(first) - 1}: final success is false")


def freeze(runs: list[Trace]) -> Trace:
    if len(runs) != 5:
        raise ValueError(f"expected five baseline replays, got {len(runs)}")
    span = np.maximum.reduce([_errors(a, b) for a, b in combinations(runs, 2)])
    limits = [limit for _, limit in MEASUREMENTS[: span.shape[1] - 1]]
    _check(runs[0], span, np.broadcast_to([*limits, 0], span.shape))
    span[:, :-1] = np.maximum(span[:, :-1], 1e-6)
    return span


def check_control(first: Trace, control: Trace, tolerances: Trace) -> None:
    _check(first, _errors(first, control), tolerances)
