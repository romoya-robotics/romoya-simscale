"""Evaluate task success and end signals once per environment step."""

from collections.abc import Mapping
from math import isfinite

from simscale.configs import pipeline_task as spec

type Result = tuple[bool, tuple[bool | None, ...]]
type Counts = dict[tuple[int, ...], int]

class TaskProgress:
    def __init__(self, task: spec.TaskSpec) -> None:
        self.task = task
        self.history: dict[int, tuple[int, Result, Counts]] = {}

    def reset(self, env_id: int) -> None:
        self.history.pop(env_id, None)

    def step(self, env_id: int, step_id: int,
             state: Mapping[str, float]) -> Result:
        if previous := self.history.get(env_id):
            last, result, counts = previous
            if last == step_id:
                return result
            if step_id != last + 1:
                raise ValueError(f"expected step {last + 1}, got {step_id}")
            counts = counts.copy()
        else:
            counts: Counts = {}

        def evaluate(node: spec.Condition, path: tuple[int, ...]) -> bool:
            if isinstance(node, spec.Compare):
                field, bound = node.operands
                x = float(state[field])
                if not isfinite(x):
                    raise ValueError(f"nonfinite {field}: {x}")
                return x > bound if node.operator == spec.Op.GT else x < bound
            idx = counts.get(path, 0)
            if isinstance(node, spec.Held):
                child, steps = node.operands
                counts[path] = idx + 1 if evaluate(child, (*path, 0)) else 0
                return counts[path] >= steps
            parts = node.operands
            if node.operator == spec.Op.ALL:
                checks = [evaluate(c, (*path, j)) for j, c in enumerate(parts)]
                return all(checks)
            while idx < len(parts) and evaluate(parts[idx], (*path, idx)):
                idx += 1
            counts[path] = idx
            return idx == len(parts)

        signals = tuple(
            evaluate(s.end_signal, (i,)) if s.end_signal else None
            for i, s in enumerate(self.task.subtasks, 1))
        result = evaluate(self.task.success, (0,)), signals
        self.history[env_id] = step_id, result, counts
        return result
