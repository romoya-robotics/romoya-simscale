from pathlib import Path

import pytest

from simscale.configs.pipeline_task import load_task
from simscale.envs.conditions import TaskProgress


@pytest.fixture
def path(tmp_path: Path) -> Path:
    scene = tmp_path / "scene.usd"
    scene.touch()
    path = tmp_path / "task.yaml"
    data = Path("tests/pipeline_task.yaml").read_text()
    path.write_text(data.replace("SCENE", str(scene)))
    return path

def test_independent_stages_and_resets(path: Path) -> None:
    task = load_task(path)
    assert task.start_poses[0].orientation_xyzw == (1, 0, 0, 0)
    progress = TaskProgress(task)
    high, low = {"cup.z_m": 2.0, "box.x_m": 0.0}, {"cup.z_m": 1.0}
    with pytest.raises(ValueError, match=r"cup\.z_m"):
        progress.step(0, 0, {"cup.z_m": float("nan"), "box.x_m": 0})
    for slot in (0, 1):
        assert progress.step(slot, 0, high) == (False, (False, None, None))
        assert progress.step(slot, 0, {}) == (False, (False, None, None))
        assert progress.step(slot, 1, high) == (False, (True, None, None))
    progress.reset(0)
    assert progress.step(1, 2, high)[0]
    assert progress.step(1, 3, low) == (True, (False, None, None))
    for step, state in enumerate((high, low, high, high, high)):
        assert progress.step(0, step, state)[0] == (step == 4)
    progress.reset(0)
    assert not progress.step(0, 0, high)[0]

@pytest.mark.parametrize("operator, completion", [("sequence", 3), ("all", 1)])
def test_active_steps(path: Path, operator: str, completion: int) -> None:
    path.write_text(path.read_text().replace("sequence", operator))
    progress = TaskProgress(load_task(path))
    poses = {"cup.z_m": 2.0, "box.x_m": 1.0}
    assert not progress.step(0, 0, poses)[0]
    poses["box.x_m"] = 0
    with pytest.raises(ValueError):
        progress.step(0, 2, poses)
    for step in range(1, completion + 1):
        assert progress.step(0, step, poses)[0] == (step == completion)

@pytest.mark.parametrize(("old", "new"), [
    *[("2]", f"{n}]") for n in ("true", "2.0", "0", "-1")],
    *[("cup.z_m", v) for v in ("!!bool bad", "!!int ''", "!!timestamp bad")],
    ("SCENE", "simscale/robot/yam/arm/yam.usd"), ("SCENE", __file__),
    ("1.0000001", "2"), ("operator: gt", "operator: other"),
    *[(f"object_name: {o}", "object_name: other") for o in ("cup", "box")],
    ("cup.z_m", "a.z_m"), ("cup.z_m", "cup.v"), ("[1, 0, 0]", "[-1, 0, 0]"),
    *[("min_yaw_rad: 0", f"min_yaw_rad: {v}")
      for v in (".nan", "-1.0e+307", "0.05000000000000001")],
    ("[cup, box]", "[cup, box, cup]"), (", end_signal: *hold", ""),
    ("name: lift", "name: lift\nname: drop"), ("lift", r'"\UFFFFFFFF"'),
    ("[cup, box]", "!!set {cup, box}"), ("name: lift", "? [a]\n: lift"),
    ("arm: right", "end_signal: *hold"), ("success:", "  - *pose\nsuccess:")])
def test_invalid_task(path: Path, old: str, new: str) -> None:
    old = old.replace("SCENE", str(path.with_name("scene.usd")))
    path.write_text(path.read_text().replace(old, new))
    location = path.name + (".*line " if new.startswith("!!") else "")
    with pytest.raises(ValueError, match=location):
        load_task(path)

def test_success_and_subtask_holds_are_independent(path: Path) -> None:
    path.write_text(path.read_text().replace(
        "    - {operator: lt, operands: [box.x_m, 1]}\n", ""))
    progress = TaskProgress(load_task(path))
    state = {"cup.z_m": 2}
    assert progress.step(0, 0, state) == (False, (False, None, None))
    assert not progress.step(0, 1, state)[0]
    assert progress.step(0, 2, state)[0]
