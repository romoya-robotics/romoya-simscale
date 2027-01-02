from pathlib import Path
from random import Random

import numpy as np
import pytest
import yaml

from simscale.configs.pipeline_task import PoseRange, TaskSpec, load_task
from simscale.envs.conditions import TaskProgress


def load_example(tmp_path: Path, old: str, new: str) -> TaskSpec:
    scene = tmp_path / "scene #1.usd"
    scene.touch()
    data = Path("tests/pipeline_task.yaml").read_text()
    quoted = yaml.safe_dump(str(scene), default_style='"').strip()
    path = tmp_path / "task.yaml"
    path.write_text(data.replace(old, new).replace("SCENE", quoted))
    return load_task(path)

def test_world_yaw_preserves_stretch() -> None:
    basis = np.array([[0.0, 2, 0], [-3, 0, 0], [0, 0, 4]])
    p_m, yaw_rad = (1, 2, 3), np.pi / 2
    pose = PoseRange("cup", p_m, p_m, yaw_rad, yaw_rad, (0.5, 0.5, 0.5, 0.5))
    np.testing.assert_allclose(pose.sample(basis, Random(1)), [
        [-2, 0, 0, 0], [0, 0, 3, 0], [0, 4, 0, 0], [1, 2, 3, 1]], atol=1e-14)
    exported = PoseRange("cup", p_m, p_m, yaw_rad, yaw_rad)
    np.testing.assert_allclose(exported.sample(-basis, Random(1)), [
        [2, 0, 0, 0], [0, 3, 0, 0], [0, 0, -4, 0], [1, 2, 3, 1]], atol=1e-14)

@pytest.mark.parametrize("lt", ["", "{operator: lt, operands: [box.x_m, 1]},"])
def test_independent_stages_and_resets(tmp_path: Path, lt: str) -> None:
    task = load_example(tmp_path, lt, "")
    assert task.start_poses[0].orientation_xyzw == (1, 0, 0, 0)
    progress = TaskProgress(task)
    high = {"cup.z_m": 2.0} if lt else {"cup.z_m": 2.0, "box.x_m": 0.0}
    low = {"cup.z_m": 1.0}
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
def test_active_steps(tmp_path: Path, operator: str, completion: int) -> None:
    progress = TaskProgress(load_example(tmp_path, "sequence", operator))
    poses = {"cup.z_m": 2.0, "box.x_m": 1.0}
    assert not progress.step(0, 0, poses)[0]
    poses["box.x_m"] = 0
    with pytest.raises(ValueError):
        progress.step(0, 2, poses)
    for step in range(1, completion + 1):
        assert progress.step(0, step, poses)[0] == (step == completion)

@pytest.mark.parametrize(("old", "new"), [
    *[("2]", f"{n}]") for n in ("true", "2.0", "0", "-1")],
    *[("cup.z_m", v) for v in ("a.z_m", "cup.v", "!!bool bad", "!!int ''",
                               "!!timestamp bad", "!!binary Y3VwLnpfbQ==")],
    ("SCENE", "simscale/robot/yam/arm/yam.usd"), ("SCENE", __file__),
    ("1.0000001", "2"), ("operator: gt", "operator: other"),
    *[(f"object_name: {o}", "object_name: other") for o in ("cup", "box")],
    ("lift", "!!binary bGlmdA=="), ("[1, 0, 0]", "[-1, 0, 0]"),
    *[("min_yaw_rad: 0", f"min_yaw_rad: {v}")
      for v in (".nan", "-1.0e+307", "0.05000000000000001")],
    ("[cup, box]", "[cup, box, cup]"), (", end_signal: *hold", ""),
    ("name: lift", "name: lift\nname: drop"), ("lift", r'"\UFFFFFFFF"'),
    ("[cup, box]", "!!set {cup, box}"), ("name: lift", "? [a]\n: lift"),
    ("arm: right", "end_signal: *hold"), ("success:", "  - *pose\nsuccess:")])
def test_invalid_task(tmp_path: Path, old: str, new: str) -> None:
    location = r"task\.yaml" + (".*line " if new.startswith("!!") else "")
    with pytest.raises(ValueError, match=location):
        load_example(tmp_path, old, new)
