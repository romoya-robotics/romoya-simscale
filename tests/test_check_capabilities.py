import json
from pathlib import Path

import pytest

from scripts.check_capabilities import Record, check, locks, simulator_changed

REVS = {"head": "a", "base": "b", "first": "c"}
PATH = "scripts/replay_data.py"
REPLAY = ["replay", "task", "arm", "gpu"]
EVAL = ["evaluation", "task", "arm", "gpu"]
PAD = ["teleoperation", "task", "arm", "hybrid", "pad"]
SCHEMA = {"layout": ["demo"], "action_order": ["yaw"],
          "fields": {"action": ["float32", [1], "rad"]}}
RUN: Record = {"command": "replay", "inputs": {}, "seed": 0, "exit": 0,
               "episodes": 1, "schema": SCHEMA, "names": ["arm"],
               "options": ["--seed"], "defaults": {"seed": 42}}


def plan(kind: str, **fields: object) -> Record:
    return {"kind": kind, "mode": "state", "format": "hdf5",
            "combination": REPLAY} | fields


def run(root: Path, scenario: Record, *cases: Record,
        upgrade: bool = False, **extra: object) -> None:
    scope = {"run": dict(scenario, changed=False, paths=[PATH]), **extra}
    (root / "scope.json").write_text(json.dumps(scope))
    path = root / "cases.json"
    path.write_text(json.dumps(cases))
    check(path, REVS, set() if upgrade else {PATH}, upgrade, {PATH})


def case(scenario: Record, role: str = "head", /, **result: object) -> Record:
    return dict(scenario, id=f"run@{role}", revision=REVS[role],
                result=RUN | {"output": role} | result)


@pytest.mark.parametrize("role", ["head", "base", "first"])
@pytest.mark.parametrize(("key", "bad"), [
    ("case", None), ("result", None), ("revision", "old"), ("output", None),
    ("command", "other"), ("inputs", {"batch": 2}), ("seed", 1),
    ("exit", False), ("episodes", 0), ("schema", dict(SCHEMA, fields={})),
    ("schema", dict(SCHEMA, action_order=["roll"])), ("names", ["other"]),
    ("options", ["--other"]), ("defaults", {"seed": 1}),
])
def test_comparison(tmp_path: Path, role: str, key: str, bad: object) -> None:
    s = plan("compatibility")
    rows = {r: case(s, r) for r in REVS}
    run(tmp_path, s, *rows.values())
    if key == "case":
        del rows[role]
    elif key == "result":
        del rows[role][key]
    elif key == "revision":
        rows[role][key] = bad
    else:
        if key == "output":
            bad = "tmp/../base" if role == "head" else "tmp/../head"
        rows[role] = case(s, role, **{key: bad})
    with pytest.raises(ValueError, match="run@"):
        run(tmp_path, s, *rows.values())


@pytest.mark.parametrize(("key", "bad"), [
    ("missing", None), ("extra", None), ("draws", []), ("draws", [300, 300]),
    ("updates", []), ("updates", [300, 300]), ("value", 700), ("draws", [700]),
    ("both", 299), ("both", 400), ("cycle", None), ("single", None),
    ("unused", None),
])
def test_property(tmp_path: Path, key: str, bad: object) -> None:
    sample = {"draws": 1, "updates": 1}
    idle: Record = {"draws": 0, "updates": 0, "same_as": "scene/30"}
    expected = {"scene/30": sample, "scene/60": sample, "scene/31": idle}
    s = plan("property", property="intensity", setting="variable", reset=False,
             timing="interval", range=[300, 1200], expected=expected)
    events: dict[str, Record] = {
        "scene/30": {"draws": [300], "updates": [300], "value": 300},
        "scene/31": {"draws": [], "updates": [], "value": 300},
        "scene/60": {"draws": [400], "updates": [400], "value": 400},
    }
    row = case(s, observations=events)
    run(tmp_path, s, row, upgrade=True)
    if key == "missing":
        del events["scene/31"]
    elif key == "single":
        del expected["scene/60"], events["scene/60"]
    elif key == "unused":
        del idle["same_as"]
        idle.update(draws=1, value=300)
        events["scene/31"]["draws"] = [300]
    elif key in ("cycle", "extra"):
        events["scene/32"] = events["scene/31"]
        if key == "cycle":
            idle["same_as"] = "scene/32"
            expected["scene/32"] = dict(idle, same_as="scene/31")
    elif key == "both":
        events["scene/30"].update(draws=[bad], updates=[bad], value=bad)
        events["scene/31"]["value"] = bad
    else:
        events["scene/30"][key] = bad
    with pytest.raises(ValueError):
        run(tmp_path, s, row, upgrade=True)


@pytest.mark.parametrize("enabled", [True, False])
def test_fixed_or_disabled(tmp_path: Path, enabled: bool) -> None:
    keys = ("arm/1", "arm/2")
    counts = {"draws": 0, "updates": int(enabled), "value": 0}
    s = plan("property", property="offset_rad", reset=True, timing="reset",
             setting="fixed" if enabled else "disabled", choices=[0],
             expected=dict.fromkeys(keys, counts))
    seen: Record = {"draws": [], "updates": [0] * enabled, "value": 0.0}
    row = case(s, observations=dict.fromkeys(keys, seen))
    run(tmp_path, s, row)
    seen["value"] = False
    with pytest.raises(ValueError):
        run(tmp_path, s, row)


def test_exclusion(tmp_path: Path) -> None:
    s = plan("exclusion")
    rows = [case(s, r, reason="CPU only", citation="replay.py:10")
            for r in ("head", "base")]
    run(tmp_path, s, *rows)
    for invalid in (rows[:1], rows * 2):
        with pytest.raises(ValueError):
            run(tmp_path, s, *invalid)


@pytest.mark.parametrize(("kind", "bad"), [
    ("support", {"client": "other"}), ("restriction", {"client": "other"}),
    ("restriction", {"exit": 0}), ("restriction", {"failure": ""}),
])
def test_controller(tmp_path: Path, kind: str, bad: Record) -> None:
    s = plan(kind, combination=PAD)
    result = {"client": "pad", "client_command": "simulate", "failure": "gain",
              "reason": "gain", "exit": None if kind == "support" else 1}
    run(tmp_path, s, case(s, **result))
    with pytest.raises(ValueError):
        run(tmp_path, s, case(s, **(result | bad)))


@pytest.mark.parametrize("mode", ["dry-run", "resume-complete"])
def test_preview(tmp_path: Path, mode: str) -> None:
    s = plan("compatibility", mode=mode, combination=EVAL)
    scope = dict(s, baselines=["base"])
    result = {"workers": 0, "pairs": ["a"], "inputs": {"saved": ["a"]}}
    faults: list[Record] = [{}, {"workers": 1}, {"pairs": [None]},
                            {"inputs": {}}]
    for bad in faults:
        rows = [case(s, r, **(result | bad)) for r in ("head", "base")]
        if not bad or ("inputs" in bad and mode == "dry-run"):
            run(tmp_path, scope, *rows)
        else:
            with pytest.raises(ValueError):
                run(tmp_path, scope, *rows)


def test_lock_change(tmp_path: Path) -> None:
    lock = '[[package]]\nname="isaaclab"\nversion="3"\nsource={git="repo#abc"}'
    before = locks(lock)
    assert simulator_changed(locks(lock.replace("abc", "def")), before)
    assert not simulator_changed(before, before)
    s = plan("condition", condition="yaw", expected={"unit": "rad"})
    row = case(s, observations={"unit": "rad"}, reused_from="prior",
               justification="Same claim, inputs, code and lock")
    other = dict(s, changed=False, paths=[])
    run(tmp_path, s, row, other=other)
    with pytest.raises(ValueError, match="other@head"):
        run(tmp_path, s, row, other=other, upgrade=True)
    with pytest.raises(ValueError, match="typo"):
        run(tmp_path, s, row, other=dict(other, paths=["typo"]))
    with pytest.raises(ValueError):
        run(tmp_path, s, case(s, observations={}))
