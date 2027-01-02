import json
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import pytest

from scripts import check_capabilities as cli

REVS = {"head": "a", "base": "b", "first": "c"}
PATH = "\r"
EVAL = ["evaluation", "task", "arm", "gpu"]
PAD = ["teleoperation", "task", "arm", "hybrid", "pad"]
SCHEMA = {"layout": ["a", "b"], "action_order": ["yaw"],
          "fields": {"action": ["float32", [1], "rad"]}}
RUN = {"command": "replay", "inputs": {}, "seed": 0, "exit": 0, "output": "a",
       "names": ["arm"], "options": ["--seed"], "defaults": {"seed": 42}}
BASE: cli.Record = {"mode": "state", "format": "hdf5", "combination": EVAL}


def run(s: cli.Record, *cases: cli.Record, error: str | None = None,
        **extra: object) -> None:
    scope = {"run": {"changed": False, "paths": [PATH]} | s, **extra}
    with pytest.raises(ValueError, match=error) if error else nullcontext():
        cli.check(scope, list(cases), REVS, {PATH}, False, {PATH})


def case(s: cli.Record, role: str = "head", /, **result: object) -> cli.Record:
    out = {} if "workers" in result else {"episodes": 1, "schema": SCHEMA}
    return dict(s, id=f"run@{role}", revision=REVS[role],
                result=dict(RUN, output_dir=role) | out | result)


@pytest.mark.parametrize("role", ["head", "base", "first"])
@pytest.mark.parametrize(("key", "bad"), [
    ("case", None), ("result", None), ("revision", "old"), ("output_dir", ""),
    ("command", "other"), ("inputs", {"batch": 2}), ("seed", 1), ("exit", 1),
    ("exit", False), ("episodes", 0), ("schema", dict(SCHEMA, fields={})),
    ("schema", dict(SCHEMA, action_order=["roll"])), ("names", ["other"]),
    ("alias", "in"), ("alias", "out"),
    ("output", "a/."), ("output", "a/"), ("output", "a/b/.."),
    ("options", ["--other"]), ("defaults", {"seed": 1}), ("output", "../a"),
])
def test_comparison(tmp_path: Path, role: str, key: str, bad: object) -> None:
    s = dict(BASE, kind="compatibility", combination=["replay", *EVAL[1:]])
    rows = {r: case(s, r) for r in REVS}
    rows["base"] = case(s, "base", schema=dict(SCHEMA, layout=["b", "a"]))
    run(s, *rows.values())
    if key in ("case", "result"):
        parent, field = (rows, role) if key == "case" else (rows[role], key)
        del parent[field]
    elif key == "alias":
        out = tmp_path / role
        out.mkdir()
        link = (tmp_path if bad == "in" else out) / "link"
        link.symlink_to(out if bad == "in" else tmp_path)
        rows[role] = case(s, role, output_dir=str(out), output=str(link / "a"))
    elif key == "revision":
        rows[role][key] = bad
    else:
        path = Path.cwd() / "tmp/.." / ("base" if role == "head" else "head")
        value = str(path) if key == "output_dir" else bad
        rows[role] = case(s, role, **{key: value})
    run(s, *rows.values(), error="run@" if role == "head" else f"run@{role}")


@pytest.mark.parametrize(("key", "bad"), [
    ("missing", None), ("extra", None), ("draws", []), ("draws", [300, 300]),
    ("updates", []), ("updates", [300, 300]), ("value", 700), ("draws", [700]),
    ("both", 299), ("both", 1201), ("both", 400), ("cycle", None),
    ("unused", None), ("same_as", None), ("target", None), ("shared", None),
])
def test_property(key: str, bad: object) -> None:
    sample: cli.Record = {"draws": 1, "updates": 1}
    idle: cli.Record = {"draws": 0, "updates": 0, "same_as": "scene/30"}
    expected = {"scene/30": sample, "scene/60": sample, "scene/31": idle}
    s = dict(BASE, kind="property", property="intensity", setting="variable",
             reset=False, timing="step", range=[300, 1200], expected=expected)
    events: dict[str, cli.Record] = {
        "scene/30": {"draws": [300], "updates": [300], "value": 300},
        "scene/31": {"draws": [], "updates": [], "value": 300},
        "scene/60": {"draws": [400], "updates": [400], "value": 400},
    }
    row = case(s, observations=events)
    run(s, row)
    if key == "missing":
        del events["scene/31"]
    elif key == "target":
        for mapping in (expected, events):
            mapping["scene/arm/60"] = mapping.pop("scene/60")
    elif key in ("same_as", "shared"):
        idle["updates"] = 1
        events["scene/31"]["updates"] = [300]
        if key == "shared":
            idle["shared_from"] = idle.pop("same_as")
            run(s, row)
            events["scene/31"].update(value=400, updates=[400])
    elif key == "unused":
        idle.update(draws=1, unused="restored")
        events["scene/31"]["draws"] = [300]
        run(s, row)
        del idle["unused"]
    elif key == "cycle":
        idle["same_as"] = "scene/31"
    elif key == "extra":
        events["scene/32"] = events["scene/31"]
    elif key == "both":
        events["scene/30"].update(draws=[bad], updates=[bad], value=bad)
        events["scene/31"]["value"] = bad
    else:
        events["scene/30"][key] = bad
    run(s, row, error="expected" if bad in ([], [300, 300]) else ".")


@pytest.mark.parametrize("enabled", [True, False])
@pytest.mark.parametrize(("v", "eq"), [(0, 0.0), ([0, 1], [0.0, 1.0])])
def test_choices(enabled: bool, v: object, eq: object) -> None:
    counts = {"draws": 0, "updates": int(enabled), "value": v}
    seen: cli.Record = {"draws": [], "updates": [v] * enabled, "value": eq}
    expected, events = {"a/1": counts}, {"a/1": seen}
    s = dict(BASE, kind="property", property="xyz", reset=True, timing="reset",
             setting="fixed" if enabled else "disabled", choices=[v],
             expected=expected)
    row = case(s, observations=events)
    run(s, row, error="Too few")
    expected["a/2"], events["a/2"] = counts, seen
    run(s, row)
    seen["value"] = False
    run(s, row, error=".")
    counts["updates"] = 1
    seen.update(updates=[v], value=v)
    if enabled:
        counts["draws"], seen["draws"] = 2, [v, v]
        run(s, row, error=".")
        s.update(setting="variable", choices=[v, eq, 2])
        counts["draws"], seen["draws"] = 1, [v]
        events["a/2"] = {"draws": [eq], "updates": [eq], "value": eq}
    run(s, case(s, observations=events), error=".")


@pytest.mark.parametrize("mode", ["state", "dry-run", "resume-complete"])
def test_exclusion(mode: str) -> None:
    s = dict(BASE, kind="exclusion", mode=mode)
    rows = [case(s, r, reason="CPU", citation="a:1") for r in ("head", "base")]
    run(s, *rows)
    run(dict(s, combination=["short"]), error="short")
    run(dict(s, new=True), dict(rows[0], new=True))
    run(s, rows[0], error="run@base")
    run(s, *rows, case(s, "first"), error="Unexpected cases")
    run(s, *rows, *rows, error="Duplicate key: run@head")
    limit = dict(s, kind="restriction")
    run(limit, dict(rows[0], **limit), error="affected")


@pytest.mark.parametrize(("kind", "bad"), [
    ("support", {"schema": dict(SCHEMA, layout=[None])}),
    ("support", {"schema": dict(SCHEMA, action_order=[False])}),
    ("support", {"schema": dict(SCHEMA, fields={"x": ["int", [-1], "m"]})}),
    ("support", {"schema": dict(SCHEMA, fields={"": ["int", [1], "m"]})}),
    ("support", {"reused_from": "prior", "justification": "identical"}),
    ("support", {"output": "."}), ("support", {"output": "a\0b"}),
    ("support", {"exit": 0}), ("support", {"seed": -1}),
    ("support", {"seed": 0.5}), ("support", {"seed": 2**31}),
    ("support", {"client": "other"}), ("restriction", {"client": "other"}),
    ("restriction", {"exit": 0}), ("restriction", {"failure": ""}),
])
def test_controller(kind: str, bad: cli.Record) -> None:
    s = dict(BASE, kind=kind, combination=PAD, affected="gain")
    data = {"client": "pad", "client_command": "simulate", "failure": "gain",
            "reason": "gain", "exit": None if kind == "support" else 1}
    run(s, case(s, **data))
    if kind == "restriction":
        run(s, case(s, **dict(data, exit=None, seed=-1)))
        run(s, case(s, **dict(data, exit=0, failed_check="no episode")))
    else:
        for invalid in (dict(s, format="csv"), dict(s, mode="dry-run")):
            run(invalid, case(invalid, **data), error=".")
    run(s, case(s, **(data | bad)), error="other" if "client" in bad else ".")


@pytest.mark.parametrize("mode", ["dry-run", "resume-complete"])
@pytest.mark.parametrize("change", [{}, {"episodes": 1}, {"workers": 1},
    {"pairs": [None]}, {"inputs": {}}, {"seed": 2**32}])
def test_preview(mode: str, change: cli.Record) -> None:
    s = dict(BASE, kind="compatibility", mode=mode)
    data = {"seed": 2**32 - 1, "workers": 0, "pairs": ["a", "b"],
            "inputs": {"saved": ["b", "a"]}}
    rows = [case(s, r, **(data | change)) for r in ("head", "base")]
    valid = not change or ("inputs" in change and mode == "dry-run")
    run(dict(s, baselines=["base"]), *rows, error=None if valid else ".")


def test_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    lock = '[[package]]\nname="isaaclab"\nversion="3"\nsource={git="repo#x"}'
    s = dict(BASE, kind="condition", combination=PAD, condition="x",
             expected={"x": 1})
    client = {"client": "pad", "client_command": "simulate"}
    row = case(s, observations={"x": 1}, reused_from="d" * 40, **client,
               justification="Same claim, inputs, code and lock")
    run(other := dict(s, changed=False, paths=[]))
    scope = {"run": dict(other, paths=[PATH]), "other": other}
    (tmp_path / "scope.json").write_text(json.dumps(scope))
    (tmp_path / "cases.json").write_text(json.dumps([row]))

    def git(cmd: list[str]) -> bytes:
        if cmd[1] == "show":
            return lock.replace("x", cmd[2][0] if upgrade else "x").encode()
        refs = {"rev-parse": "a", "merge-base": "b", "cat-file": "commit"}
        return refs.get(cmd[1], PATH + "\0").encode()

    args = ["check", str(tmp_path / "cases.json")]
    with patch.object(cli, "check_output", git), patch("sys.argv", args):
        upgrade = False
        cli.main()
        assert "d" * 40 in json.loads(capsys.readouterr().out)
        upgrade = True
        with pytest.raises(SystemExit, match="2"):
            cli.main()
        assert "other@head" in capsys.readouterr().err
    run(s, row, other=dict(other, changed=True), error="other@head")
    run(s, row, other=dict(other, paths=["typo"]), error=r"scope\.json.*typo")
    run(s, case(s, observations={}, **client), error=".")
