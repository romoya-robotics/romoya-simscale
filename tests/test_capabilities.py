"""The version 1 capability contract as seen by a JSON reader."""

import json
from dataclasses import replace
from math import inf, nan
from types import MappingProxyType

import pytest

from simscale.configs import capabilities as cap
from simscale.configs.capabilities import ComputeMode, InputType, Source, Stage


def test_version_one_export() -> None:
    count = cap.Input(
        InputType.INTEGER,
        (Source.DEFAULT, Source.CLI),
        aliases=("--batch_size", "--num_envs"),
        default=1,
    )
    replay = cap.Command("replay.py", "replay", {"batch_size": count})
    task, robot = "Task-v0", "arm"
    teleop = cap.Combination(
        Stage.TELEOPERATION, task, robot, ComputeMode.HYBRID, "pad", "GPU only"
    )
    records = cap.Capabilities(
        tasks={task: ("item",)},
        robots=(robot,),
        controllers=("pad",),
        commands={Stage.REPLAY: replay},
        combinations=(
            cap.Combination(Stage.REPLAY, task, robot, ComputeMode.GPU),
            teleop,
        ),
        rules={
            "resume": cap.Rule(
                when=(("resume", cap.Operator.EQ, True),),
                require=(
                    ("dataset", cap.Operator.PRESENT, True),
                    ("batch_size", cap.Operator.GT, 1),
                    ("batch_size", cap.Operator.LE, {"ref": "capacity"}),
                ),
            ),
        },
        properties={
            "yaw": cap.Property(
                unit="degrees",
                targets=("item",),
                activation=(("rotate", cap.Operator.EQ, True),),
                meaning="Max yaw offset",
                limits=cap.Limits(cap.Bound(0, True), cap.Bound(90.5, False)),
                timing="reset",
                restoration="recording",
                sharing="environment",
            ),
        },
    )
    text = cap.export_json(records)
    document = json.loads(text)
    assert text == json.dumps(document, sort_keys=True, separators=(",", ":"))
    cap.check_format_version(document)
    cap.check_format_version({"format_version": 1, "future": {"x": 2}})
    assert type(document["format_version"]) is int
    assert document["combinations"][0]["supported"] is True
    assert document["combinations"][1]["supported"] is False
    assert document.pop("state_fields") == [
        {"name": f"{{object}}.{axis}_m", "unit": "m", "type": "number",
         "shape": [], "frame": "environment", "robots": "*",
         "tasks": "pipeline", "objects": "declared"}
        for axis in "xyz"
    ]
    assert document.pop("operators") == [
        {"name": name, "operands": operands, "result": "boolean"}
        for name, operands in (
            ("gt", ["field_m", "number_m"]), ("lt", ["field_m", "number_m"]),
            ("all", ["condition", "condition..."]),
            ("held", ["condition", "positive_integer"]),
            ("sequence", ["condition", "condition..."]),
        )
    ]
    assert document == json.loads("""
    {
      "format_version": 1,
      "tasks": {"Task-v0": ["item"]},
      "robots": ["arm"], "controllers": ["pad"],
      "compute_modes": ["hybrid", "gpu"],
      "commands": {"replay": {
        "script": "replay.py", "yaml_mode": "replay",
        "inputs": {"batch_size": {
          "type": "integer", "sources": ["default", "cli"],
          "aliases": ["--batch_size", "--num_envs"],
          "default": 1, "repeat": "last", "merge": "replace"
        }}
      }},
      "combinations": [
        {"stage": "replay", "task": "Task-v0", "robot": "arm",
         "compute_mode": "gpu", "supported": true},
        {"stage": "teleoperation", "task": "Task-v0", "robot": "arm",
         "compute_mode": "hybrid", "controller": "pad", "supported": false,
         "reason": "GPU only"}
      ],
      "rules": {"resume": {
        "when": [["resume", "=", true]],
        "require": [["dataset", "present", true], ["batch_size", ">", 1],
                    ["batch_size", "<=", {"ref": "capacity"}]]
      }},
      "properties": {"yaw": {
        "unit": "degrees", "targets": ["item"], "meaning": "Max yaw offset",
        "activation": [["rotate", "=", true]],
        "limits": {"min": {"value": 0, "inclusive": true},
                   "max": {"value": 90.5, "inclusive": false}},
        "timing": "reset", "restoration": "recording", "sharing": "environment"
      }}
    }
    """)


@pytest.mark.parametrize(
    ("policy", "expected"),
    [(cap.Merge.REPLACE, "replace"), (cap.Merge.RECURSIVE, "recursive")],
)
def test_explicit_map_merge_policy(policy: cap.Merge, expected: str) -> None:
    categories = cap.Input(InputType.MAP, (Source.CLI,), merge_override=policy)
    command = cap.Command("eval.py", "evaluation", {"categories": categories})
    records = cap.Capabilities(commands={Stage.EVALUATION: command})
    document = json.loads(cap.export_json(records))
    inputs = document["commands"]["evaluation"]["inputs"]
    assert inputs["categories"]["merge"] == expected
    assert "merge_override" not in inputs["categories"]


@pytest.mark.parametrize("kind", [t for t in InputType if t != InputType.MAP])
def test_non_maps_use_replacement(kind: InputType) -> None:
    item = InputType.INTEGER if kind == InputType.LIST else None
    field = cap.Input(kind, (Source.CLI,), item_type=item)
    assert field.merge == cap.Merge.REPLACE
    as_map = replace(field, type=InputType.MAP, item_type=None)
    assert as_map.merge == cap.Merge.RECURSIVE
    with pytest.raises(ValueError, match="recursive") as error:
        replace(field, merge_override=cap.Merge.RECURSIVE)
    assert kind.value in str(error.value)


def test_invalid_list_metadata() -> None:
    cli = (Source.CLI,)
    with pytest.raises(ValueError, match="item_type"):
        cap.Input(InputType.LIST, cli)
    with pytest.raises(ValueError, match="length"):
        cap.Input(InputType.MAP, cli, length=2)
    with pytest.raises(ValueError, match="-1"):
        cap.Input(InputType.LIST, cli, item_type=InputType.STRING, length=-1)
    with pytest.raises(ValueError, match="True"):
        cap.Input(InputType.LIST, cli, item_type=InputType.STRING, length=True)
    with pytest.raises(ValueError, match="item_type"):
        cap.Input(InputType.STRING, cli, item_type=InputType.STRING)


def test_input_metadata_and_unset_vs_null_defaults() -> None:
    pair = cap.Input(
        InputType.LIST, (Source.YAML,), item_type=InputType.NUMBER, length=2
    )
    metadata = {
        "range": pair,
        "asset": cap.Input(
            type=InputType.MAP,
            sources=(Source.RECORDING, Source.PROFILE, Source.CLI),
            repeat=cap.Repeat.APPEND,
            valid_names={"task": ("item", "tray")},
            required_roles={"task": ("item",)},
            consumers=("yaw",),
        ),
        "device": cap.Input(
            type=InputType.STRING,
            sources=(Source.DEFAULT, Source.YAML, Source.CLI),
            default=None,
            choices=("cpu", "cuda:0"),
            task_defaults={"task": None},
            robot_defaults=MappingProxyType({"arm": "cpu"}),
            devices={"cpu": ComputeMode.HYBRID, "cuda:0": ComputeMode.GPU},
        ),
    }
    command = cap.Command("example.py", "replay", metadata)
    records = cap.Capabilities(commands={Stage.REPLAY: command})
    document = json.loads(cap.export_json(records))
    inputs = document["commands"]["replay"]["inputs"]
    assert inputs["range"]["item_type"] == "number"
    assert inputs["range"]["length"] == 2
    asset = inputs["asset"]
    assert asset["type"] == "map"
    assert "default" not in asset
    assert asset["repeat"] == "append"
    assert asset["merge"] == "recursive"
    assert asset["valid_names"] == {"task": ["item", "tray"]}
    assert asset["required_roles"] == {"task": ["item"]}
    assert asset["consumers"] == ["yaw"]
    device = inputs["device"]
    assert device["type"] == "string"
    assert device["default"] is None
    assert device["choices"] == ["cpu", "cuda:0"]
    assert device["task_defaults"] == {"task": None}
    assert device["robot_defaults"] == {"arm": "cpu"}
    assert device["devices"] == {"cpu": "hybrid", "cuda:0": "gpu"}


@pytest.mark.parametrize("value", [True, False, 1.0, "1", None, 0, 2, [], {}])
def test_invalid_format_version(value: object) -> None:
    with pytest.raises(ValueError, match="format_version") as error:
        cap.check_format_version({"format_version": value})
    assert repr(value) in str(error.value)


@pytest.mark.parametrize("document", [{}, {"future": 1}])
def test_missing_format_version(document: object) -> None:
    with pytest.raises(ValueError, match="Missing format_version"):
        cap.check_format_version(document)


@pytest.mark.parametrize("document", [None, [], 1, "version"])
def test_non_object_document(document: object) -> None:
    message = "JSON object.*format_version"
    with pytest.raises(ValueError, match=message) as error:
        cap.check_format_version(document)
    assert repr(document) in str(error.value)


@pytest.mark.parametrize("value", [nan, inf, -inf])
def test_export_rejects_nonfinite_numbers(value: float) -> None:
    rule = cap.Rule(when=(), require=(("x", cap.Operator.GT, value),))
    with pytest.raises(ValueError):
        cap.export_json(cap.Capabilities(rules={"limit": rule}))


@pytest.mark.parametrize("value", [True, False, nan, inf, -inf])
def test_invalid_bound(value: float) -> None:
    with pytest.raises(ValueError, match=repr(value)):
        cap.Bound(value, inclusive=True)


def test_limits() -> None:
    closed = cap.Bound(1, True)
    opened = cap.Bound(1, False)
    cap.Limits(min=opened)
    cap.Limits(closed, closed)
    for lo, hi in [(closed, opened), (opened, closed), (opened, opened)]:
        with pytest.raises(ValueError, match="1"):
            cap.Limits(lo, hi)
    with pytest.raises(ValueError, match="2 > 1"):
        cap.Limits(cap.Bound(2, True), cap.Bound(1, True))


def test_reject_blank_exclusion_reason() -> None:
    with pytest.raises(ValueError, match="reason"):
        cap.Combination(Stage.REPLAY, "t", "r", ComputeMode.GPU, reason=" ")


@pytest.mark.parametrize(
    ("stage", "controller"),
    [
        (Stage.TELEOPERATION, None),
        (Stage.TELEOPERATION, ""),
        (Stage.TELEOPERATION, " "),
        (Stage.REPLAY, "pad"),
    ],
)
def test_invalid_controller(stage: Stage, controller: str | None) -> None:
    with pytest.raises(ValueError, match="controller"):
        cap.Combination(stage, "task", "arm", ComputeMode.GPU, controller)
