"""The version 1 capability contract as seen by a JSON reader."""

import json

import pytest

from simscale.configs.capabilities import (
    Capabilities,
    Combination,
    Command,
    ComputeMode,
    Input,
    Operator,
    Property,
    Rule,
    Source,
    Stage,
    check_format_version,
    export_json,
)


def test_version_one_export() -> None:
    count = Input(
        type="integer",
        sources=(Source.DEFAULT, Source.CLI),
        aliases=("--batch_size", "--num_envs"),
        default=1,
    )
    records = Capabilities(
        tasks={"Example-v0": ("item",)},
        robots=("arm",),
        controllers=("pad",),
        commands={
            Stage.REPLAY: Command(
                script="scripts/replay_data.py",
                yaml_mode="replay",
                inputs={"batch_size": count},
            ),
        },
        combinations=(
            Combination(Stage.REPLAY, "Example-v0", "arm", ComputeMode.GPU),
            Combination(
                Stage.TELEOPERATION,
                "Example-v0",
                "arm",
                ComputeMode.HYBRID,
                controller="pad",
                reason="Requires GPU physics",
            ),
        ),
        rules={
            "resume": Rule(
                when=(("resume", Operator.EQ, True),),
                require=(
                    ("batch_size", Operator.GT, 1),
                    ("batch_size", Operator.LE, {"ref": "capacity"}),
                ),
            ),
        },
        properties={
            "yaw": Property(
                unit="degrees",
                targets=("item",),
                activation=("rotate",),
                limits={"min": 0},
                timing="reset",
                restoration="recording",
                sharing="environment",
            ),
        },
    )
    payload = export_json(records)
    document = json.loads(payload)
    assert payload == json.dumps(
        document, sort_keys=True, separators=(",", ":")
    )
    check_format_version(document)
    assert type(document["format_version"]) is int
    assert document["combinations"][0]["supported"] is True
    assert document["combinations"][1]["supported"] is False
    assert document == {
        "format_version": 1,
        "tasks": {"Example-v0": ["item"]},
        "robots": ["arm"],
        "controllers": ["pad"],
        "compute_modes": ["hybrid", "gpu"],
        "commands": {
            "replay": {
                "script": "scripts/replay_data.py",
                "yaml_mode": "replay",
                "inputs": {
                    "batch_size": {
                        "type": "integer",
                        "sources": ["default", "cli"],
                        "aliases": ["--batch_size", "--num_envs"],
                        "default": 1,
                        "repeat": "last",
                        "merge": "replace",
                    }
                },
            }
        },
        "combinations": [
            {
                "stage": "replay",
                "task": "Example-v0",
                "robot": "arm",
                "compute_mode": "gpu",
                "supported": True,
            },
            {
                "stage": "teleoperation",
                "task": "Example-v0",
                "robot": "arm",
                "compute_mode": "hybrid",
                "controller": "pad",
                "supported": False,
                "reason": "Requires GPU physics",
            },
        ],
        "rules": {
            "resume": {
                "when": [["resume", "=", True]],
                "require": [
                    ["batch_size", ">", 1],
                    ["batch_size", "<=", {"ref": "capacity"}],
                ],
            }
        },
        "properties": {
            "yaw": {
                "unit": "degrees",
                "targets": ["item"],
                "activation": ["rotate"],
                "limits": {"min": 0},
                "timing": "reset",
                "restoration": "recording",
                "sharing": "environment",
            }
        },
        "state_fields": [],
        "operators": [],
    }


def test_unset_and_null_defaults_are_distinct() -> None:
    command = Command(
        script="example.py",
        yaml_mode="replay",
        inputs={
            "unset": Input(type="string", sources=(Source.CLI,)),
            "null": Input(
                type="string", sources=(Source.DEFAULT,), default=None
            ),
        },
    )
    records = Capabilities(commands={Stage.REPLAY: command})
    inputs = json.loads(export_json(records))["commands"]["replay"]["inputs"]
    assert "default" not in inputs["unset"]
    assert inputs["null"]["default"] is None


@pytest.mark.parametrize(
    "version", [True, False, 1.0, "1", None, 0, 2, [], {}]
)
def test_reject_invalid_format_version(version: object) -> None:
    with pytest.raises(ValueError, match="format_version"):
        check_format_version({"format_version": version})


@pytest.mark.parametrize("document", [{}, None, [], 1, "version"])
def test_missing_format_version(document: object) -> None:
    with pytest.raises(ValueError, match="format_version"):
        check_format_version(document)


def test_ignore_new_fields_in_known_version() -> None:
    check_format_version({"format_version": 1, "future": {"x": 2}})


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_export_rejects_nonfinite_numbers(value: float) -> None:
    rule = Rule(when=(), require=(("x", Operator.GT, value),))
    with pytest.raises(ValueError):
        export_json(Capabilities(rules={"limit": rule}))


def test_reject_blank_exclusion_reason() -> None:
    with pytest.raises(ValueError, match="reason"):
        Combination(Stage.REPLAY, "task", "arm", ComputeMode.GPU, reason=" ")


@pytest.mark.parametrize(
    ("stage", "controller"),
    [
        (Stage.TELEOPERATION, None),
        (Stage.TELEOPERATION, ""),
        (Stage.REPLAY, "pad"),
    ],
)
def test_only_teleoperation_requires_controller(
    stage: Stage,
    controller: str | None,
) -> None:
    with pytest.raises(ValueError, match="controller"):
        Combination(
            stage, "task", "arm", ComputeMode.GPU, controller=controller
        )
