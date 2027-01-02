import json
import subprocess
import sys
from pathlib import Path

import pytest


def case(name: str, seed: int, root: str) -> dict[str, object]:
    return {
        "name": name,
        "recording": {"seed": seed},
        "job": {"asset_root": root},
    }


def run_check(
    path: Path, suite: str = "standalone"
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "scripts/check_pipeline.py", suite, path],
        capture_output=True,
        text=True,
        check=False,
    )


def test_preview_both_devices_for_each_case(tmp_path: Path) -> None:
    root = str(Path("objects").absolute())
    cases = [case("first", 0, root), case("last", 2**31 - 1, root)]
    path = tmp_path / "two cases.json"
    path.write_text(json.dumps(cases))
    result = run_check(path)
    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines() == [
        f"{name}: evaluation preview passed on device={device}"
        for name in ("first", "last")
        for device in ("cpu", "0")
    ]


@pytest.mark.parametrize(
    ("contents", "reason"),
    [
        ("[", "line 1"),
        ("[]", "nonempty"),
        ("{}", "array"),
        ("[null]", "case 1"),
        (
            '[{"name":"x","recording":null,"job":{"asset_root":"/"}}]',
            "recording",
        ),
        ('[{"name":"x","recording":{"seed":0},"job":[]}]', "job"),
        (
            '[{"name":"x","recording":{"seed":0},'
            '"job":{"asset_root":"/","target":NaN}}]',
            "NaN",
        ),
        (
            '[{"name":"x","name":"y","recording":{"seed":0},'
            '"job":{"asset_root":"/"}}]',
            "duplicate",
        ),
    ],
)
def test_invalid_case_file(tmp_path: Path, contents: str, reason: str) -> None:
    path = tmp_path / "cases.json"
    path.write_text(contents)
    result = run_check(path)
    assert result.returncode == 2
    assert str(path) in result.stderr
    assert reason in result.stderr


@pytest.mark.parametrize(
    ("name", "seed", "root", "reason"),
    [
        (" ", 0, "/assets", "name"),
        ("first", 0, "/assets", "duplicate"),
        ("second", True, "/assets", "seed"),
        ("second", -1, "/assets", "seed"),
        ("second", 2**31, "/assets", "seed"),
        ("second", 0, "objects", "asset_root"),
    ],
)
def test_validate_all_cases_before_launch(
    tmp_path: Path, name: str, seed: int, root: str, reason: str
) -> None:
    path = tmp_path / "cases.json"
    first = case("first", 0, str(tmp_path))
    path.write_text(json.dumps([first, case(name, seed, root)]))
    result = run_check(path)
    assert result.returncode != 0
    assert reason in result.stderr
    assert "case 2" in result.stderr
    assert "Pot_eval" not in result.stderr


def test_reject_relative_path_and_unknown_suite(tmp_path: Path) -> None:
    relative = run_check(Path("cases.json"))
    assert relative.returncode != 0
    assert "absolute" in relative.stderr
    unknown = run_check(tmp_path / "cases.json", "release")
    assert unknown.returncode != 0
    assert "release" in unknown.stderr


def test_failed_evaluator_and_incomplete_preview(tmp_path: Path) -> None:
    path = tmp_path / "cases.json"
    path.write_text(json.dumps([case("partial", 42, str(tmp_path))]))
    missing = run_check(path)
    assert missing.returncode == 1
    assert "partial" in missing.stderr
    assert "Pot_eval" in missing.stderr
    for category in ("Pot_eval", "Cooktop_eval"):
        instance = tmp_path / category / "instance_000000"
        instance.mkdir(parents=True)
        (instance / "asset_size.json").write_text("{}")
        (instance / "instance_000000.usd").touch()
    partial = run_check(path)
    assert partial.returncode == 1
    assert "partial" in partial.stderr
    assert "000003" in partial.stderr
