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


def test_excessive_json_nesting(tmp_path: Path) -> None:
    path = tmp_path / "nested.json"
    path.write_text("[" * 30_000 + "]" * 30_000)
    result = run_check(path)
    assert result.returncode == 2
    assert str(path) in result.stderr
    assert "Traceback" not in result.stderr


@pytest.mark.parametrize(
    ("name", "seed", "root", "reason"),
    [
        (" ", 0, "/assets", "name"),
        ("first", 0, "/assets", "duplicate"),
        ("second", True, "/assets", "seed"),
        ("second", -1, "/assets", "seed"),
        ("second", 2**31, "/assets", "seed"),
        ("second", 0, "objects", "asset_root"),
        ("second", 0, "/\ud800", "asset_root"),
    ],
)
def test_validate_all_cases_before_launch(
    tmp_path: Path, name: str, seed: int, root: str, reason: str
) -> None:
    path = tmp_path / "cases.json"
    first = case("first", 0, str(tmp_path))
    path.write_text(json.dumps([first, case(name, seed, root)]))
    result = run_check(path)
    assert result.returncode == 2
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


def make_instance(path: Path) -> None:
    path.mkdir(parents=True)
    (path / "asset_size.json").write_text("{}")
    (path / f"{path.name}.usd").touch()


def test_missing_incomplete_and_extra_pairs(tmp_path: Path) -> None:
    path = tmp_path / "cases.json"
    path.write_text(json.dumps([case("partial", 42, str(tmp_path))]))
    missing = run_check(path)
    assert missing.returncode == 1
    assert "partial" in missing.stderr
    assert "Pot_eval" in missing.stderr
    make_instance(tmp_path / "Pot_eval/cooking_pot_000000")
    make_instance(tmp_path / "Cooktop_eval/induction_cooktop_000000")
    partial = run_check(path)
    assert partial.returncode == 1
    assert "partial" in partial.stderr
    assert "000003" in partial.stderr
    for pair in ("000003", "000004", "000005"):
        make_instance(tmp_path / f"Pot_eval/cooking_pot_{pair}")
        make_instance(tmp_path / f"Cooktop_eval/induction_cooktop_{pair}")
    extra = run_check(path)
    assert extra.returncode == 1
    assert "unexpected preview output" in extra.stderr
    assert "000005: device=cpu" in extra.stderr


def test_reject_swapped_assets_with_correct_pair_ids(tmp_path: Path) -> None:
    path = tmp_path / "cases.json"
    path.write_text(json.dumps([case("swapped", 42, str(tmp_path))]))
    for pair in ("000000", "000003", "000004"):
        make_instance(tmp_path / f"Pot_eval/induction_cooktop_{pair}")
        make_instance(tmp_path / f"Cooktop_eval/cooking_pot_{pair}")
    result = run_check(path)
    assert result.returncode == 1
    assert "swapped, device=cpu: expected 000000 assignment" in result.stderr


def test_preview_with_special_characters_in_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output = tmp_path / "out\rput"
    output.mkdir()
    monkeypatch.setenv("TMPDIR", str(output))
    root = tmp_path / 'a"b\\test\n000099: device=demo'
    for pair in ("000000", "000003", "000004"):
        make_instance(root / f"Pot_eval/cooking_pot_{pair}")
        make_instance(root / f"Cooktop_eval/induction_cooktop_{pair}")
    path = tmp_path / "cases.json"
    path.write_text(json.dumps([case("quoted", 42, str(root))]))
    result = run_check(path)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("task", [{}, {"task": "relative.yaml"}])
def test_task_path(tmp_path: Path, task: dict[str, str]) -> None:
    path = tmp_path / "case.json"
    entry = case("cup", 42, str(tmp_path))
    entry["recording"] = {"seed": 42, **task}
    path.write_text(json.dumps([entry]))
    result = run_check(path, "task")
    assert result.returncode == 2
    assert "recording.task" in result.stderr
    assert task.get("task", "") in result.stderr
