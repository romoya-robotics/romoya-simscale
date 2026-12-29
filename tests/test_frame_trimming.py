import runpy
import sys
from contextlib import closing
from pathlib import Path

import pytest

from simscale.configs.schema import RecordingCfg
from simscale.utils.recorders import LeRobotRecorderManager


@pytest.mark.parametrize("first,last", [(-1, 1), (4, -1)])
def test_invalid_trim_before_recording(
    tmp_path: Path, first: int, last: int
) -> None:
    root = tmp_path / "robot"
    with (
        pytest.raises(ValueError, match="-1"),
        closing(
            LeRobotRecorderManager(
                repo_id="local/test",
                root=str(root),
                discard_first_n_frames=first,
                discard_last_n_frames=last,
            )
        ),
    ):
        pass
    assert not root.exists()


@pytest.mark.parametrize("first,last", [(-1, 1), (4, -1)])
def test_invalid_trim_in_config(first: int, last: int) -> None:
    with pytest.raises(ValueError, match="-1"):
        RecordingCfg(discard_first_n_frames=first, discard_last_n_frames=last)


@pytest.mark.parametrize(
    "script", ["mimic/generate_dataset.py", "replay_data.py"]
)
@pytest.mark.parametrize(
    "flag", ["--discard_first_n_frames", "--discard_last_n_frames"]
)
def test_invalid_trim_before_input_access(
    script: str,
    flag: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    path = Path(__file__).parents[1] / "scripts" / script
    source = str(tmp_path / "missing.hdf5")
    output = tmp_path / "output"
    args = [
        str(path),
        "--seed",
        "42",
        "--device",
        "cpu",
        "--output_root",
        str(output),
    ]
    if script == "replay_data.py":
        args.extend(["--dataset_file", source])
    else:
        args.extend(
            ["--task", "PutPotOnCooktop-Mimic-v0", "--input_file", source]
        )
    monkeypatch.setattr(sys, "argv", [*args, flag, "-1"])
    with pytest.raises(SystemExit) as exc:
        runpy.run_path(str(path))
    assert exc.value.code == 2
    error = capsys.readouterr().err.splitlines()[-1]
    assert flag in error and "-1" in error
    assert not output.exists()
