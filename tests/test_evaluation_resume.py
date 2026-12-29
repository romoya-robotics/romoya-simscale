import io
import json
import os
from pathlib import Path
from unittest.mock import DEFAULT, Mock, patch

import numpy as np
from pytest import MonkeyPatch, fixture, mark, raises

from scripts.eval import evaluate as cli
from simscale.evaluation.assets import AssetSelection as Pair
from simscale.evaluation.protocol import Episode, Evaluation
from simscale.evaluation.video import EpisodeVideoRecorder as Recorder


def _run(root: Path, pairs: list[Pair], *args: str) -> int:
    argv = ["evaluate", "--task=PutPotOnCooktop-v0", "--policy=test_policy:p"]
    argv += ["--episodes=1", "--num-envs=1", "--seed=17", "--devices=cpu"]
    find = patch.object(cli, "discover_asset_selections", return_value=pairs)
    with patch("sys.argv", [*argv, f"--output-root={root}", *args]), find:
        return cli.main()


class TestResume:
    @fixture(autouse=True)
    def setup(self, monkeypatch: MonkeyPatch, tmp_path: Path) -> None:
        self.out = tmp_path
        self.pair = Pair("pair", {"pot": str(tmp_path / "pot")})
        self.result = tmp_path / self.pair.name / "eval_metadata.json"
        self.job = Mock(return_value=1)

        def finish(command: list[str], **kwargs: object) -> Mock:
            output = Path(command[command.index("--output") + 1])
            pot = command[command.index("--asset") + 1].split("=", 1)[1]
            self.job.edit()
            Evaluation(17, 1, 1, (Episode(0, 1, True, None, 1),)).save(
                output, assets_instance_paths={"pot": pot}, model_path=None,
                timeout_steps=540, n_action_steps=self.job(command, **kwargs),
            )
            return Mock(returncode=0)

        monkeypatch.setattr(cli.subprocess, "run", finish)

    def reject(self, pairs: list[Pair], error: str, *args: str) -> None:
        def snapshot() -> dict[Path, bytes | None]:
            paths = self.out.rglob("*")
            return {p: p.read_bytes() if p.is_file() else None for p in paths}

        self.job.reset_mock()
        before = snapshot()
        with raises(ValueError, match=error):
            _run(self.out, pairs, "--resume", *args)
        self.job.assert_not_called()
        assert snapshot() == before

    @mark.parametrize("flag", ["--policy-config", "--task-overrides"])
    def test_config_swap(self, flag: str) -> None:
        folder = self.out / "settings"
        folder.mkdir()
        path = folder / "settings.json"
        path.write_text('{"sim": {"decimation": 2}}')

        def read_settings(command: list[str], **_: object) -> int:
            original = folder.rename(self.out / "original")
            folder.mkdir()
            path.write_text('{"changed": true}')
            settings = Path(command[command.index(flag) + 1]).read_text()
            folder.rename(self.out / "replacement")
            original.rename(folder)
            assert json.loads(settings) == {"sim": {"decimation": 2}}
            return 1

        self.job.side_effect = read_settings
        assert _run(self.out, [self.pair], f"{flag}={path}") == 0

    @mark.parametrize("flag", ["--policy-config", "--task-overrides"])
    def test_settings_order(self, flag: str) -> None:
        path = self.out / "settings.json"
        option = f"{flag}={path}"
        settings = {"sim": {"decimation": 4, "dt": 0.01}}
        path.write_text(json.dumps(settings))
        assert _run(self.out, [self.pair], option) == 0
        path.write_text(json.dumps(settings, indent=2))
        assert _run(self.out, [self.pair], option, "--resume") == 0
        self.job.assert_called_once()
        path.write_text(json.dumps({"sim": {"dt": 0.01, "decimation": 4}}))
        self.reject([self.pair], "settings", option)

    @mark.parametrize(("field", "value", "error"), [
        *((k, None, k) for k in ("success_rate", "q_score", "model_path")),
        ("success_rate", 2, "success_rate"), ("q_score", "bad", "q_score"),
        *((k, True, k) for k in ("n_episodes", "n_action_steps")),
        ("n_episodes", 1.0, "n_episodes"), ("n_action_steps", 3, "checksum"),
        ("timeout_steps", 540.0, "timeout_steps"),
    ])
    def test_bad_result(self, field: str, value: object, error: str) -> None:
        assert _run(self.out, [self.pair]) == 0
        metadata = json.loads(self.result.read_text())
        metadata.pop(field)
        if value is not None:
            metadata[field] = value
        self.result.write_text(json.dumps(metadata))
        self.reject([self.pair], error)

    def test_regular_configs(self) -> None:
        policy = self.out / "policy.json"
        policy.write_text('{"n_action_steps": 1}')
        overrides = self.out / "overrides.json"
        overrides.write_text("{}")
        args = [f"--policy-config={policy}", f"--task-overrides={overrides}"]
        assert _run(self.out, [self.pair], *args) == 0
        assert _run(self.out, [self.pair], "--resume", *args) == 0
        self.job.assert_called_once()

    def test_summary_replaced_by_pipe(self) -> None:
        summary = self.out / "evaluation_summary.json"
        self.job.edit = lambda: os.mkfifo(summary)
        with raises(ValueError, match=r"regular.*evaluation_summary\.json"):
            _run(self.out, [self.pair])
        assert summary.is_fifo()
        assert self.result.is_file()

    @mark.parametrize("name", [
        "pair/eval_metadata.json", "pair/.eval_run_signature",
        "pair/worker.log", "evaluation_summary.json",
        "policy.json", "overrides.json",
    ])
    def test_named_pipe(self, name: str) -> None:
        assert _run(self.out, [self.pair]) == 0
        pipe = self.out / name
        options = {
            "policy.json": f"--policy-config={pipe}",
            "overrides.json": f"--task-overrides={pipe}",
        }
        if name.endswith("worker.log"):
            self.result.unlink()
        pipe.unlink(missing_ok=True)
        os.mkfifo(pipe)

        def guard(path: Path, *_args: object, **kwargs: object) -> object:
            if path == pipe and not kwargs.get("opener"):
                raise AssertionError(f"Blocking open on {pipe}")
            return DEFAULT

        args = [options[name]] if name in options else []
        with (
            patch("io.open", wraps=io.open, side_effect=guard),
            patch("builtins.open", wraps=open, side_effect=guard),
        ):
            self.reject([self.pair], f"regular.*{pipe.name}", *args)
        assert pipe.is_fifo()

    @mark.parametrize("damage", [
        "partial", "slot", "empty", "corrupt", "missing", "outcome",
    ])
    def test_recordings(self, damage: str) -> None:
        assert _run(self.out, [self.pair], "--record-video") == 0
        videos = self.out / self.pair.name / "videos"
        rec = Recorder(videos, environments=1, fps=30, camera="rgb")
        rec.record({"policy": {"rgb": np.zeros((1, 16, 16, 3), np.uint8)}})
        clip = rec.finish(0, 1, success=True, q_score=None)
        assert _run(self.out, [self.pair], "--record-video", "--resume") == 0
        self.job.assert_called_once()
        if damage == "partial":
            clip.rename(videos / ".env_00000_episode_00001.partial.mp4")
        elif damage == "outcome":
            clip.rename(videos / clip.name.replace("success", "failure"))
        elif damage == "missing":
            clip.unlink()
        elif damage == "slot":
            clip.rename(videos / clip.name.replace("env_00000", "env_00001"))
        else:
            clip.write_bytes(b"" if damage == "empty" else b"invalid")
        error = {
            "missing": "Missing video",
            "outcome": "video outcomes",
            "partial": "Unexpected episode video",
            "slot": "Unexpected episode video",
        }.get(damage, "video")
        self.reject([self.pair], error, "--record-video")
