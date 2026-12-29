import io
import json
import os
import py_compile as pyc
import sys
from contextlib import nullcontext
from itertools import product
from os import stat_result, utime
from pathlib import Path
from subprocess import check_call
from unittest.mock import DEFAULT, Mock, patch
from zipfile import ZipFile

import numpy as np
from pytest import MonkeyPatch, fixture, mark, raises

from scripts.eval import evaluate as cli
from simscale.evaluation.assets import AssetSelection as Pair
from simscale.evaluation.protocol import Episode, Evaluation, result_checksum
from simscale.evaluation.video import EpisodeVideoRecorder as Recorder

UUID = "12345678-abcd-1234-abcd-123456789abc"
DURATIONS = (np.timedelta64(2, "ns"), np.timedelta64(2, "s"))
EXTEND = "import pkgutil\n__path__ = pkgutil.extend_path(__path__, __name__)"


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
        self.other = Pair("other", {"pot": str(tmp_path / "other-pot")})
        self.result = tmp_path / self.pair.name / "eval_metadata.json"
        monkeypatch.setattr(sys, "path", [str(tmp_path), *sys.path])
        self.job = Mock(return_value=1)

        def finish(command: list[str], **kwargs: object) -> Mock:
            output = Path(command[command.index("--output") + 1])
            assets: dict[str, str] = {}
            model_path = None
            for i, arg in enumerate(command):
                if arg == "--asset":
                    role, path = command[i + 1].split("=", 1)
                    assets[role] = path
                elif arg == "--policy-config":
                    cfg = json.loads(Path(command[i + 1]).read_bytes())
                    model_path = cfg.get("model_path", cfg.get("checkpoint"))
            self.job.edit()
            Evaluation(17, 1, 1, (Episode(0, 1, True, None, 1),)).save(
                output, assets_instance_paths=assets, model_path=model_path,
                timeout_steps=540, n_action_steps=self.job(command, **kwargs),
            )
            self.job.written(output)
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
        self.reject([self.other, self.pair], error)

    @mark.parametrize("complete", [True, False])
    def test_asset_role_order(self, complete: bool) -> None:
        assets = {**self.pair.assets, "cooktop": self.other.assets["pot"]}
        pair = Pair(self.pair.name, assets)
        self.job.side_effect = None if complete else InterruptedError
        for options in ((), ("--resume",)):
            with nullcontext() if complete else raises(InterruptedError):
                assert _run(self.out, [pair], *options) == 0
        assert self.job.call_count == (1 if complete else 2)
        swapped = Pair(pair.name, dict(reversed(assets.items())))
        self.reject([swapped], "settings")

    def test_task_order(self) -> None:
        settings = {"sim": {"dt": 0.01, "decimation": 4}}
        with patch.object(cli, "get_task_config", return_value=settings):
            assert _run(self.out, [self.pair]) == 0
            settings["sim"] = dict(reversed(settings["sim"].items()))
            self.reject([self.pair], "settings")

    @mark.parametrize("ids", ["GPU-ab,GPU-c", "MIG-a", f"MIG-GPU-{UUID}/1/0"])
    def test_uuid_devices(self, ids: str) -> None:
        assert _run(self.out, [self.pair], "--devices", ids, "--dry-run") == 0

    @mark.parametrize("ids", [
        "0,+0", "0,-0", "0,GPU-abc", "GPU-ab,GPU-abc", "GPU---", "GPU-abc-d",
        "MIG-123456789", "MIG-GPU-a/1/0", f"MIG-GPU-{UUID}/01/0",
    ])
    def test_ambiguous_devices(self, ids: str) -> None:
        with raises(SystemExit, match="2"):
            _run(self.out, [self.pair], f"--devices={ids}", "--dry-run")

    @mark.parametrize("key", ["checkpoint", "model_path"])
    def test_unreadable_checkpoint(self, key: str) -> None:
        root = self.out / "weights"
        nested = root / "pack"
        nested.mkdir(parents=True)
        config = self.out / "settings.json"
        config.write_text(json.dumps({key: str(root)}))

        def deny(path: Path | str | int) -> object:
            if path == nested or path == str(nested):
                raise PermissionError(str(nested))
            return DEFAULT

        scan = patch("os.scandir", wraps=os.scandir, side_effect=deny)
        with scan, raises(PermissionError, match="pack"):
            _run(self.out, [self.pair], f"--policy-config={config}")
        self.job.assert_not_called()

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

    @mark.parametrize("arg", ["--devices=0", "--devices=0,1", "--devices=cpu"])
    @mark.parametrize("case", list(product((True, False), repeat=3)))
    def test_mode(self, arg: str, case: tuple[bool, bool, bool]) -> None:
        first, prior, completed = case
        gpu = ("gpu", "--devices=0", "--devices=1,2")
        cpu = ("cpu", "--devices= cpu ", "--devices=cpu")
        previous, initial, retry = gpu if arg == "--devices=cpu" else cpu
        if prior:
            self.job.side_effect = InterruptedError
            with raises(InterruptedError):
                _run(self.out, [self.other], arg)
            videos = self.out / self.other.name / "videos"
            videos.mkdir()
            (videos / "prior.mp4").write_bytes(b"earlier video")
        self.job.side_effect = None if completed else InterruptedError
        outcome = nullcontext() if completed else raises(InterruptedError)
        with outcome:
            assert _run(self.out, [self.pair], initial) == 0
        pairs = [self.pair, self.other] if first else [self.other, self.pair]
        self.reject(pairs, f"saved physics mode is {previous}", arg)
        signature = self.out / self.pair.name / ".eval_run_signature"
        utime(signature, (1, 1))
        with outcome:
            assert _run(self.out, [self.pair], retry, "--resume") == 0
        assert self.job.call_count == (0 if completed else 1)
        assert signature.stat().st_mtime == 1
        signature.write_text(signature.read_text().rpartition(":")[2])
        self.reject([self.pair], "saved physics mode is unknown", retry)

    @mark.parametrize("artifact", ["worker.log", "videos/episode.mp4"])
    def test_unsigned_output(self, artifact: str) -> None:
        previous = self.out / self.pair.name / artifact
        previous.parent.mkdir(parents=True)
        previous.write_bytes(b"prior evaluation")
        self.reject([self.pair], "saved physics mode is unknown")

    @mark.parametrize("steps", [1, 2, np.int64(2), np.uint64(2), *DURATIONS])
    def test_steps(self, steps: object) -> None:
        self.job.return_value = steps
        if isinstance(steps, np.timedelta64):
            with raises(ValueError, match="n_action_steps"):
                _run(self.out, [self.pair])
            return
        assert _run(self.out, [self.pair], "--devices=0") == 0
        (self.out / self.other.name).mkdir()
        summary_path = self.out / "evaluation_summary.json"
        original = json.loads(summary_path.read_text())["results"][0]
        saved = json.loads(self.result.read_text()) | {"success_rate": 0}
        self.job.edit = lambda: self.result.write_text(json.dumps(saved))
        pairs = [self.pair, self.other]
        assert _run(self.out, pairs, "--devices=4,7", "--resume") == 0
        assert self.job.call_count == 2
        assert self.job.call_args.kwargs["env"]["CUDA_VISIBLE_DEVICES"] == "7"
        summary = json.loads(summary_path.read_text())
        assert original in summary["results"]
        assert summary["global_success_rate"] == 1
        assert summary["n_action_steps"] == steps
        assert summary["n_total_episodes"] == len(summary["results"]) == 2

    @mark.parametrize("case", ["cpu", "0,1", "swap", "resume", "duplicate"])
    def test_mixed_results(self, case: str) -> None:
        def stat(path: Path, *, follow_symlinks: bool = True) -> stat_result:
            info = original(path, follow_symlinks=follow_symlinks)
            if path.parent.parent == self.out and path.suffix == ".json":
                raise OSError("Published file unavailable")
            return info

        self.job.side_effect = [1, 2]
        if case == "duplicate":
            pairs = [self.pair, Pair(self.pair.name, self.other.assets)]
            self.reject(pairs, "Duplicate evaluation", "--devices=0,1")
        elif case in ("cpu", "0,1"):
            original = Path.stat
            conflict = raises(ValueError, match="does not match")
            with patch.object(Path, "stat", stat), conflict:
                _run(self.out, [self.pair, self.other], f"--devices={case}")
            assert len(list(self.out.glob("*/eval_metadata.json"))) == 1
        else:
            assert _run(self.out, [self.pair]) == 0
            if case == "swap":
                other = self.out / "other-run"
                assert _run(other, [self.pair], "--devices=0") == 0
                replacement = other / self.pair.name / self.result.name
                self.result.write_bytes(replacement.read_bytes())
                self.reject([self.other, self.pair], "result")
            else:
                assert _run(self.out, [self.other]) == 0
                fresh = Pair("fresh", self.pair.assets)
                self.reject([fresh, self.pair, self.other], "does not match")

    @mark.parametrize("key", ["checkpoint", "model_path", "dir", "split"])
    def test_policy_config(self, key: str) -> None:
        self.job.side_effect = InterruptedError
        model = self.out / "team/latest.py"
        model.parent.mkdir()
        config = self.out / "policy.json"
        settings = {key: str(model)}
        if key == "dir":
            settings = {"checkpoint": str(model.parent), "model_path": "id"}
            model.write_text("gain = 0")
            mode = pyc.PycInvalidationMode.UNCHECKED_HASH
            with patch.object(sys, "pycache_prefix", None):
                pyc.compile(str(model), doraise=True, invalidation_mode=mode)
            model.with_name("fresh.py").touch()
        elif key == "split":
            pkg = self.out / "extra/team"
            pkg.mkdir(parents=True)
            (pkg / "__init__.py").write_text(EXTEND)
            sys.path.insert(0, str(pkg.parent))
            settings = {"model": "team.latest:Policy"}
        model.write_text("gain = 1")
        flag = f"--policy-config={config}"
        config.write_text(json.dumps(settings | {"n_action_steps": 2.9}))
        self.reject([self.pair], "n_action_steps", flag)
        config.write_text(json.dumps(settings))
        with raises(InterruptedError):
            _run(self.out, [self.pair], flag)
        if key == "dir":
            env = self.job.call_args.kwargs["env"]
            code = "import fresh, latest; assert latest.gain == 1"
            check_call([sys.executable, "-c", code], env=env, cwd=model.parent)
        model.write_text("gain = 2")
        self.reject([self.pair], "settings", flag)
        model.write_text("gain = 1")
        with raises(InterruptedError):
            _run(self.out, [self.pair], flag, "--resume")

    def test_zip_import(self) -> None:
        archive = self.out / "policy.zip"
        for gain in (1, 2):
            with ZipFile(archive, "w") as policy:
                policy.writestr("test_policy.py", f"gain = {gain}")
                policy.writestr("alt/test_policy.py", "gain = 3")
            with patch.object(sys, "path", [str(archive), *sys.path]):
                if gain == 1:
                    assert _run(self.out, [self.pair]) == 0
                    sys.path.insert(0, str(archive / "alt"))
                self.reject([self.pair], "settings")

    @mark.parametrize("field,wrong", [
        ("n_episodes", 2), ("timeout_steps", 1), ("success_rate", 0.5),
        ("assets_instance_paths", {}), ("model_path", "other"),
        ("run_signature", "other"),
    ])
    def test_wrong_worker_result(self, field: str, wrong: object) -> None:
        def change(output: Path) -> None:
            saved = json.loads(output.read_text())
            saved[field] = wrong
            saved["result_sha256"] = result_checksum(saved)
            output.write_text(json.dumps(saved))

        self.job.written.side_effect = change
        with raises(ValueError, match=field):
            _run(self.out, [self.pair])
        assert not self.result.exists()
        assert not (self.out / "evaluation_summary.json").exists()
        self.job.written.side_effect = None
        assert _run(self.out, [self.pair], "--resume") == 0
        change(self.result)
        self.reject([self.pair], field)

    def test_unusable_worker_videos(self) -> None:
        videos = self.result.parent / "videos"

        def corrupt() -> None:
            videos.mkdir()
            (videos / "env_00000_episode_00001_success_20261201.mp4").touch()

        for edit in (None, corrupt):
            self.job.edit.side_effect = edit
            with raises(ValueError, match="video"):
                _run(self.out, [self.pair], "--record-video", "--resume")
            assert not self.result.exists()
            assert not (self.out / "evaluation_summary.json").exists()

    @mark.parametrize("damage", [
        "partial", "slot", "empty", "corrupt", "missing", "outcome",
    ])
    def test_recordings(self, damage: str) -> None:
        videos = self.result.parent / "videos"

        def record() -> None:
            rec = Recorder(videos, environments=1, fps=30, camera="rgb")
            rec.record({"policy": {"rgb": np.zeros((1, 16, 16, 3), np.uint8)}})
            rec.finish(0, 1, success=True, q_score=None)

        self.job.edit.side_effect = record
        assert _run(self.out, [self.pair], "--record-video") == 0
        (clip,) = videos.glob("*.mp4")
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

    @mark.parametrize("file", ["test_policy.py", "test_policy/__init__.py",
                               "simscale/evaluation/test_policy.py",
                               "data/pot.npz", "simscale/configs/task.yaml"])
    def test_live_edit(self, file: str, monkeypatch: MonkeyPatch) -> None:
        monkeypatch.delenv("PYTHONSAFEPATH", raising=False)
        monkeypatch.setattr(cli, "__file__", self.out / "scripts/eval/run.py")
        configs = self.out / "simscale/configs"
        configs.mkdir(parents=True)
        monkeypatch.setattr(cli.loader, "__file__", configs / "loader.py")
        (self.out / "test_policy.py").touch()
        source = self.out / file
        source.parent.mkdir(parents=True, exist_ok=True)
        source.write_text("gain = 1")
        self.job.edit = lambda: source.write_text("gain = 2")
        with raises(ValueError, match="changed"):
            _run(self.out, [self.pair, self.other])
        self.job.assert_called_once()
        assert not list(self.out.rglob("eval_metadata.json"))

    @mark.parametrize("folder", ["data", "configs", "configs/robot"])
    def test_input_directory_swap(
        self, folder: str, monkeypatch: MonkeyPatch,
    ) -> None:
        (self.out / "test_policy.py").touch()
        configs = self.out / "configs"
        configs.mkdir()
        monkeypatch.setattr(cli.loader, "__file__", configs / "loader.py")
        root = self.out / folder
        root.mkdir(exist_ok=True)
        name = "pot.npz" if folder == "data" else "task.yaml"
        (root / name).write_bytes(b"original")

        def swap() -> None:
            original = root.rename(self.out / "original")
            root.mkdir()
            (root / name).write_bytes(b"replacement")
            root.rename(self.out / "replacement")
            original.rename(root)

        self.job.edit = swap
        with raises(ValueError, match="changed"):
            _run(self.out, [self.pair])
        self.job.assert_called_once()
        assert not self.result.exists()
        self.job.edit = Mock()
        assert _run(self.out, [self.pair], "--resume") == 0
        assert self.job.call_count == 2

    @mark.parametrize("flag", ["--policy-config", "--task-overrides"])
    def test_private_worker_settings(self, flag: str) -> None:
        source = self.out / "settings.json"
        source.write_text('{"sim": {"decimation": 2}}')

        def edit(command: list[str], **_: object) -> int:
            settings = Path(command[command.index(flag) + 1])
            assert json.loads(settings.read_bytes())["sim"]["decimation"] == 2
            settings.write_text("{}")
            return 1

        self.job.side_effect = edit
        pairs = [self.pair, self.other]
        assert _run(self.out, pairs, f"{flag}={source}") == 0
        assert _run(self.out, pairs, f"{flag}={source}", "--resume") == 0
        assert self.job.call_count == 2

    @mark.parametrize("key", ["checkpoint", "model_path"])
    @mark.parametrize("nested", [False, True])
    def test_checkpoint_pipe(self, key: str, nested: bool) -> None:
        root = self.out / "weights"
        if nested:
            root.mkdir()
        os.mkfifo(root / "pipe" if nested else root)
        config = self.out / "settings.json"
        config.write_text(json.dumps({key: str(root)}))
        flag = f"--policy-config={config}"
        self.reject([self.pair], "regular.*weights", flag)

    @mark.parametrize("key", ["checkpoint", "model_path"])
    def test_checkpoint_directories(self, key: str) -> None:
        root = self.out / "weights"
        root.mkdir()
        config = self.out / "settings.json"
        config.write_text(json.dumps({key: str(root)}))
        flag = f"--policy-config={config}"
        assert _run(self.out, [self.pair], flag) == 0
        utime(root, (1, 1))
        assert _run(self.out, [self.pair], "--resume", flag) == 0
        self.job.assert_called_once()
        (root / "adapter").mkdir()
        self.reject([self.pair], "settings", flag)

    @mark.parametrize("location", ["parent", "root", "nested", "file_parent"])
    def test_checkpoint_swap(self, location: str) -> None:
        parent = self.out / "release"
        root = parent / "weights"
        nested = root / "nested"
        nested.mkdir(parents=True)
        path = nested / "model"
        path.write_text("original")
        source = path if location == "file_parent" else root
        config = self.out / "settings.json"
        config.write_text(json.dumps({"checkpoint": str(source)}))
        folder = {"parent": parent, "root": root}.get(location, nested)

        def swap() -> None:
            original = folder.rename(self.out / "original")
            path.parent.mkdir(parents=True)
            path.write_text("replacement")
            assert path.read_text() == "replacement"
            folder.rename(self.out / "replacement")
            original.rename(folder)

        self.job.edit = swap
        with raises(ValueError, match="changed"):
            _run(self.out, [self.pair], f"--policy-config={config}")
        self.job.assert_called_once()
        assert not self.result.exists()
        assert not (self.out / "evaluation_summary.json").exists()

    @mark.parametrize("key", ["checkpoint", "model_path"])
    def test_invalid_model_path(self, key: str) -> None:
        config = self.out / "policy.json"
        config.write_text(json.dumps({key: 42}))
        self.reject([self.pair], key, f"--policy-config={config}")

    def test_remote_model(self) -> None:
        config = self.out / "policy.json"
        config.write_text('{"model_path": "team/model@v1"}')
        flag = f"--policy-config={config}"
        assert _run(self.out, [self.pair], flag) == 0
        assert _run(self.out, [self.pair], "--resume", flag) == 0
        self.job.assert_called_once()
