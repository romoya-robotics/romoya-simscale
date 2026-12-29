import io
import json
import os
import py_compile as pyc
import shlex
import sys
from argparse import ArgumentParser
from contextlib import nullcontext
from itertools import product
from mmap import mmap
from os import scandir, stat_result, utime
from pathlib import Path
from shutil import copyfile
from subprocess import check_call, run
from threading import Barrier
from unittest.mock import DEFAULT, Mock, patch
from zipfile import ZipFile

import numpy as np
from pytest import CaptureFixture, MonkeyPatch, fixture, mark, raises

from scripts.eval import evaluate as cli
from simscale.evaluation.assets import AssetSelection as Pair
from simscale.evaluation.protocol import Episode, Evaluation, result_checksum
from simscale.evaluation.video import EpisodeVideoRecorder as Recorder

ROOT = Path(cli.__file__).resolve().parents[2]
WORKER = ROOT / "simscale/evaluation/worker.py"
UUID = "12345678-abcd-1234-abcd-123456789abc"
DURATIONS = (np.timedelta64(2, "ns"), np.timedelta64(2, "s"))
EXTEND = "import pkgutil\n__path__ = pkgutil.extend_path(__path__, __name__)"


def _run(root: Path, pairs: list[Pair], *args: str) -> int:
    argv = ["evaluate", "--task=PutPotOnCooktop-v0", "--policy=test_policy:p"]
    argv += ["--episodes=1", "--num-envs=1", "--seed=17", "--devices=cpu"]
    find = patch.object(cli, "discover_asset_selections", return_value=pairs)
    env = patch.dict(os.environ, PYTHONPATH=os.pathsep.join(sys.path))
    with patch("sys.argv", [*argv, f"--output-root={root}", *args]), find, env:
        return cli.main()


class TestResume:
    @fixture(autouse=True)
    def setup(self, monkeypatch: MonkeyPatch, tmp_path: Path) -> None:
        self.out = tmp_path
        (tmp_path / "test_policy.py").touch()
        self.asset = tmp_path / "assets/objects/pots/pot"
        self.asset.mkdir(parents=True)
        other = tmp_path / "assets/other"
        other.mkdir()
        self.pair = Pair("pair", {"pot": str(self.asset)})
        self.other = Pair("other", {"pot": str(other)})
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

    @mark.parametrize(("option", "value"), [
        ("--task-description", "-x"),
        ("--task-description", "--"),
        ("--task-description", "--task-overrides"),
        ("--task-description", "--policy-config"),
        ("--task-description", "--output"),
        ("--task-description", "--help"),
        ("--task-description", "left"),
        ("--task-description", ""),
        ("--task-description", "move -x = 5"),
        ("--hdris-path", "-lights"),
        ("--materials-path", "--materials"),
    ])
    def test_worker_text(
        self, option: str, value: str, capsys: CaptureFixture[str],
    ) -> None:
        settings = self.out / "settings.json"
        settings.write_text("{}")
        flags = (
            f"{option}={value}",
            f"--task-overrides={settings}", f"--policy-config={settings}",
        )
        parser = ArgumentParser(allow_abbrev=False)
        parser.add_argument(option, dest="value", required=True)
        assert _run(self.out, [self.pair], *flags, "--dry-run") == 0
        preview = shlex.split(capsys.readouterr().out.splitlines()[-1])
        assert _run(self.out, [self.pair], *flags) == 0
        for command in (self.job.call_args.args[0], preview):
            args, _ = parser.parse_known_args(command[2:])
            assert args.value == value

    def test_worker_paths(
        self, monkeypatch: MonkeyPatch, capsys: CaptureFixture[str],
    ) -> None:
        monkeypatch.chdir(self.out)
        settings = Path("--task-overrides")
        settings.write_text("{}")
        flags = (f"--policy-config={settings}", "--record-video", "--dry-run")
        assert _run(Path("-runs"), [self.pair], *flags) == 0
        preview = shlex.split(capsys.readouterr().out.splitlines()[-1])
        parser = ArgumentParser(allow_abbrev=False)
        parser.add_argument("--policy-config", type=Path)
        parser.add_argument("--output", type=Path)
        parser.add_argument("--record-video-dir", type=Path)
        args, _ = parser.parse_known_args(preview[2:])
        pair = self.out / "-runs" / self.pair.name
        assert args.policy_config.samefile(settings)
        assert args.output.absolute() == pair / "eval_metadata.json"
        assert args.record_video_dir.absolute() == pair / "videos"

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
        with raises(ValueError, match="changed during this run"):
            _run(self.out, [self.pair], f"{flag}={path}")
        self.job.assert_called_once()
        assert not self.result.exists()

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
        settings["rendering"] = {
            "render_width": 320, "render_height": 240,
            "image_downsample_factor": 1,
        }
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
        (root / "latest").symlink_to(self.asset)
        self.reject([self.pair], "latest", f"--policy-config={config}")
        config.write_text(json.dumps({key: 123}))
        self.reject([self.pair], "123", f"--policy-config={config}")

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
        "policy.json", "overrides.json", "data/invalid.npz",
    ])
    def test_named_pipe(self, name: str) -> None:
        if name.endswith(".npz"):
            (self.out / "test_policy.py").touch()
            (self.out / "data").mkdir()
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

    @mark.parametrize("devices", ["0,0", "1, 1", "01,1", "GPU-abc,GPU-abc"])
    @mark.parametrize("dry_run", [True, False])
    def test_duplicate_devices(
        self, devices: str, dry_run: bool, capsys: CaptureFixture[str],
    ) -> None:
        options = ["--dry-run"] if dry_run else []
        with raises(SystemExit) as error:
            _run(self.out, [self.pair], f"--devices={devices}", *options)
        assert error.value.code == 2
        assert devices in capsys.readouterr().err
        self.job.assert_not_called()
        assert not self.result.parent.exists()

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
                pairs = [fresh, self.pair, self.other]
                self.reject(pairs, "does not match.*other/eval_metadata.json")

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

    @mark.parametrize("option", [
        "--episodes=0", "--num-envs=-1", "--timeout-steps=0",
        "--observations=rgb,", "--observations= ",
        "--observations=rgb, ,depth",
        "--seed=-1", "--seed=4294967296", "--observations=rgb,proprioceptoin",
        "--camera-width=0", "--camera-height=0", "--image-downsample-factor=0",
    ])
    @mark.parametrize("flags", [(), ("--dry-run",)])
    def test_invalid_rollout(
        self, option: str, flags: tuple[str, ...], capsys: CaptureFixture[str],
    ) -> None:
        with raises(SystemExit) as error:
            _run(self.out, [self.pair], option, *flags)
        assert error.value.code == 2
        assert option.partition("=")[0] in capsys.readouterr().err
        self.job.assert_not_called()
        assert not self.result.parent.exists()

    def test_rgb_resolution(self) -> None:
        path = self.out / "task.json"
        path.write_text('{"rendering":{"render_width":321}}')
        args = (f"--task-overrides={path}", "--image-downsample-factor=2")
        self.reject([self.pair], "321.*divisible", *args)
        retry = (*args, "--camera-width=320", "--resume")
        assert _run(self.out, [self.pair], *retry) == 0

    @mark.parametrize(("key", "value"), [
        ("render_width", True), ("render_height", 240.0),
        ("image_downsample_factor", "2"),
    ])
    def test_camera_setting_types(self, key: str, value: object) -> None:
        path = self.out / "task.json"
        path.write_text(json.dumps({"rendering": {key: value}}))
        self.reject([self.pair], key, f"--task-overrides={path}")

    @mark.parametrize(("options", "error"), [
        (("--image-downsample-factor=16",), "20x15"),
        (("--camera-width=322", "--image-downsample-factor=2"), "161x120"),
        (("--video-camera=missing_camera_rgb",), "missing_camera_rgb"),
        (("--video-camera=top_camera_depth",), "top_camera_depth"),
    ])
    def test_recording_preflight(
        self, options: tuple[str, ...], error: str,
    ) -> None:
        self.reject([self.pair], error, "--record-video", *options)
        assert _run(self.out, [self.pair], "--resume", *options) == 0

    @mark.parametrize("safe", [True, False])
    def test_local_policy(self, safe: bool, monkeypatch: MonkeyPatch) -> None:
        monkeypatch.setenv("PYTHONSAFEPATH", "1" if safe else "")
        monkeypatch.setattr(cli, "__file__", self.out / "scripts/eval/run.py")
        policy = self.out / "simscale/evaluation/test_policy.py"
        policy.parent.mkdir(parents=True)
        copyfile(WORKER, policy.with_name("worker.py"))
        policy.write_text("gain = 1")
        assert _run(self.out, [self.pair]) == 0
        policy.write_text("gain = 2")
        if safe:
            assert _run(self.out, [self.pair], "--resume") == 0
            self.job.assert_called_once()
        else:
            self.reject([self.pair], "settings or inputs")

    @mark.parametrize("spec", ["", "os", "os:", ":p", "os:p:x", "os: ",
                               "missing.module:p"])
    def test_invalid_policy(self, spec: str) -> None:
        error = "missing.module" if "missing" in spec else "MODULE:FACTORY"
        self.reject([self.pair], error, f"--policy={spec}")

    @mark.parametrize("model", [None, 3, "", ":C", "os:", "os:a:b", "os: "])
    def test_invalid_yam_model(self, model: object) -> None:
        cfg = self.out / "policy.json"
        cfg.write_text(json.dumps({} if model is None else {"model": model}))
        yam = "--policy=simscale.evaluation.yam_policy_wrapper:create_policy"
        self.reject([self.pair], "MODULE:CLASS", yam, f"--policy-config={cfg}")

    @mark.parametrize("init,visible", [
        (EXTEND.replace("__path__ =", "__path__[:] ="), True),
        ("from pkgutil import extend_path\n__path__ = list(__path__)", False),
        ("", False), ('"""__path__ documentation."""', False), (EXTEND, True),
        ("from pkgutil import extend_path\nif False: __path__ = "
         "extend_path(__path__, __name__)", False),
        ("def paths():\n    from pkgutil import extend_path\n    return "
         "extend_path(__path__, __name__)\n__path__ = paths()", True),
    ])
    @mark.parametrize("bytecode", [False, True])
    def test_package(self, init: str, visible: bool, bytecode: bool) -> None:
        sys.path.append(str(self.out / "back"))
        for root in (self.out, self.out / "back"):
            (root / "team").mkdir(parents=True)
            (root / "team/__init__.py").write_text(init)
        (self.out / "back/team/policy.py").write_text("raise AssertionError")
        if bytecode:
            src = self.out / "team/__init__.py"
            pyc.compile(str(src), str(src.with_suffix(".pyc")), doraise=True)
            src.unlink()
        policy = "--policy=team.policy:p"
        if visible:
            assert _run(self.out, [self.pair], policy) == 0
        else:
            self.reject([self.pair], "team.policy", policy)

    @mark.parametrize("model", ["local://pot/v1", "vendor:revision"])
    def test_custom_model_id(self, model: str) -> None:
        config = self.out / "policy.json"
        config.write_text(json.dumps({"model": model}))
        flag = f"--policy-config={config}"
        assert _run(self.out, [self.pair], flag) == 0
        config.write_text(json.dumps({"model": "changed"}))
        self.reject([self.pair], "settings", flag)

    def test_balance_pending_pairs(self, capsys: CaptureFixture[str]) -> None:
        pairs = [Pair(f"pair{i}", self.pair.assets) for i in range(8)]
        assert _run(self.out, pairs[::2], "--devices=0") == 0
        self.job.reset_mock()
        flags = ("--devices=4,7", "--resume")
        assert _run(self.out, pairs, *flags, "--dry-run") == 0
        preview = capsys.readouterr().out
        assert "pair1" in preview and "device=7" not in preview
        self.job.assert_not_called()
        assert _run(self.out, pairs, *flags) == 0
        envs = [call.kwargs["env"] for call in self.job.call_args_list]
        devices = [e["CUDA_VISIBLE_DEVICES"] for e in envs]
        assert sorted(devices) == ["4", "4", "7", "7"]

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
        worker = self.out / "simscale/evaluation/worker.py"
        worker.parent.mkdir(parents=True)
        copyfile(WORKER, worker)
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

    @mark.parametrize("source", ["asset", "checkpoint", "model_path", "data"])
    @mark.parametrize("remove", [False, True])
    def test_empty_directory(self, source: str, remove: bool) -> None:
        (self.out / "test_policy.py").touch()
        root = self.asset if source == "asset" else self.out / "weights"
        root.mkdir(exist_ok=True)
        config = self.out / "policy.json"
        settings = {} if source in {"asset", "data"} else {source: str(root)}
        config.write_text(json.dumps(settings))
        flag = f"--policy-config={config}"
        folder = self.out / "data" if source == "data" else root / "textures"
        if remove:
            folder.mkdir()
        self.job.side_effect = InterruptedError if settings else None
        with raises(InterruptedError) if settings else nullcontext():
            assert _run(self.out, [self.pair], flag) == 0
        if remove:
            folder.rmdir()
        else:
            folder.mkdir()
        self.reject([self.pair], "settings or inputs", flag)

    @mark.parametrize("name,before,after", [
        ("asset_size.json", b'{"size":{"z":1}}', b'{"size":{"z":2}}'),
        ("meshes/pot.usd", b"original", b"modified"),
        ("texture.png", None, b""), ("meshes/pot.usd", b"original", None),
    ])
    def test_asset_change(
        self, name: str, before: bytes | None, after: bytes | None,
    ) -> None:
        path = self.asset / name
        path.parent.mkdir(exist_ok=True)
        if before is not None:
            path.write_bytes(before)
        assert _run(self.out, [self.pair]) == 0
        if after is None:
            path.unlink()
        else:
            path.write_bytes(after)
        self.reject([self.other, self.pair], "settings or inputs")

    @mark.parametrize("queued", [False, True])
    def test_asset_edit_during_worker(self, queued: bool) -> None:
        self.job.edit = lambda: (self.asset / "new.usd").touch()
        pairs = [self.other, self.pair] if queued else [self.pair, self.other]
        with raises(ValueError, match="asset changed"):
            _run(self.out, pairs)
        self.job.assert_called_once()
        assert not self.result.exists()
        if queued:
            assert not self.result.parent.exists()

    @mark.parametrize("source,location", [
        *product(("asset", "checkpoint", "model_path"),
                 ("root", "nested", "enclosing")),
        ("asset", "category"), ("asset", "objects"), ("asset", "dataset"),
        ("file", "enclosing"), ("policy_config", "enclosing"),
    ])
    @mark.parametrize("other_run", [False, True])
    def test_directory_swap(
        self, source: str, location: str, other_run: bool,
    ) -> None:
        dataset = self.out / "assets"
        outer = dataset if source == "asset" else self.out / "release"
        root = self.asset if source == "asset" else outer / "current/weights"
        data = root / "nested" if location == "nested" else root
        folder = {
            "dataset": dataset, "objects": dataset / "objects",
            "category": self.asset.parent, "enclosing": outer,
        }.get(location, data)
        data.mkdir(parents=True, exist_ok=True)
        tracked = data / "input.json"
        tracked.write_text('{"version": 1}')
        assets = dataset / "objects" if location == "enclosing" else dataset
        cfg = tracked if source == "policy_config" else self.out / "cfg.json"
        if cfg != tracked:
            settings = {} if source == "asset" else {source: str(root)}
            if source == "file":
                settings = {"checkpoint": str(tracked)}
            cfg.write_text(json.dumps(settings))

        def swap() -> None:
            self.read_replacement(folder, tracked)
            if other_run:
                (dataset / "second").mkdir()

        self.job.edit = swap
        with raises(ValueError, match="changed during this run"):
            _run(self.out, [self.pair], f"--assets-root={assets}",
                 f"--policy-config={cfg}")
        self.job.assert_called_once()
        assert not self.result.exists()
        assert not (self.out / "evaluation_summary.json").exists()

    def read_replacement(self, folder: Path, path: Path) -> str:
        original = folder.rename(self.out / "original")
        path.parent.mkdir(parents=True)
        path.write_text('{"version": 2}')
        contents = path.read_text()
        folder.rename(self.out / "replacement")
        original.rename(folder)
        return contents

    def test_swap_during_config_read(self) -> None:
        folder = self.out / "release"
        folder.mkdir()
        config = folder / "policy.json"
        config.write_text('{"version": 1}')
        read_text = cli.read_text

        def read(path: Path) -> str:
            return (self.read_replacement(folder, path) if path == config
                    else read_text(path))

        with (patch.object(cli, "read_text", read),
              raises(ValueError, match="changed during this run")):
            _run(self.out, [self.pair], f"--policy-config={config}")
        self.job.assert_not_called()
        assert not self.result.parent.exists()

    def test_unchanged_pair_can_be_reused(self) -> None:
        mesh = self.asset / "object.usd"
        mesh.write_bytes(b"original")
        assert _run(self.out, [self.pair]) == 0
        utime(mesh, (1, 1))
        utime(self.asset, (1, 1))
        (Path(self.other.assets["pot"]) / "new.usd").touch()
        self.job.reset_mock()
        assert _run(self.out, [self.pair, self.other], "--resume") == 0
        self.job.assert_called_once()
        assert (self.out / "other/eval_metadata.json").is_file()
        mesh.write_bytes(b"modified")
        self.reject([self.other, self.pair], "settings or inputs")
        assert _run(self.out, [self.other], "--resume") == 0
        self.job.assert_not_called()

    def test_output_inside_asset(self) -> None:
        with raises(ValueError, match="separate"):
            _run(self.asset / "results", [self.pair])
        assert not (self.asset / "results").exists()

    def test_concurrent_output_root(self) -> None:
        dataset = self.out / "assets"
        run = dataset / "first"
        self.job.edit = (dataset / "second").mkdir
        assert _run(run, [self.pair], f"--assets-root={dataset}") == 0
        assert (run / "pair/eval_metadata.json").is_file()
        assert (run / "evaluation_summary.json").is_file()

    def test_both_workers_reject_a_shared_parent_swap(self) -> None:
        dataset = self.out / "assets"

        def swap() -> None:
            dataset.rename(self.out / "moved").rename(dataset)
            (dataset / "second").mkdir()

        self.job.edit = Barrier(2, action=swap, timeout=10).wait
        with raises(ValueError, match="asset changed"):
            args = [f"--assets-root={dataset}", "--devices=0,1"]
            _run(self.out, [self.pair, self.other], *args)
        assert self.job.call_count == 2
        assert not list(self.out.rglob("eval_metadata.json"))

    def test_shared_asset(self) -> None:
        mesh = self.asset / "meshes/object.usd"
        mesh.parent.mkdir()
        mesh.write_bytes(b"original")
        pairs = [self.pair, Pair("shared", self.pair.assets)]
        loaded: list[Path] = []
        stat, initial = Path.stat, mesh.stat()

        def stable(path: Path, *, follow_symlinks: bool = True) -> stat_result:
            if path == mesh:
                return initial
            return stat(path, follow_symlinks=follow_symlinks)

        def read_asset(command: list[str], **_: object) -> int:
            arg = command[command.index("--asset") + 1]
            loaded.append(Path(arg.split("=", 1)[1]) / "meshes/object.usd")
            mapped[:] = b"modified"
            assert mesh.read_bytes() == b"modified"
            assert loaded[-1].read_bytes() == b"original"
            mapped[:] = b"original"
            return 1

        self.job.side_effect = read_asset
        root = self.out / "assets"
        flag = f"--assets-root={root}"
        with (
            mesh.open("r+b") as stream, mmap(stream.fileno(), 0) as mapped,
            patch.object(Path, "stat", stable),
            patch.object(cli, "file_digest", wraps=cli.file_digest) as digest,
        ):
            assert _run(root / "out", pairs, flag) == 0
        assert len(loaded) == 2 and loaded[0] == loaded[1]
        files = [Path(call.args[0].name) for call in digest.call_args_list]
        assert files.count(loaded[0]) == 1 and mesh not in files
        assert not loaded[0].exists()
        assert _run(root / "out", pairs, flag, "--resume") == 0
        assert self.job.call_count == 2

    def test_edit_before_preflight_finishes(self) -> None:
        assert _run(self.out, [self.pair]) == 0
        self.job.reset_mock()
        read = cli.read_text

        def edit(path: Path) -> str:
            if path == self.result:
                (self.asset / "new.usd").touch()
            return read(path)

        changed = raises(ValueError, match="asset changed")
        with patch.object(cli, "read_text", edit), changed:
            _run(self.out, [self.pair, self.other], "--resume")
        self.job.assert_not_called()

    @mark.parametrize("source", ["asset", "checkpoint", "data", "robot"])
    @mark.parametrize("during_worker", [False, True])
    def test_unreadable_directory(
        self, source: str, during_worker: bool, monkeypatch: MonkeyPatch,
    ) -> None:
        configs = self.out / "simscale/configs"
        configs.mkdir(parents=True)
        monkeypatch.setattr(cli.loader, "__file__", configs / "loader.py")
        (self.out / "test_policy.py").touch()
        root = self.out / "weights"
        tracked = {
            "asset": self.asset / "nested/input",
            "checkpoint": root / "nested/input",
            "data": self.out / "data/pot.npz",
            "robot": configs / "robot/yam.yaml",
        }[source]
        tracked.parent.mkdir(parents=True)
        tracked.write_bytes(b"original")
        config = self.out / "policy.json"
        settings = {"checkpoint": str(root)} if source == "checkpoint" else {}
        config.write_text(json.dumps(settings))

        def deny(path: str | Path | int) -> object:
            if (
                not isinstance(path, int)
                and Path(path) == tracked.parent
                and (not during_worker or self.job.called)
            ):
                assert tracked.read_bytes() == b"original"
                raise PermissionError(str(path))
            return DEFAULT

        with (
            patch("os.scandir", wraps=scandir, side_effect=deny),
            patch("os.listdir", wraps=os.listdir, side_effect=deny),
            raises(PermissionError, match=tracked.parent.name),
        ):
            _run(self.out, [self.pair], f"--policy-config={config}")
        assert self.job.call_count == int(during_worker)
        assert not self.result.exists()

    @mark.parametrize("mode", [0o600, 0o640])
    def test_summary_replacement(self, mode: int) -> None:
        def fail(path: Path, _text: str) -> None:
            path.write_bytes(b"")
            raise OSError("disk full")

        assert _run(self.out, [self.pair]) == 0
        summary = self.out / "evaluation_summary.json"
        summary.chmod(mode)
        before = summary.read_bytes()
        disk_full = raises(OSError, match="disk full")
        with patch.object(Path, "write_text", fail), disk_full:
            _run(self.out, [self.pair], "--resume")
        assert summary.read_bytes() == before
        self.job.assert_called_once()
        assert _run(self.out, [self.pair], "--resume") == 0
        assert summary.read_bytes() == before
        assert summary.stat().st_mode & 0o777 == mode
        self.job.assert_called_once()


@mark.parametrize("pairing", ["by-index", "cartesian"])
def test_mixed_usd_formats(tmp_path: Path, pairing: str) -> None:
    roles = {"pot": "pots", "cooktop": "cooktops"}
    for role, category in roles.items():
        for index, ext in enumerate(("USD", "usda", "usdc")):
            folder = tmp_path / category / f"{role}_{index}"
            folder.mkdir(parents=True)
            (folder / "asset_size.json").write_text("{}")
            (folder / f"{folder.name}.{ext}").touch()

    invalid = tmp_path / "pots/pot_99"
    directory = invalid / "model.usd"
    directory.mkdir(parents=True)
    (invalid / "asset_size.json").write_text("{}")
    (directory / "nested.usd").touch()

    def scan(path: str | Path | int) -> object:
        if not isinstance(path, int) and Path(path) == tmp_path / "pots/pot_2":
            raise PermissionError(str(path))
        return scandir(path)

    with patch("os.scandir", scan), raises(PermissionError, match="pot_2"):
        cli.discover_asset_selections(tmp_path, roles, pairing=pairing)
    pairs = cli.discover_asset_selections(tmp_path, roles, pairing=pairing)
    expected = (
        ["0", "1", "2"]
        if pairing == "by-index"
        else [f"pot_{i}__cooktop_{j}" for i, j in product(range(3), repeat=2)]
    )
    assert [pair.name for pair in pairs] == expected


@mark.parametrize("module", [True, False])
@mark.parametrize("ignore_env,startup", [
    (False, None), (False, "done"), (True, None),
    (True, "stale-pyc"), (True, "safe-path"), (True, "worker-script"),
    (True, "device"), (True, "args"), (True, "invalid-path"),
    (True, '{"event":"shutdown"}'), (True, '["log"]'),
])
def test_cli_detects_worker_policy_edit(
    tmp_path: Path, module: bool, ignore_env: bool, startup: str | None
) -> None:
    launcher = tmp_path / "scripts/eval/evaluate.py"
    launcher.parent.mkdir(parents=True)
    copyfile(cli.__file__, launcher)
    worker = tmp_path / "simscale/evaluation/worker.py"
    worker.parent.mkdir(parents=True)
    copyfile(WORKER, worker)
    directory = tmp_path / "policies" if ignore_env else worker.parent
    directory.mkdir(exist_ok=True)
    policy = directory / "local_policy.py"
    asset = tmp_path / "objects/Pot/001"
    asset.mkdir(parents=True)
    (asset / "asset_size.json").write_text("{}")
    (asset / "001.usd").touch()
    (tmp_path / "simscale/__init__.py").write_text(
        f"import sys\n__path__ = [{str(ROOT / 'simscale')!r}]\n"
        f"if sys.argv[0] == {str(worker)!r}:\n"
        "    import local_policy\n    raise SystemExit(1)\n"
    )
    condition = {
        "args": "'PutPotOnCooktop-v0' in sys.argv and sys.argv[-1] == 'cpu'"
                " and '--asset' in sys.argv and not os.path.samefile("
                "sys.argv[sys.argv.index('--asset') + 1].split('=', 1)[1],"
                " 'objects/Pot/001')",
        "safe-path": "not sys.flags.safe_path",
        "worker-script": "sys.argv[0].endswith('worker.py')",
        "device": "os.environ.get('CUDA_VISIBLE_DEVICES') == '4'",
    }.get(startup or "")
    startup_dir = tmp_path if condition else directory
    paths = (startup_dir,) if ignore_env else (tmp_path, ROOT)
    site = paths[0] / "sitecustomize.py"
    if condition:
        site.write_text(f"import os, sys\nif {condition}:\n"
                        f"    sys.path.append({str(directory)!r})\n")
    elif startup == "invalid-path":
        site.write_text("import sys\nsys.path.append(42)")
    elif startup == "stale-pyc":
        site.write_text(f"import sys\nsys.path.remove({str(directory)!r})")
        with patch.object(sys, "pycache_prefix", None):
            mode = pyc.PycInvalidationMode.UNCHECKED_HASH
            pyc.compile(str(site), doraise=True, invalidation_mode=mode)
        site.write_text("")
    elif startup is not None:
        site.write_text(f"import atexit\natexit.register(print, {startup!r})")
    encoding = "utf-16-le" if ignore_env else "utf-8"
    env = dict(os.environ, PYTHONIOENCODING=encoding)
    env["PYTHONPATH"] = os.pathsep.join(map(str, paths))
    for k in ("CUDA_VISIBLE_DEVICES", "PYTHONSAFEPATH", "PYTHONPYCACHEPREFIX"):
        env.pop(k, None)
    entry = ["-m", "scripts.eval.evaluate"] if module else [str(launcher)]
    device = "4" if startup == "device" else "cpu"
    command = [
        sys.executable, *(["-E"] if ignore_env else []), *entry,
        "--task=PutPotOnCooktop-v0", "--policy=local_policy:create",
        "--asset-category=pot=Pot", "--seed=17", f"--devices={device}",
        "--output-root=out", "--resume",
    ]
    errors = (f"failed on {device}", "different run settings")
    for gain, message in enumerate(errors, start=1):
        policy.write_text(f"print('loaded gain {gain}')")
        if device == "4" and gain == 1:
            mixed = [*command, "--devices=4,5"]
            check = run(mixed, cwd=tmp_path, env=env, capture_output=True)
            assert check.returncode != 0 and b"devices" in check.stderr
            assert not (tmp_path / "out").exists()
        result = run(command, cwd=tmp_path, env=env, capture_output=True)
        assert result.returncode != 0
        if startup == "invalid-path":
            assert b"ValueError: Invalid worker search path" in result.stderr
            assert b"42" in result.stderr and not (tmp_path / "out").exists()
            return
        assert message in result.stderr.decode()
        log = tmp_path / "out/001/worker.log"
        assert "loaded gain 1" in log.read_text(encoding=encoding)
