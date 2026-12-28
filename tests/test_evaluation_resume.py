import json
import py_compile as pyc
import sys
from contextlib import nullcontext
from itertools import product
from os import stat_result, utime
from pathlib import Path
from subprocess import check_call
from unittest.mock import Mock, patch
from zipfile import ZipFile

import numpy as np
from pytest import MonkeyPatch, fixture, mark, raises

from scripts.eval import evaluate as cli
from simscale.evaluation.assets import AssetSelection as Pair
from simscale.evaluation.protocol import Episode, Evaluation
from simscale.evaluation.video import EpisodeVideoRecorder as Recorder

DURATIONS = (np.timedelta64(2, "ns"), np.timedelta64(2, "s"))
EXTEND = "import pkgutil\n__path__ = pkgutil.extend_path(__path__, __name__)"
PAIR = Pair("pair", {"pot": str(Path("pot").resolve())})
OTHER = Pair("other", {"pot": str(Path("other").resolve())})


def _run(root: Path, pairs: list[Pair], *args: str) -> int:
    argv = ["evaluate", "--task=PutPotOnCooktop-v0", "--policy=test_policy:p"]
    argv += ["--episodes=1", "--num-envs=1", "--seed=17", "--devices=cpu"]
    argv += [f"--output-root={root}", *args]
    find = patch.object(cli, "discover_asset_selections", return_value=pairs)
    with patch.object(sys, "argv", argv), find:
        return cli.main()


class TestResume:
    @fixture(autouse=True)
    def setup(self, monkeypatch: MonkeyPatch, tmp_path: Path) -> None:
        self.out = tmp_path
        self.result = tmp_path / PAIR.name / "eval_metadata.json"
        monkeypatch.setattr(sys, "path", [str(tmp_path), *sys.path])
        self.job = Mock(return_value=1)

        def finish(command: list[str], **options: object) -> Mock:
            output = Path(command[command.index("--output") + 1])
            asset = command[command.index("--asset") + 1].split("=", 1)[1]
            self.job.edit()
            Evaluation(17, 1, 1, (Episode(0, 1, True, None, 1),)).save(
                output,
                assets_instance_paths={"pot": asset},
                model_path=None,
                timeout_steps=540,
                n_action_steps=self.job(command, **options),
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
                _run(self.out, [OTHER], arg)
            videos = self.out / OTHER.name / "videos"
            videos.mkdir()
            (videos / "prior.mp4").write_bytes(b"earlier video")
        self.job.side_effect = None if completed else InterruptedError
        outcome = nullcontext() if completed else raises(InterruptedError)
        with outcome:
            assert _run(self.out, [PAIR], initial) == 0
        pairs = [PAIR, OTHER] if first else [OTHER, PAIR]
        self.reject(pairs, f"saved physics mode is {previous}", arg)
        signature = self.out / PAIR.name / ".eval_run_signature"
        utime(signature, (1, 1))
        with outcome:
            assert _run(self.out, [PAIR], retry, "--resume") == 0
        assert self.job.call_count == (0 if completed else 1)
        assert signature.stat().st_mtime == 1
        signature.write_text(signature.read_text().rpartition(":")[2])
        self.reject([PAIR], "saved physics mode is unknown", retry)

    @mark.parametrize("artifact", ["worker.log", "videos/episode.mp4"])
    def test_unsigned_output(self, artifact: str) -> None:
        previous = self.out / PAIR.name / artifact
        previous.parent.mkdir(parents=True)
        previous.write_bytes(b"prior evaluation")
        self.reject([PAIR], "saved physics mode is unknown")

    @mark.parametrize(
        ("field", "value", "error"),
        [
            *((k, None, k) for k in ("success_rate", "q_score", "model_path")),
            ("success_rate", 2, "success_rate"),
            ("q_score", "bad", "q_score"),
            *((k, True, k) for k in ("n_episodes", "n_action_steps")),
            ("n_episodes", 1.0, "n_episodes"),
            ("n_action_steps", 3, "checksum"),
            ("timeout_steps", 540.0, "timeout_steps"),
        ],
    )
    def test_bad_result(self, field: str, value: object, error: str) -> None:
        assert _run(self.out, [PAIR]) == 0
        metadata = json.loads(self.result.read_text())
        metadata.pop(field)
        if value is not None:
            metadata[field] = value
        self.result.write_text(json.dumps(metadata))
        self.reject([OTHER, PAIR], error)

    @mark.parametrize("steps", [1, 2, np.int64(2), np.uint64(2), *DURATIONS])
    def test_steps(self, steps: object) -> None:
        self.job.return_value = steps
        if isinstance(steps, np.timedelta64):
            with raises(ValueError, match="n_action_steps"):
                _run(self.out, [PAIR])
            return
        assert _run(self.out, [PAIR], "--devices=0") == 0
        (self.out / OTHER.name).mkdir()
        summary_path = self.out / "evaluation_summary.json"
        original = json.loads(summary_path.read_text())["results"][0]
        saved = json.loads(self.result.read_text()) | {"success_rate": 0}
        self.job.edit = lambda: self.result.write_text(json.dumps(saved))
        assert _run(self.out, [PAIR, OTHER], "--devices=4,7", "--resume") == 0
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
            if path.parent.parent == self.out and path.suffix == ".json":
                raise OSError("Published file unavailable")
            return original(path, follow_symlinks=follow_symlinks)

        self.job.side_effect = [1, 2]
        if case == "duplicate":
            pairs = [PAIR, Pair(PAIR.name, OTHER.assets)]
            self.reject(pairs, "Duplicate evaluation", "--devices=0,1")
        elif case in ("cpu", "0,1"):
            original = Path.stat
            conflict = raises(ValueError, match="does not match")
            with patch.object(Path, "stat", stat), conflict:
                _run(self.out, [PAIR, OTHER], f"--devices={case}")
            assert len(list(self.out.glob("*/eval_metadata.json"))) == 1
        else:
            assert _run(self.out, [PAIR]) == 0
            if case == "swap":
                other = self.out / "other-run"
                assert _run(other, [PAIR], "--devices=0") == 0
                replacement = other / PAIR.name / self.result.name
                self.result.write_bytes(replacement.read_bytes())
                self.reject([OTHER, PAIR], "result")
            else:
                assert _run(self.out, [OTHER]) == 0
                fresh = Pair("fresh", {"pot": "pot3"})
                self.reject([fresh, PAIR, OTHER], "does not match")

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
        self.reject([PAIR], "n_action_steps", flag)
        config.write_text(json.dumps(settings))
        with raises(InterruptedError):
            _run(self.out, [PAIR], flag)
        if key == "dir":
            env = self.job.call_args.kwargs["env"]
            code = "import fresh, latest; assert latest.gain == 1"
            check_call([sys.executable, "-c", code], env=env, cwd=model.parent)
        model.write_text("gain = 2")
        self.reject([PAIR], "settings", flag)
        model.write_text("gain = 1")
        with raises(InterruptedError):
            _run(self.out, [PAIR], flag, "--resume")

    def test_zip_import(self) -> None:
        archive = self.out / "policy.zip"
        for gain in (1, 2):
            with ZipFile(archive, "w") as policy:
                policy.writestr("test_policy.py", f"gain = {gain}")
                policy.writestr("alt/test_policy.py", "gain = 3")
            with patch.object(sys, "path", [str(archive), *sys.path]):
                if gain == 1:
                    assert _run(self.out, [PAIR]) == 0
                    sys.path.insert(0, str(archive / "alt"))
                self.reject([PAIR], "settings")

    @mark.parametrize("damage", ["partial", "slot", "empty", "corrupt"])
    def test_recordings(self, damage: str) -> None:
        assert _run(self.out, [PAIR], "--record-video") == 0
        videos = self.out / PAIR.name / "videos"
        rec = Recorder(videos, environments=1, fps=30, camera="rgb")
        rec.record({"policy": {"rgb": np.zeros((1, 16, 16, 3), np.uint8)}})
        clip = rec.finish(0, 1, success=True, q_score=None)
        assert _run(self.out, [PAIR], "--record-video", "--resume") == 0
        self.job.assert_called_once()
        if damage == "partial":
            clip.rename(videos / ".env_00000_episode_00001.partial.mp4")
        elif damage == "slot":
            clip.rename(videos / clip.name.replace("env_00000", "env_00001"))
        else:
            clip.write_bytes(b"" if damage == "empty" else b"invalid")
        self.reject([PAIR], "video", "--record-video")

    @mark.parametrize("file", ["test_policy.py", "test_policy/__init__.py"])
    def test_live_edit(self, file: str) -> None:
        (self.out / "test_policy.py").touch()
        source = self.out / file
        source.parent.mkdir(exist_ok=True)
        source.write_text("gain = 1")
        self.job.edit = lambda: source.write_text("gain = 2")
        with raises(ValueError, match="changed"):
            _run(self.out, [PAIR, OTHER])
        self.job.assert_called_once()
        assert not list(self.out.rglob("eval_metadata.json"))

    @mark.parametrize("change", ["size", "mesh", "add", "remove"])
    def test_asset_change(self, change: str) -> None:
        asset = self.out / "pot"
        mesh = asset / "meshes/pot.usd"
        mesh.parent.mkdir(parents=True)
        mesh.write_bytes(b"original")
        size = asset / "asset_size.json"
        size.write_text('{"size":{"z":1}}')
        pair = Pair("pair", {"pot": str(asset)})
        assert _run(self.out, [pair]) == 0
        if change == "size":
            size.write_text('{"size":{"z":2}}')
        elif change == "mesh":
            mesh.write_bytes(b"modified")
        elif change == "add":
            (asset / "texture.png").touch()
        else:
            mesh.unlink()
        self.reject([OTHER, pair], "settings")

    def test_asset_edit_during_worker(self) -> None:
        asset = self.out / "pot"
        asset.mkdir()
        pair = Pair("pair", {"pot": str(asset)})
        self.job.edit = lambda: (asset / "new.usd").touch()
        with raises(ValueError, match="asset changed"):
            _run(self.out, [pair, OTHER])
        self.job.assert_called_once()
        assert not self.result.exists()

    def test_unchanged_pair_can_be_reused(self) -> None:
        asset = self.out / "pot"
        asset.mkdir()
        pair = Pair("pair", {"pot": str(asset)})
        assert _run(self.out, [OTHER]) == 0
        (asset / "object.usd").touch()
        self.job.reset_mock()
        assert _run(self.out, [OTHER, pair], "--resume") == 0
        self.job.assert_called_once()

    def test_failed_summary(self) -> None:
        def fail(path: Path, _text: str) -> None:
            path.write_bytes(b"")
            raise OSError("disk full")

        assert _run(self.out, [PAIR]) == 0
        summary = self.out / "evaluation_summary.json"
        before = summary.read_bytes()
        with (
            patch.object(Path, "write_text", fail),
            raises(OSError, match="disk full"),
        ):
            _run(self.out, [PAIR], "--resume")
        assert summary.read_bytes() == before
        self.job.assert_called_once()
        assert _run(self.out, [PAIR], "--resume") == 0
        assert summary.read_bytes() == before
