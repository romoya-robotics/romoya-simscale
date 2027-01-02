"""Check recorded capability evidence against an independent scenario plan."""

import argparse
import json
import os
import subprocess
import sys
import tomllib
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from simscale.configs.capabilities import Combination, ComputeMode, Stage

FIRST = "5c7791443e232efd131ad0eae71f7defc4d99149"
type Record = dict[str, object]
type Locks = dict[str, list[object]]
Kind = StrEnum("Kind", "support compatibility exclusion restriction "
                       "property condition")
Setting = StrEnum("Setting", "fixed variable disabled")
Baseline = StrEnum("Baseline", "base first")


def require(valid: bool, reason: str) -> None:
    if not valid:
        raise ValueError(reason)


def record(value: object) -> Record:
    if isinstance(value, dict):
        return {**value}
    raise ValueError(f"Expected object, got {value!r}")


def array(value: object) -> list[object]:
    if isinstance(value, list):
        return [*value]
    raise ValueError(f"Expected array, got {value!r}")


def text(value: object) -> str:
    if isinstance(value, str) and value.strip():
        return value
    raise ValueError(f"Expected nonblank string, got {value!r}")


def unique(pairs: list[tuple[str, object]]) -> Record:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError(f"Duplicate key in {pairs!r}")
    return result


def canonical(value: object) -> str:
    return json.dumps(value, allow_nan=False, sort_keys=True)


def read(path: Path) -> object:
    value: object = json.loads(path.read_bytes(), object_pairs_hook=unique)
    canonical(value)
    return value


def sample(value: object) -> object:
    return value if type(value) in (int, float) else canonical(value)


def number(value: object) -> float:
    if type(value) is int or type(value) is float:
        return value
    raise ValueError(f"Expected number: {value!r}")


def observations(plan: Record, result: Record) -> None:
    expected = record(plan["expected"])
    actual = record(result["observations"])
    require(bool(expected) and expected.keys() == actual.keys(),
            f"Wrong observations: {expected.keys() ^ actual.keys()}")
    setting = Setting(plan["setting"])
    text(plan["property"])
    text(plan["timing"])
    require(type(plan["reset"]) is bool, f"Invalid reset: {plan['reset']}")
    fixed, disabled = setting == Setting.fixed, setting == Setting.disabled
    if "range" in plan:
        low, high = map(number, array(plan["range"]))
        require(low <= high and (disabled or (low == high) == fixed),
                f"Invalid range: {plan['range']}")

        def allowed(value: object) -> bool:
            return low <= number(value) <= high
    else:
        choices = set(map(sample, array(plan["choices"])))
        require(disabled or (bool(choices) and
                (len(choices) == 1) == fixed), f"Invalid choices: {choices}")

        def allowed(value: object) -> bool:
            return sample(value) in choices

    applied: dict[str, list[object]] = {}
    for key, fields in expected.items():
        target, separator, time = key.partition("/")
        require(bool(target and separator and time), f"Invalid event: {key}")
        event, seen = record(fields), record(actual[key])
        draws, updates = array(seen["draws"]), array(seen["updates"])
        for name, values in (("draws", draws), ("updates", updates)):
            count = event[name]
            require(type(count) is int and count == len(values),
                    f"{key}: expected {count} {name}, got {values}")
            for value in values:
                require(allowed(value), f"{key}: invalid {name} {value!r}")
        if disabled:
            require(not draws and not updates, f"{key}: disabled sampling")
        if draws and not updates:
            text(event["unused"])
        if "same_as" in event:
            source = text(event["same_as"])
            require(not draws and "same_as" not in record(expected[source]),
                    f"Invalid source: {source}")
            final = record(actual[source])["value"]
        elif updates:
            require(fixed or list(map(sample, draws)) ==
                    list(map(sample, updates)),
                    f"{key}: {draws} vs {updates}")
            applied.setdefault(target, []).append(sample(updates[-1]))
            final = updates[-1]
        else:
            final = event["value"]
        for value in (seen["value"], event.get("value", final), *updates[-1:]):
            require(sample(value) == sample(final), f"{key}: {value}!={final}")
    require(disabled or bool(applied), "Missing applications")
    for target, values in applied.items():
        require(len(values) >= 2, f"Too few applications: {target}")
        require(fixed or any(v != values[0] for v in values),
                f"No variation: {target} {values}")


@dataclass(frozen=True)
class Scenario:
    kind: Kind
    combination: Combination
    mode: str
    format: str

    def __post_init__(self) -> None:
        if self.mode in ("dry-run", "resume-complete"):
            require(self.kind == Kind.compatibility and
                    self.combination.stage == Stage.EVALUATION,
                    f"Invalid preview: {self}")


def verify(scenario: Scenario, plan: Record, result: Record) -> None:
    kind, mode = scenario.kind, scenario.mode
    if "reused_from" in result:
        text(result["reused_from"])
        text(result["justification"])
    client = scenario.combination.controller
    negative = kind in (Kind.exclusion, Kind.restriction)
    if negative:
        text(result["reason"])
        if "citation" in result:
            text(result["citation"])
            return
    text(result["command"])
    inputs = record(result["inputs"])
    seed = result["seed"]
    require(seed is None or (type(seed) is int and 0 <= seed < 2**31),
            f"Invalid seed: {seed}")
    status = result["exit"]
    if client:
        text(result["client_command"])
        require(result["client"] == client, f"Expected client {client}")
    if negative:
        text(result["failure"])
        require(type(status) is int and status != 0, f"Failure: {status}")
        return
    success = status is None if client else type(status) is int and status == 0
    require(success, f"Exit status: {status}")
    if kind == Kind.property:
        observations(plan, result)
    elif kind == Kind.condition:
        text(plan["condition"])
        details = record(plan["expected"])
        require(bool(details) and canonical(details) ==
                canonical(result["observations"]),
                f"Unexpected condition details: {result['observations']}")
    elif mode in ("dry-run", "resume-complete"):
        pairs = list(map(text, array(result["pairs"])))
        require(type(result["workers"]) is int and result["workers"] == 0
                and bool(pairs),
                f"Expected pairs without workers: {result}")
        if mode == "resume-complete":
            require(inputs["saved"] == pairs, "Missing saved results")
    else:
        episodes = result["episodes"]
        text(result["output"])
        require(type(episodes) is int and episodes > 0,
                f"Invalid episode count: {episodes}")
        require(not client or scenario.format == "hdf5", "Expected hdf5")
        schema = record(result["schema"])
        fields = record(schema["fields"])
        require(bool(fields and array(schema["layout"])), f"Empty {schema}")
        array(schema["action_order"])
        for field in fields.values():
            dtype, shape, unit = array(field)
            text(dtype)
            array(shape)
            text(unit)


def compare(head: Record, base: Record) -> None:
    for key in ("names", "options"):
        before, after = (set(map(text, array(r[key]))) for r in (base, head))
        require(bool(before) and before <= after,
                f"Lost {key}: {before - after}")
    defaults = record(head["defaults"])
    for key, value in record(base["defaults"]).items():
        require(canonical(defaults[key]) == canonical(value),
                f"Changed default: {key}")
    fields = ("command", "inputs", "seed", "schema", "pairs", "client_command")
    for key in fields:
        if key in head or key in base:
            require(canonical(head[key]) == canonical(base[key]),
                    f"Changed {key}: {head[key]!r} vs {base[key]!r}")


def check(path: Path, revisions: dict[str, str], changed: set[str],
          upgrade: bool, files: set[str]) -> None:
    scope = record(read(path.with_name("scope.json")))
    cases: dict[str, Record] = {}
    for item in array(read(path)):
        case = record(item)
        name = text(case.get("id"))
        require(name not in cases, f"Duplicate case: {name}")
        cases[name] = case
    require(bool(scope and cases), "Empty scope or cases")
    for key, entry in scope.items():
        name = text(key)
        try:
            plan = record(entry)
            paths = set(map(text, array(plan.pop("paths"))))
            missing = paths - files - changed
            require(not missing, f"Unknown files: {missing}")
            marked = plan.pop("changed")
            require(type(marked) is bool, f"Invalid changed: {marked}")
            if not (upgrade or marked or paths & changed):
                continue
            kind = Kind(plan["kind"])
            stage, task, robot, mode, *client = map(
                text, array(plan["combination"]))
            require(len(client) <= 1, f"Invalid controller: {client}")
            combo = Combination(Stage(stage), task, robot, ComputeMode(mode),
                                client[0] if client else None)
            scenario = Scenario(kind, combo, text(plan["mode"]),
                                text(plan["format"]))
            roles = ["head"]
            if kind == Kind.compatibility:
                bases = array(plan.pop("baselines", ["base", "first"]))
                require(bool(bases), f"Invalid baselines: {bases}")
                roles.extend(map(Baseline, bases))
            if kind == Kind.exclusion and plan.get("new") is not True:
                roles.append("base")
            runs: list[Record] = []
            for role in roles:
                name = f"{key}@{role}"
                case = cases.pop(name)
                result = record(case.pop("result"))
                expected = dict(plan, id=name, revision=revisions[role])
                if canonical(case) != canonical(expected):
                    raise ValueError(f"Expected {expected}, got {case}")
                verify(scenario, plan, result)
                runs.append(result)
            if kind == Kind.compatibility:
                outputs = {os.path.normpath(text(r["output"])) for r in runs}
                require(len(outputs) == len(runs), f"Reused output: {outputs}")
                for baseline in runs[1:]:
                    compare(runs[0], baseline)
        except KeyError as error:
            raise ValueError(f"{name}: missing {error}") from error
        except ValueError as error:
            raise ValueError(f"{name}: {error}") from error
    require(not cases, f"Unexpected cases: {list(cases)}")


def git(*args: str) -> str:
    return subprocess.check_output(["git", *args], text=True).rstrip("\n")


def locks(contents: str) -> Locks:
    versions: Locks = {}
    for package in tomllib.loads(contents)["package"]:
        name, source = package["name"], package["source"]
        if name.startswith(("isaaclab", "isaacsim")) or "git" in source:
            versions.setdefault(name, []).append([package["version"], source])
    return versions


def simulator_changed(head: Locks, base: Locks) -> bool:
    names = head.keys() | base.keys()
    return any(head.get(key) != base.get(key) for key in names
               if key.startswith(("isaaclab", "isaacsim")))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", type=Path)
    path: Path = parser.parse_args().cases
    try:
        head = git("rev-parse", "HEAD")
        base = git("merge-base", "origin/main", head)
        revisions = {"head": head, "base": base, "first": FIRST}
        paths = git("diff", "--name-only", "-z", "--no-renames", base, head)
        changed = set(paths.rstrip("\0").split("\0"))
        versions = {rev: locks(git("show", f"{rev}:uv.lock"))
                    for rev in set(revisions.values())}
        upgrade = simulator_changed(versions[head], versions[base])
        files = git("ls-tree", "-rz", "--name-only", head)
        check(path, revisions, changed, upgrade, set(files.split("\0")))
        sys.stdout.write(canonical(versions) + "\n")
    except (OSError, KeyError, ValueError, RecursionError,
            subprocess.CalledProcessError) as error:
        parser.error(f"{path}: {error}")


if __name__ == "__main__":
    main()
