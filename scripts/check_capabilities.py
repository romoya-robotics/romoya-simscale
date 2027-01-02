"""Check recorded capability evidence against an independent scenario plan."""

import argparse
import json
import re
import sys
import tomllib
from dataclasses import dataclass
from enum import StrEnum
from os.path import abspath, realpath
from pathlib import Path
from subprocess import CalledProcessError, check_output

from simscale.configs.capabilities import Combination, ComputeMode, Stage

FIRST = "5c7791443e232efd131ad0eae71f7defc4d99149"
type Record = dict[str, object]
SIMULATOR = ("isaaclab", "isaacsim")
Kind = StrEnum("Kind", "support compatibility exclusion restriction "
                       "property condition")
Setting = StrEnum("Setting", "fixed variable disabled")
Preview = StrEnum("Preview", {"dry": "dry-run", "resume": "resume-complete"})
Baseline = StrEnum("Baseline", "base first")
canonical = json.JSONEncoder(allow_nan=False, sort_keys=True).encode


def require(valid: bool, reason: str) -> None:
    if not valid:
        raise ValueError(reason)


def record(value: object) -> Record:
    if isinstance(value, dict):
        return {**value}
    raise ValueError(f"Expected object, got {value!r}")


def array(value: object, *sizes: int) -> list[object]:
    if isinstance(value, list):
        items: list[object] = [*value]
        require(not sizes or len(items) in sizes, f"Length {sizes}: {items}")
        return items
    raise ValueError(f"Expected array, got {value!r}")


def text(value: object) -> str:
    if isinstance(value, str) and value.strip():
        return value
    raise ValueError(f"Expected nonblank string, got {value!r}")


def unique(pairs: list[tuple[str, object]]) -> Record:
    result: Record = {}
    for key, value in pairs:
        require(key not in result, f"Duplicate key: {key}")
        result[key] = value
    return result


def sample(value: object) -> object:
    if isinstance(value, list):
        items: list[object] = [*value]
        return tuple(map(sample, items))
    if isinstance(value, dict):
        fields: Record = {**value}
        return frozenset((k, sample(v)) for k, v in fields.items())
    return value if type(value) in (int, float) else canonical(value)


def number(value: object) -> float:
    if type(value) is int or type(value) is float:
        return value
    raise ValueError(f"Expected number: {value!r}")


def observations(plan: Record, result: Record) -> None:
    expected, actual = record(plan["expected"]), record(result["observations"])
    require(bool(expected) and expected.keys() == actual.keys(),
            f"Wrong observations: {expected.keys() ^ actual.keys()}")
    setting = Setting(plan["setting"])
    text(plan["property"])
    text(plan["timing"])
    require(type(plan["reset"]) is bool, f"Invalid reset: {plan['reset']}")
    fixed, disabled = setting == Setting.fixed, setting == Setting.disabled
    if "range" in plan:
        low, high = map(number, array(plan["range"], 2))
        require("choices" not in plan, "Both range and choices supplied")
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

    applied: dict[str, Record] = {}
    for key, fields in expected.items():
        require(key.count("/") == 1, f"Invalid event: {key}")
        target, _ = map(text, key.split("/"))
        event, seen = record(fields), record(actual[key])
        draws, updates = array(seen["draws"]), array(seen["updates"])
        for name, values in (("draws", draws), ("updates", updates)):
            count = event[name]
            require(type(count) is int and count == len(values) <= 1,
                    f"{key}: expected 0/1 {name}, plan {count}, got {values}")
            require(all(map(allowed, values)), f"{key}: invalid {values}")
        require(not (disabled and (draws or updates)), f"{key}: {seen}")
        if unused := bool(draws and not updates):
            text(event["unused"])
        require(unused == ("unused" in event), f"{key}: {unused=}")
        ref = text(event.get("shared_from", key))
        if "shared_from" in event:
            origin = record(actual[ref])
            require(not draws and bool(updates and origin["updates"]),
                    f"{key}: expected only an update from {ref}")
            draws = array(origin["draws"], 1)
        if "same_as" in event:
            source = text(event["same_as"])
            require(not updates and "same_as" not in record(expected[source]),
                    f"Invalid source: {source}")
            final = record(actual[source])["value"]
        elif updates:
            require((fixed and not draws) or sample(draws) == sample(updates),
                    f"{key}: {draws} vs {updates}")
            final = updates[0]
        else:
            final = event["value"]
        if updates or disabled:
            applied.setdefault(target, {})[ref] = sample(final)
        for value in (seen["value"], event.get("value", final)):
            require(sample(value) == sample(final), f"{key}: {value}!={final}")
    require(bool(applied), "Missing applications")
    for target, events in applied.items():
        require(len(events) >= 2, f"Too few observations: {target}")
        require(setting != Setting.variable or len(set(events.values())) > 1,
                f"No variation: {target} {events}")


@dataclass(frozen=True)
class RunOutcome:
    kind: Kind
    combination: Combination
    plan: Record
    result: Record

    def __post_init__(self) -> None:
        plan, result, kind = self.plan, self.result, self.kind
        mode, fmt = text(plan["mode"]), text(plan["format"])
        negative = kind in (Kind.exclusion, Kind.restriction)
        evaluation = self.combination.stage == Stage.EVALUATION
        if mode in Preview:
            require(evaluation and (negative or kind == Kind.compatibility),
                    f"Invalid preview: {kind} {self.combination.stage}")
        if kind == Kind.restriction:
            text(plan["affected"])
        if negative:
            text(result["reason"])
            if "citation" in result:
                text(result["citation"])
                return
        text(result["command"])
        inputs = result["inputs"] = record(result["inputs"])
        seed, limit = result["seed"], 2**32 if evaluation else 2**31
        require(seed is None or (type(seed) is int and
                (negative or 0 <= seed < limit)), f"Invalid seed: {seed}")
        if client := self.combination.controller:
            text(result["client_command"])
            require(result["client"] == client, f"Client: {result['client']}")
        if (status := result["exit"]) is not None or not client:
            live = client and kind in (Kind.support, Kind.compatibility)
            require(not live and type(status) is int and
                    (negative or status == 0), f"Exit status: {status}")
        if negative:
            text(result["failure"])
            if status == 0:
                text(result["failed_check"])
        elif kind == Kind.property:
            observations(plan, result)
        elif kind == Kind.condition:
            text(plan["condition"])
            details, seen = record(plan["expected"]), result["observations"]
            require(bool(details) and canonical(details) == canonical(seen),
                    f"Unexpected observations: {seen}")
        elif mode in Preview:
            pairs = result["pairs"] = sorted(map(text, array(result["pairs"])))
            counts = [result["workers"], result.get("episodes", 0)]
            empty = all(type(v) is int and v == 0 for v in counts)
            require(empty and bool(pairs), f"Preview: {pairs=}, {counts=}")
            if mode == Preview.resume:
                saved = sorted(map(text, array(inputs.pop("saved"))))
                require(saved == pairs, f"{saved=} != {pairs}")
        else:
            episodes = result["episodes"]
            path = text(result["output"])
            has_name = path.rpartition("/")[2] not in ("", ".", "..")
            require("\0" not in path and (fmt != "hdf5" or has_name),
                    f"Invalid output: {path!r}")
            require(type(episodes) is int and episodes > 0, f"{episodes=}")
            require(not client or fmt == "hdf5", f"Bad format: {fmt}")
            schema = result["schema"] = record(result["schema"])
            fields, layout = record(schema["fields"]), array(schema["layout"])
            require(bool(fields and layout), f"Empty {schema}")
            schema["layout"] = sorted(map(text, layout))
            for item in [*array(schema["action_order"]), *fields]:
                text(item)
            for field in fields.values():
                dtype, shape, unit = array(field, 3)
                text(dtype)
                for n in array(shape):
                    require(type(n) is int and n >= 0, f"Bad dimension: {n}")
                text(unit)


def compare(head: Record, base: Record) -> None:
    for key in ("names", "options"):
        old, new = (set(map(text, array(r[key]))) for r in (base, head))
        require(bool(old), f"Empty baseline {key}")
        require(old <= new, f"Lost {key}: {old - new}")
    defaults = record(head["defaults"])
    for key, value in record(base["defaults"]).items():
        require(canonical(defaults[key]) == canonical(value),
                f"Changed default: {key}")
    fields = ("command", "inputs", "seed", "schema", "pairs", "client_command")
    for key in fields:
        if key in head or key in base:
            require(canonical(head[key]) == canonical(base[key]),
                    f"Changed {key}: {head[key]!r} vs {base[key]!r}")


def check(scope: Record, rows: list[object], revisions: dict[str, str],
          changed: set[str], upgrade: bool, files: set[str]) -> set[str]:
    reused: set[str] = set()
    recorded: dict[Path, str] = {}
    local: dict[Path, str] = {}
    cases = unique([(text(r.get("id")), r) for r in map(record, rows)])
    canonical((scope, cases))
    for key, entry in scope.items():
        name = f"scope.json: {text(key)}"
        try:
            plan = record(entry)
            paths = array(plan.pop("paths"))
            for p in paths:
                require(isinstance(p, str) and p != "" and
                        (p in files or p in changed), f"Unknown file: {p!r}")
            marked = plan.pop("changed")
            require(type(marked) is bool, f"Invalid changed: {marked}")
            if not upgrade and not marked and changed.isdisjoint(paths):
                continue
            stage, task, robot, mode, *client = map(
                text, array(plan["combination"], 4, 5))
            combo = Combination(Stage(stage), task, robot, ComputeMode(mode),
                                client[0] if client else None)
            roles = ["head"]
            if (kind := Kind(plan["kind"])) == Kind.compatibility:
                bases = array(plan.pop("baselines", ["base", "first"]), 1, 2)
                roles.extend(map(Baseline, bases))
            if kind == Kind.exclusion and plan.get("new") is not True:
                roles.append("base")
            runs: dict[str, RunOutcome] = {}
            for role in roles:
                name = f"{key}@{role}"
                case = record(cases.pop(name))
                result = record(case.pop("result"))
                expected = dict(plan, id=name, revision=revisions[role])
                if canonical(case) != canonical(expected):
                    raise ValueError(f"Expected {expected}, got {case}")
                runs[role] = RunOutcome(kind, combo, plan, result)
                rev = text(result.get("reused_from", revisions[role]))
                if "reused_from" in result:
                    require(bool(re.fullmatch("[0-9a-f]{40}", rev)),
                            f"Invalid reuse revision: {rev}")
                    text(result["justification"])
                    reused.add(rev)
                if kind != Kind.compatibility:
                    continue
                directory = text(result["output_dir"])
                artifact = text(result.get("output", "."))
                run = name if role == "head" else f"{key}@{rev}"
                root = "output" not in result or plan["format"] != "hdf5"
                for norm, used in ((abspath, recorded), (realpath, local)):
                    out = Path(norm(directory))
                    f = Path(norm(out / artifact))
                    require(bool(f.relative_to(out).parts) or root, f"Bad {f}")
                    require(used.setdefault(out, run) == run, f"Reused {out}")
                if role != "head":
                    compare(runs["head"].result, result)
        except (KeyError, ValueError) as error:
            prefix = "missing " if isinstance(error, KeyError) else ""
            raise ValueError(f"{name}: {prefix}{error}") from error
    for used in (recorded, local):
        for out in used:
            require(used.keys().isdisjoint(out.parents), f"Nested: {out}")
    require(not cases, f"Unexpected cases: {list(cases)}")
    return reused


def locks(contents: str) -> tuple[dict[str, list[object]], list[object]]:
    versions: dict[str, list[object]] = {}
    packages = tomllib.loads(contents)["package"]
    for package in packages:
        name, source = package["name"], package["source"]
        if name.startswith(SIMULATOR) or "git" in source:
            versions.setdefault(name, []).append([package["version"], source])
    return versions, [p for p in packages if p["name"].startswith(SIMULATOR)]


def git(*a: str) -> str:
    return check_output(["git", *a]).decode(errors="surrogateescape").rstrip()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", type=Path)
    cases: Path = parser.parse_args().cases
    path = cases.parent / "scope.json"
    try:
        decode = json.JSONDecoder(object_pairs_hook=unique).decode
        require(bool(scope := record(decode(path.read_text()))), "Empty scope")
        rows = array(decode((path := cases).read_text()))
        path = None
        head = git("rev-parse", "HEAD")
        base = git("merge-base", "origin/main", head)
        refs = {"head": head, "base": base, "first": FIRST}
        paths = git("diff", "--name-only", "-z", "--no-renames", base, head)
        pins = {rev: locks(git("show", f"{rev}:uv.lock"))
                for rev in set(refs.values())}
        full = pins[head][1] != pins[base][1]
        files = set(git("ls-tree", "-rz", "--name-only", head).split("\0"))
        reused = check(scope, rows, refs, set(paths.split("\0")), full, files)
        for rev in reused - pins.keys():
            require(git("cat-file", "-t", rev) == "commit", f"Bad SHA: {rev}")
            pins[rev] = locks(git("show", f"{rev}:uv.lock"))
        sys.stdout.write(canonical({k: v[0] for k, v in pins.items()}) + "\n")
    except (OSError, KeyError, ValueError, RecursionError,
            CalledProcessError) as error:
        parser.error(f"{path}: {error}" if path else str(error))


if __name__ == "__main__":
    main()
