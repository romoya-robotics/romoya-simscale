#!/usr/bin/env bash
set -eu

for lock in uv.lock packages/joylo/uv.lock packages/robot_control/uv.lock; do
    if [[ ! -f "$lock" ]]; then
        echo "Missing required lockfile $lock" >&2
        exit 1
    fi
done

for lock in ./uv.lock packages/*/uv.lock; do
    project=${lock%/*}
    if [[ ! -f "$project/pyproject.toml" ]]; then
        echo "Missing $project/pyproject.toml for $lock" >&2
        exit 1
    fi
    echo "Checking $lock"
    uv lock --check --project "$project"
done
