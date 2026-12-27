# Python

## Setup

- Use Python 3.12 and `uv` 0.12.21 or newer.
- The root and each package with its own `uv.lock`, such as `packages/joylo`, are separate `uv` projects. Keep dependencies in the `pyproject.toml` of the project that uses them.
- Set `UV_PROJECT_ENVIRONMENT` to an absolute path outside the repo before every `uv sync` or `uv run`. This also replaces the in-repo path in the README's Newton camera commands.
- Use a separate environment for each checkout, each `uv` project, the Newton camera setup, and the checks below. Otherwise, syncing one removes packages that another needs.
- After changing dependencies, run `uvx uv@0.12.21 lock` in every affected project. Commit the lockfiles.
  In the root project, `uv` 0.13.10 also replaces `onnxruntime` with `onnxruntime-gpu`.

## Checks

From the repo root, run these checks before each commit that changes code, tests, or dependencies. Pull requests run the same checks in CI.

```bash
bash scripts/check_lockfiles.sh &&
uv sync --locked --only-group ci --only-group newton-base &&
uv run --no-sync ruff check &&
uv run --no-sync ruff check --config 'exclude=[]' --select E9,F --ignore F401,F403,F541,F811 &&
uv run --no-sync python scripts/check_comments.py origin/main &&
uv run --no-sync pyright &&
uv run --no-sync pytest tests
```

- New files must pass every Ruff rule and strict Pyright. In `pyproject.toml`, Ruff's `exclude` and Pyright's `ignore` list the older files that do not pass yet. The second Ruff command checks every file with basic rules.
- When a listed file passes, remove it from the list. Add only files merged from upstream. You may also add a file to Pyright's `ignore` if it imports a module that the `ci` group cannot install, such as `omni` or `i2rt`.
- Never put Python files in a folder whose name starts with a dot. Pyright skips those folders.
- When you add a package with its own lockfile, add it to the required projects in `scripts/check_lockfiles.sh`.
- When you add a package, add its folder to Pyright's `extraPaths` in the root `pyproject.toml`. If it supports Python older than 3.12, also set its version in Ruff's `per-file-target-version` and Pyright's `executionEnvironments`.
- If strict Pyright reports an unknown type from an older function, add the missing annotation to that function.
- For each changed file in Ruff's `exclude`, rerun the second Ruff command without `--ignore`. Compare with `origin/main` and fix any new violations.
- Treat a deleted suite or zero discovered tests as a failure.
- Do not reformat code you are not changing.

## Comments

- Stage new files before running `scripts/check_comments.py` as shown above. It compares tracked files in your working tree with the merge base of `HEAD` and `origin/main`. In CI, it compares the pull request merge commit with its first parent.
- The script checks `.py`, `.toml`, `.yaml`, and `.yml` files. The [comment rule](../../AGENTS.md#design-and-write-code) also applies to other code and configuration files.
- You can move existing comments, including between files. Edits and extra copies count as new comments. Remove outdated comments and new comments from upstream merges. The checker follows Git renames and compares the code beside repeated comments. If Git misses a rename or copies look alike, check every occurrence before deleting one.
- The checker reads TOML and YAML as UTF-8. If it cannot parse the original, it warns and counts comments in the repaired file as new. You can still delete the malformed file.
- Put an optional Python encoding header such as `# encoding: latin-1` or `# vim: set fileencoding=latin-1 :` on the first line. If you use `#!/usr/bin/env python3`, put it first and the encoding header second.
- Use `# ruff: noqa: E402` on its own line for a file or `# noqa: E402` on one import. The checker accepts `#noqa` and `# NOQA` too. Keep rule codes uppercase. You can combine `# noqa: F401` with `# fmt: skip` in either order. Ruff also accepts compact forms such as `#fmt:skip`. Keep `fmt:` together and use `# fmt: off` and `# fmt: on` separately.
- In GitHub workflows and action metadata, place a version note such as `# v7` after the pinned `uses` value, before any other field. For a multiline quoted value, put the note on the line with the closing quote.
- If a tool needs an unrecognized directive, add a test and extend `scripts/check_comments.py`. Explain why in the commit message and PR.

## Code

- Annotate function parameters and return types.
- Use frozen dataclasses for records and validate their values in `__post_init__`. Use enums for fixed choices.
- Use `@configclass` for Isaac Lab configurations.

## Tests

- Write pytest functions in `tests/test_<name>.py`. They must pass offline and without a GPU.
- If a test imports a new dependency, add it to the `ci` group in `pyproject.toml`.
- Put tests for a package that has its own `uv.lock` in `packages/<name>/tests/`. Add pytest to that package's `dev` group. Run them in its environment with `uv run --locked --project packages/<name> pytest packages/<name>/tests`, and add that command to CI.
- Test behavior callers can observe. Derive expected values from requirements.
- Set all random seeds. Specify units for tolerances on physical values.
- Write files created by tests under `tmp_path`.
