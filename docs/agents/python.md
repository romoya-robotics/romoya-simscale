# Python

## Setup

- Use Python 3.12 and `uv` 0.12.21 or newer.
- The root and each package with its own `uv.lock`, such as `packages/joylo`, are separate `uv` projects. Keep dependencies in the `pyproject.toml` of the project that uses them.
- Set `UV_PROJECT_ENVIRONMENT` to an absolute path outside the repo before every `uv sync` or `uv run`. This also replaces the in-repo path in the README's Newton camera commands.
- Use a separate environment for each checkout, each `uv` project, the Newton camera setup, and the checks below. Otherwise, syncing one removes packages that another needs.
- After changing dependencies, run `uvx uv@0.12.21 lock` in every affected project. Commit the lockfiles.
  In the root project, `uv` 0.13.10 also replaces `onnxruntime` with `onnxruntime-gpu`.

## Checks

From the repo root, run these checks before each commit that changes code, tests, or dependencies. CI runs the same checks.

```bash
for lock in uv.lock packages/*/uv.lock; do uv lock --check --project "$(dirname "$lock")"; done
uv sync --locked --only-group ci --only-group newton-base
uv run --no-sync ruff check
uv run --no-sync ruff check --config 'exclude=[]' --select E9,F --ignore F401,F403,F541,F811
uv run --no-sync python scripts/check_comments.py origin/main
uv run --no-sync pyright
uv run --no-sync pytest tests
```

- New files must pass every Ruff rule and strict Pyright. In `pyproject.toml`, Ruff's `exclude` and Pyright's `ignore` list the older files that do not pass yet. The second Ruff command checks every file with basic rules.
- When a listed file passes, remove it from the list. Add only files merged from upstream. You may also add a file to Pyright's `ignore` if it imports a module that the `ci` group cannot install, such as `omni` or `i2rt`.
- Never put Python files in a folder whose name starts with a dot. Pyright skips those folders.
- When you add a package, add its folder to Pyright's `extraPaths` in the root `pyproject.toml`. If it supports Python older than 3.12, also set its version in Ruff's `per-file-target-version` and Pyright's `executionEnvironments`.
- If strict Pyright reports an unknown type from an older function, add the missing annotation to that function.
- For each changed file in Ruff's `exclude`, rerun the second Ruff command without `--ignore`. Compare with `origin/main` and fix any new violations.
- `scripts/check_comments.py` rejects new comments in Python, TOML, and YAML files. Stage new files before you run it. Delete an outdated comment instead of editing it. When you merge from upstream, delete the comments that the merge adds. If a tool needs a comment form that the script rejects, add the form to `TOOL_COMMENT`.
- Treat a deleted suite or zero discovered tests as a failure.
- Do not reformat code you are not changing.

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
