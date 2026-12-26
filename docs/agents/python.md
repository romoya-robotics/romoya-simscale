# Python

## Setup

- Use Python 3.12 and `uv` 0.12.21 or newer.
- The repo has three locked `uv` projects: the root, `packages/joylo`, and `packages/robot_control`. Keep dependencies in the `pyproject.toml` of the project that uses them.
- Set `UV_PROJECT_ENVIRONMENT` to an absolute path outside the repo before every `uv sync` or `uv run`. This also replaces the in-repo path in the README's Newton camera commands.
- Use a separate environment for each checkout, each `uv` project, and the Newton camera setup. Otherwise, syncing one removes packages that another needs.
- After changing dependencies, run `uv lock` in every affected project. Commit the lockfiles.

## Checks

From the repo root, run these checks before each commit that changes code, tests, or dependencies.
If neither the checkout nor `origin/main` has `tests/`, report the root tests as "not run" and run all other checks.
Treat a deleted suite or zero discovered tests as a failure.

```bash
uvx ruff@0.17.8 check --select E9,F --ignore F401,F403,F541,F811 .
uv lock --check
uv lock --check --project packages/joylo
uv lock --check --project packages/robot_control
uv run --locked python -m unittest discover -s tests
```

- Rerun Ruff on changed Python files without `--ignore`. Compare with `origin/main` and fix any new violations.
- Do not reformat code you are not changing.

## Code

- Annotate function parameters and return types.
- Use frozen dataclasses for records and validate their values in `__post_init__`. Use enums for fixed choices.
- Use `@configclass` for Isaac Lab configurations.

## Tests

- Write `unittest.TestCase` tests in `tests/test_<name>.py`. They must pass offline and without a GPU.
- Put tests for `packages/joylo` or `packages/robot_control` in that package's own `tests/` folder. Run them in its environment with `uv run --locked --project packages/<name> python -m unittest discover -s packages/<name>/tests`.
- Test behavior callers can observe. Derive expected values from requirements.
- Set all random seeds. Specify units for tolerances on physical values.
- Write files created by tests under `tempfile.TemporaryDirectory`.
