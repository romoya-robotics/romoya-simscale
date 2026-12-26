# Isaac Sim

- Use the Isaac Sim and Isaac Lab versions in the root `uv.lock`.
- Before using an API, inspect its installed source or run it.
- The maintainer, GitHub user `Ruofan-AI`, has accepted NVIDIA's EULA. When working for them, set `OMNI_KIT_ACCEPT_EULA=YES` on every Isaac Sim run without asking.
- When working for anyone else, get their acceptance before setting it. Never hard-code acceptance in code or configuration.

## Run the simulator

1. Check GPU and system memory. Default to one Isaac Sim process per GPU. Before sharing a GPU across processes, verify stability, output correctness, and throughput.
2. Use the README command for the stage, with `--headless` for unattended runs where the script supports it. Capture the full log.
3. Read the log before reporting success. `scripts/eval/evaluate.py` writes simulator logs to `worker.log` in each asset pair's output folder.
4. Run `git status`. Remove stray files your run created, such as `ucode.elf`.

Cameras need a GPU even when physics runs on the CPU. If the default OVRTX renderer crashes, retry with `--camera_renderer isaac_rtx` where the script supports it. Report both results.

## Write simulator code

- Start SimScale environments with `launch_app()` from `simscale/envs/launcher.py`.
- Import `pxr`, `omni`, `simscale.envs.tasks`, and `simscale.envs.mimic` only after Isaac Sim starts.
- Save outputs and report failures before calling `env.close()`, which may end the process.
- Close environments before the simulator. On failure, call `close(exit_code=1)` on the session or app. Fast shutdown can mask errors.

## Test simulator changes

Never import Isaac Sim in the `unittest` process. If only a simulator run can test a change:

1. Before the change, run the README command for each affected stage. Use the fewest episodes that exercise the change. For a bug fix, confirm that the run shows the bug.
2. After the change, repeat each run with the same inputs, settings, and seed in a new output folder.
3. Compare the results. For rendering changes, inspect frames from every affected camera.
4. In the PR, list the commands, GPU model, driver version, and Isaac Sim version. Explain every difference.

Without a usable GPU, skip these runs and report why.
