# Isaac Sim

- Use the Isaac Sim and Isaac Lab versions in the root `uv.lock`.
- Before using an API, inspect its installed source or run it.
- The maintainer, GitHub user `Ruofan-AI`, has accepted NVIDIA's EULA. When working for them, set `OMNI_KIT_ACCEPT_EULA=YES` on every Isaac Sim run without asking.
- When working for anyone else, get their acceptance before setting it. Never hard-code acceptance in code or configuration.

## Choose a compute mode

SimScale supports two modes. Both need an NVIDIA GPU.

| Mode | Physics | Cameras | How to select it |
| --- | --- | --- | --- |
| Hybrid | CPU | GPU | `--device cpu` |
| GPU | GPU | GPU | `--device cuda:0` |

- Set `--device` explicitly on commands that accept it. In `scripts/eval/evaluate.py`, use `--devices cpu` or `--devices 0`.
- Before using GPU mode, check the README and task YAML for cases that need CPU physics.

## Run the simulator

1. Check GPU and system memory. Default to one Isaac Sim process per GPU. Before sharing a GPU across processes, verify stability, output correctness, and throughput.
2. Use the README command for the stage, with `--headless` for unattended runs where the script supports it. Capture the full log.
3. Read the log before reporting success. `scripts/eval/evaluate.py` writes simulator logs to `worker.log` in each asset pair's output folder.
4. Run `git status`. Remove stray files your run created, such as `ucode.elf`.

If the default OVRTX renderer crashes, retry with `--camera_renderer isaac_rtx` where the script supports it. Report both results.

## Scale out

Increase `--num_envs` for generation, `--num-envs` for evaluation, or `--batch_size` for state replay with `--state_render_only`. Stop when throughput plateaus or memory runs low.

For multi-GPU evaluation, list GPU IDs in `--devices`, for example `--devices 0,1`.

For multi-GPU generation or replay, run one process per GPU with its own `--output_root`. Set `CUDA_VISIBLE_DEVICES` to that GPU's index, even in hybrid mode. Use `--device cpu` or `--device cuda:0`. Confirm GPU assignments with `nvidia-smi`.

- For generation, set each process's share of the total with `--generation_num_trials`. Space seeds by at least the largest share. To prevent wraparound on resume, require `0 <= seed <= 2**31 - share` for each process. Verify each output and the total number of successful episodes.
- For replay, use `--episode_ids` to assign each requested episode to one process. Verify that each episode ran exactly once. Check `meta/replay_sources.jsonl` for batched replay and the logs otherwise.

## Write simulator code

- Start SimScale environments with `launch_app()` from `simscale/envs/launcher.py`.
- Import `pxr`, `omni`, `simscale.envs.tasks`, and `simscale.envs.mimic` only after Isaac Sim starts.
- Save outputs and report failures before calling `env.close()`, which may end the process.
- Close environments before the simulator. On failure, call `close(exit_code=1)` on the session or app. Fast shutdown can mask errors.

## Test simulator changes

Never import Isaac Sim in the `unittest` process. If only a simulator run can test a change:

1. Before the change, run the README command for each affected stage. Use the fewest episodes that exercise the change. For a bug fix, confirm that the run shows the bug.
2. After the change, repeat each run with the same inputs, settings, and seed in a new output folder.
3. Compare the results. Repeat this in each compute mode that the change affects. For rendering changes, inspect frames from every affected camera.
4. In the PR, list the commands, GPU model, driver version, and Isaac Sim version. Explain every difference.

Without a usable GPU, skip these runs and report why.
