# Isaac Sim

- Use the Isaac Sim and Isaac Lab versions in the root `uv.lock`.
- Before using an API, inspect its installed source or run it.
- The maintainer, GitHub user `Ruofan-AI`, has accepted NVIDIA's EULA. When working for them, set `OMNI_KIT_ACCEPT_EULA=YES` on every Isaac Sim run without asking.
- When working for anyone else, get their acceptance before setting it. Never hard-code acceptance in code or configuration.

## Choose a compute mode

SimScale supports three modes:

| Mode | Physics | Cameras | How to select it |
| --- | --- | --- | --- |
| CPU | CPU | Off | `--device cpu` without camera output |
| Hybrid | CPU | GPU | `--device cpu` with camera output |
| GPU | GPU | GPU | `--device cuda:0` with camera output |

- Set the device on every run, because defaults differ by stage and task. In `scripts/eval/evaluate.py`, use `--devices cpu` or `--devices 0`.
- CPU mode cannot produce images. Save the simulator states, then render them on a GPU with state replay.
- CPU mode currently fails on machines without an NVIDIA GPU, because Isaac Lab allocates CUDA pinned memory at startup. Do not report GPU-free support until a run passes on such a machine.
- Before using GPU physics, check the README and task YAML for cases that need CPU physics.

## Run the simulator

1. Check GPU and system memory. By default, run only one process that uses GPU physics or cameras on each GPU. Before sharing a GPU between such processes, verify stability, output correctness, and throughput.
2. Use the README command for the stage, with `--headless` for unattended runs where the script supports it. Capture the full log.
3. Read the log before reporting success. `scripts/eval/evaluate.py` writes simulator logs to `worker.log` in each asset pair's output folder.
4. Run `git status`. Remove stray files your run created, such as `ucode.elf`.

If the default OVRTX renderer crashes, retry with `--camera_renderer isaac_rtx` where the script supports it. Report both results.

## Scale out

- Simulate many trajectories in one process. Use `--num_envs` for generation, `--num-envs` for evaluation, and `--batch_size` for state replay with `--state_render_only`. Raise the number until throughput stops improving or memory runs low.
- For evaluation on several GPUs, list them in `--devices`, such as `--devices 0,1`.
- For generation or replay on several GPUs, start one process per GPU. Set `CUDA_VISIBLE_DEVICES` to that GPU's index, even in hybrid mode. Keep `--device` at `cpu` or `cuda:0`. Use `nvidia-smi` to confirm that each process uses only its own GPU.
- In CPU mode, you may run several processes on one machine. Watch CPU load and memory.
- Give each process its own output folder. Space generation seeds by at least the trajectory target of one process, because resuming adds the finished episode count to the seed.
- Verify each output separately. Then add up the valid episodes.

## Write simulator code

- Start SimScale environments with `launch_app()` from `simscale/envs/launcher.py`.
- Import `pxr`, `omni`, `simscale.envs.tasks`, and `simscale.envs.mimic` only after Isaac Sim starts.
- Save outputs and report failures before calling `env.close()`, which may end the process.
- Close environments before the simulator. On failure, call `close(exit_code=1)` on the session or app. Fast shutdown can mask errors.

## Test simulator changes

Never import Isaac Sim in the `unittest` process. If only a simulator run can test a change:

1. Before the change, run the README command for each affected stage. Use the fewest episodes that exercise the change. For a bug fix, confirm that the run shows the bug.
2. After the change, repeat each run with the same inputs, settings, and seed in a new output folder.
3. Compare the results. Repeat this in every compute mode that the change affects. For rendering changes, inspect frames from every affected camera.
4. In the PR, list the commands, GPU model, driver version, and Isaac Sim version. Explain every difference.

Without a usable GPU, skip the runs that need one and report why.
