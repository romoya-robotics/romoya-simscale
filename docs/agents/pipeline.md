# Simulation and data pipeline

The [README](../../README.md) documents commands, settings, and formats. Update it in the same PR when they change.

## Preserve existing behavior

- Preserve task IDs, asset and camera names, action order, units, and the HDF5 and LeRobot formats. Recorded data and trained policies depend on them.
- A change for one robot or task must not alter others. Verify this for shared code.
- Keep both [compute modes](isaac-sim.md#choose-a-compute-mode) working. If a feature cannot support one, raise a clear error and document it in the README.
- Never special-case a named robot, task, or asset in shared code.

## Change settings, tasks, and robots

- Put shared defaults in `simscale/configs/defaults.yaml`, task settings in `simscale/configs/tasks/`, and robot calibration in `simscale/configs/robot/`. Do not repeat these values in Python.
- Add new shared settings to `simscale/configs/schema.py` first.
- Check quaternion order. Robot and task YAML use WXYZ. Isaac Lab uses XYZW.
- To add a task or robot, follow the README's [task](../../README.md#72-defining-a-new-task) or [robot](../../README.md#73-adding-a-new-embodiment-robot) guide.

## Prepare assets

- Import only USD files that use meters and Z up. Never guess the units or axes of a file.
- Keep each asset and its dependencies in one instance folder. Name the main USD file after that folder.
- After changing an asset's geometry, run `scripts/precompute_asset_sizes.py` to update `asset_size.json`.

## Produce data

- Give each new run its own folder. Use the [temporary workspace](../../AGENTS.md#protect-the-workspace) for local prototyping, validation, and testing. For other runs, including CI and production, use `recorded_data/` or a folder outside the repo.
- Give every `scripts/launch_follower.py` run a new `--data_output_filename`. Reusing a name in the same folder erases the earlier recording.
- Set `--output-root` for `scripts/eval/evaluate.py`. Its default and the README examples write to `results/`.
- Change files in `results/` or `media/` only when the task requires it. They are published examples.
- Set `--seed` on every script that accepts it.
- Before generating more than 10 trajectories, generate and verify 10 with otherwise identical settings. Report the estimated runtime and disk space for the full run. Wait for user approval.
- Resume only stopped runs. Use the same folder, settings, and total target.
- With domain randomization enabled, check the log's `Appearance stages` line and any later warnings to confirm what is active.

## Verify data

- For generated data, require the requested number of complete, successful episodes in every output format. Exclude `_resume_quarantine` in HDF5 files and `.resume_quarantine/` in LeRobot datasets.
- For LeRobot datasets, decode every camera video. Check that its frame count matches the episode's `length` in `meta/episodes.jsonl`.
- For evaluation, count every episode, including failures.
