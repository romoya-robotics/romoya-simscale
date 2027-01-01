# SimScale pipeline integration

## Goal

A success count alone cannot tell operators which trajectories are valid and unique.
Let operators turn one [Quest 3](../quest-teleoperation/prd.md) demonstration into N distinct, valid [OpenArm](../openarm/prd.md) trajectories.
Give the caller enough evidence to count each accepted multi-GPU production episode once toward 5,000 hours.

## Scope

The caller prepares scenes and tasks, checks inputs and hosts, obtains approval, verifies results, and converts published datasets.
SimScale controls the robot in Isaac Sim, records episodes, and manages generation and recovery.
R1 through R23 cover integrated sessions. R24 through R26 preserve standalone workflows. R27 requires full reference coverage. R28 governs rollout.

## Requirements

### Commands and tasks

| ID | Acceptance criterion |
| --- | --- |
| R1 | The caller pins a public SimScale commit by its full hash. It runs documented commands from that checkout's root in its locked environment. Exchange files by absolute path without importing or patching SimScale. Command failures exit nonzero with the cause and log path. |
| R2 | The offline [capability file](../capability-file/prd.md) for the commit in R1 lists compatible tasks, robots, controllers, compute modes, randomization, state fields, condition operators, types, and units. List supported GPU layouts across hosts (R28). For sharing (R18), list verified combinations of GPU model, compute mode, generators per GPU, and environments per generator. The caller reports all incompatible inputs and GPU layouts together and rejects them before launch. |
| R3 | Task YAML specifies a name, exported USD scene, objects, start ranges, instruction, success condition, and ordered subtasks per arm. Load the scene with only task-defined start poses changed. Apply R15 only during generation. |
| R4 | Evaluate active conditions once per step per environment. `held(condition, n)` requires n consecutive true steps for positive integer n. Each `sequence(...)` stage starts fresh on its predecessor's success step. Completion persists until reset. Reset clears only that environment's progress. |

### Episodes

| ID | Acceptance criterion |
| --- | --- |
| R5 | Given a task, robot, controller, and view, one command starts CloudXR and connects both controllers. Each drives its own arm and gripper. Show live video locally or over WebRTC. OpenArm requires calibrated 40 Hz control, CPU physics, and GPU rendering. |
| R6 | For a valid attempt, offer **Redo** (discard and reset), **Save** (save and reset), **Scale** (save and exit with this demonstration alone), or **Cancel** (discard and exit). Otherwise explain why and offer only **Redo** and **Cancel**. Preserve earlier saves. |
| R7 | Record HDF5 states and applied actions. Write one LeRobot frame per action at the recorded time without trimming. Each pre-action frame includes center and wrist images (`top_rgb`, `left_rgb`, `right_rgb`), both measured end-effector poses (meters, unit XYZW quaternions, environment frame), and each pad gap in meters measured from both fingers. |
| R8 | Prefer recorded LeRobot data. For HDF5-only inputs, render before R9. Replay multiple HDF5 files per launch without advancing physics. Restore each episode's scene, randomization, and pre-action states. |
| R9 | Before offering choices or selecting episodes, verify original task success, readable files, and finite values. Decode every video. All views and measurements must share identical frame counts, steps, and strictly increasing timestamps without gaps. When both formats exist, match episodes and actions. Exclude quarantined data. |
| R10 | In machine-readable files, report each episode's source, `episode_id`, outcome, and `reasons` per stage. After rendering, include synchronization and integrity verdicts, `valid`, `seed`, `parameter_values`, `arm_base_poses` in R7 coordinates, `frame_count`, and `duration_s` including the last interval. Report `action_sha256` over the full action array. Document the array type, byte order, and layout. Only rejected episodes may mark fields such as the hash unavailable. Always report the source, outcome, and reason for each missing value. |

### Generation

| ID | Acceptance criterion |
| --- | --- |
| R11 | Blocking start and resume commands take a job ID, job and output paths, settings, phase, and either a preparation operation or a phase target for trials and production. Preparation must omit the phase target. Trials require 10 and production requires N. SimScale rejects mismatches and unsupported layouts before simulator startup. Job files record the asset root and commit IDs for the caller and SimScale. Settings specify task, robot, demonstrations, positive integer target N, compute mode, ordered GPUs by host, generators per GPU, environments per generator, seed, time limit in hours, and optional randomization. |
| R12 | Preparation requires at least one demonstration and uses the first selected GPU. Call `start` with phase `prepare` and operation `reset`. Before job randomization, reset with 10 distinct seeds and return every body pose per reset. The caller blocks annotation if any pose is nonfinite or if any pair of collision shapes on different objects has negative or indeterminate separation. Include the robot and fixed scene geometry in these cross-object checks. Zero separation passes. |
| R13 | Only after all resets pass, the caller sends a separate request for the same job with `start`, phase `prepare`, and operation `annotate`. Annotate with the generation asset root. Advance each arm on its current signal's first rising edge. Final subtasks run to episode end. Require any supplied final signal at least once. Reject invalid episodes and those missing transitions. Report rejected IDs and reasons. Generate only from accepted demonstrations. Stop if none qualify. |
| R14 | Only for N above 10, select exactly 10 valid trials in a separate directory under otherwise identical settings. Release GPUs and pause timing. The caller verifies trials, estimates data hours, runtime, disk space, and file count, then requests production only after approval. Never rerun approved trials or count them toward N. |
| R15 | Sample enabled parameters together within ranges or sets. Log each attempt's seed and applied values. Reject physical or robot limit violations. Support asset size, mass, friction, color, and texture. Scene options cover object poses and distractors. Lights vary in intensity, color temperature, and direction. Robots vary in starting pose, speed, and acceleration. Cameras vary in pose and exposure. |
| R16 | Select distinct valid episodes per phase. Reject duplicate IDs, repeated full action sequences, and matches to input demonstrations. In production also reject action matches to selected trials. SimScale publishes one dataset with exactly N complete production episodes in both HDF5 and LeRobot. For N above one, reject fixed settings for enabled parameters and require each to vary across production selections. |

### Scheduling and recovery

| ID | Acceptance criterion |
| --- | --- |
| R17 | For trials and production, demand is the fewest new episodes needed with saved candidates to meet the phase target and R16. Assume unique actions and compatible parameter combinations under R2 and R15. Use the first `min(demand, GPU count)` selected GPUs concurrently. Run the requested generators per active GPU concurrently. Use the configured number of environments per generator, in parallel when more than one. Continue until selection succeeds or the job fails. |
| R18 | Reserve GPUs for each phase, including resets, until all workers and children exit. Default to one generator per GPU. For caller jobs, SimScale rejects sharing unless it verifies an exact match in R2 and passing results for that combination on each target host. Maintainers test sharing separately and document memory use, stability (no crashes or stalls), valid R16 output, and positive throughput in valid hours per hour. On contention, report the busy GPU and release acquired locks without changing results. Count active wall time once across preparation, trials, production, and resumes. A crash can cost at most 10 seconds of unused time. A clean exit costs none. |
| R19 | Before launching a trial or production shard, record its unique assignment ID, seed, and target. Each phase's `run.json` records active GPUs by host and index, commands, both commit IDs from R11, SHA-256 asset hashes, GPU models, and seeds. For trials and production, log demand and active GPUs per decision, requested, attempted, and successful counts, and simulation and rendering rates after startup. For the 5,000-hour target, a job must have at least two distinct GPUs active during production, including resumes. Only accepted OpenArm production episodes qualify. Across exports, the caller counts `duration_s` once per `action_sha256`, using the lexicographically first eligible episode ID. |
| R20 | Enforce the remaining time limit without synchronized clocks. Stop all children on process failure, timeout, or five minutes of silence from the job coordinator or any active worker in any phase. Record cause, log path, and any selection shortfall in `run.json`. If the coordinator is lost, recover the report (`run.json`) on resume. |
| R21 | For trials, verify the selected episodes. For production, verify both formats of the published R16 dataset. Only then atomically publish the selected IDs and complete R19 run report once as `accepted.json` in the corresponding phase directory. Resume stopped jobs only with unchanged directory, inputs, commit IDs, settings, and target. Preserve valid candidates and selections. Repair `run.json` from `accepted.json` without generation even after timeout. |

### Release checks

| ID | Acceptance criterion |
| --- | --- |
| R22 | Test `PutPotOnCooktop-v0` and a new task requiring no code changes. For each, record one successful Quest 3 demonstration on OpenArm in hybrid mode (R5). Run generation separately with LeRobot and HDF5-only inputs. Interrupt and resume each run. Verify that both formats contain exactly the same N selected production episodes with matching actions. Use N above 10 with randomization enabled and initial production demand at least equal to the GPU count. Verify trials, approval, variation, and concurrent use of all selected GPUs at the requested generator and environment counts. Before multi-host runs, the caller verifies remote access, shared paths, cross-host locks, and atomic publication. |
| R23 | Run each pot comparison twice with identical inputs, seed, and settings except the variable under test. Both pairs must show a strict gain. On one GPU, 16 environments must produce more valid hours per hour than one. Two identical hosts must finish the same workload sooner than one when both stay busy. Inconclusive results fail. |
| R24 | Preserve standalone controls and both compute modes for supported combinations. Keep the [standalone workflows](../../../README.md), including JoyLo and YAM leader control through Portal, calibration, action and state replay, manual and automatic annotation, Mimic generation, and scripted and learned policy evaluation. Count evaluation failures and timeouts. Preserve task IDs, asset and camera names, action order, units, and HDF5 and LeRobot formats. |
| R25 | Record successful OpenArm pot demonstrations separately with the scripted policy and synthetic Quest input. Controller replay of the Quest recording must match every action bit for bit on the same computer and software. The generated pot's collision surfaces must follow the visible handle bridges within 1 mm. |
| R26 | The standalone pot filter keeps only successful, correctly placed HDF5 episodes that pass every supplied check. Preserve source IDs. Require a placement report. Each report must give its check's required verdicts for every input episode. Reject reports older than any input recording. Document placement, wrist clearance, and grip thresholds. Operators set maximum slip and penetration in millimeters and maximum contact force in newtons. |
| R27 | Implement all functionality of the SimScale reference revision pinned by the maintainer. Keep the commit ID and coverage records private. Map every tracked module, script, configuration, asset, and test to a local counterpart and passing regression evidence. Reuse verified equivalents. Every workflow must run without the reference checkout or private dependencies. Follow OpenArm R12 and R13 for distribution. |
| R28 | Implement and verify generation in three stages. First use one GPU, then multiple GPUs on one host, then multiple hosts with multiple GPUs per host. Keep the same commands, job and report formats across stages. Before starting the next stage or releasing, verify the current layout and each earlier layout. Each must pass every applicable requirement in R1 through R26, including recovery and R22. For each layout, require passing regression tests for all reference workflows available on that layout in R27's revision. Require R23's environment gain in stage one and host gain in stage three. Stage two has no speed threshold. Complete R27 before release. |
