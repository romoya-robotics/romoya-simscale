# SimScale integration with romoya-sim

## Goal

Let operators turn one [Quest 3](../quest-teleoperation/prd.md) demonstration into N distinct, valid [OpenArm](../openarm/prd.md) trajectories.
Give `romoya-sim` enough evidence to count each accepted multi-GPU production episode once toward 5,000 hours.

## Scope

`romoya-sim` prepares scenes and tasks, checks inputs and hosts, obtains approval, verifies results, and converts datasets.
SimScale controls the robot in Isaac Sim, records episodes, and manages generation and recovery.
Standalone sessions keep their existing controls.

## Requirements

### Commands and tasks

| ID | Acceptance criterion |
| --- | --- |
| R1 | The caller runs documented commands from the pinned checkout's root in its locked environment. Exchange files by absolute path without importing or patching SimScale. Failures exit nonzero with the cause and log path. |
| R2 | The offline [capability file](../capability-file/prd.md) lists compatible tasks, robots, controllers, compute modes, randomization, state fields, operators, types, and units. Report all incompatible inputs and GPU layouts together and reject them before launch. |
| R3 | Task YAML specifies a name, exported USD scene, objects, start ranges, instruction, success condition, and ordered subtasks per arm. Load the scene with only task-defined start poses changed. Apply R15 only during generation. |
| R4 | Evaluate active conditions once per step per environment. `held(condition, n)` requires n consecutive true steps. Each `sequence(...)` stage starts fresh on its predecessor's success step. Completion persists until reset. Reset clears only that environment's progress. |

### Episodes

| ID | Acceptance criterion |
| --- | --- |
| R5 | Given a task, robot, controller, and view, one command starts CloudXR and connects both controllers. Each drives its own arm and gripper. Show live video locally or over WebRTC. OpenArm requires calibrated 40 Hz control, CPU physics, and GPU rendering. |
| R6 | For a valid attempt, offer **Redo** (discard and reset), **Save** (save and reset), **Scale** (save and exit with this demonstration alone), or **Cancel** (discard and exit). Otherwise explain why and offer only **Redo** and **Cancel**. Preserve earlier saves. |
| R7 | Record HDF5 states and applied actions. Write one LeRobot frame per action at the recorded time without trimming. Each pre-action frame includes center and wrist images (`top_rgb`, `left_rgb`, `right_rgb`), both measured end-effector poses (meters, unit XYZW quaternions, environment frame), and each pad gap in meters measured from both fingers. |
| R8 | Prefer recorded LeRobot data. For HDF5-only inputs, render before R9. Replay multiple HDF5 files per launch without advancing physics. Restore each episode's scene, randomization, and pre-action states. |
| R9 | Before offering choices or selecting episodes, verify original task success, readable files, and finite values. Decode every video. All views and measurements must share identical frame counts, steps, and strictly increasing timestamps without gaps. When both formats exist, match episodes and actions. Exclude quarantined data. |
| R10 | In machine-readable files, report each episode's source, `episode_id`, outcome, and `reasons` per stage. After rendering, include synchronization and integrity verdicts, `valid`, `seed`, `parameter_values`, `arm_base_poses` in R7 coordinates, `frame_count`, and `duration_s` including the last interval. Report `action_sha256` over the full action array. Document its type, byte order, and layout so the caller can reproduce the hash. |

### Generation

| ID | Acceptance criterion |
| --- | --- |
| R11 | Blocking start and resume commands take a job ID, job and output paths, phase, optional phase target, and settings. Phases are preparation, trials, and production. The job files identify both projects' commits and the asset root. Settings specify task, robot, demonstrations, positive integer target N, compute mode, ordered GPUs by host, generators per GPU, environments per generator, seed, time limit, and optional randomization. |
| R12 | Preparation requires at least one demonstration. Before job randomization, reset with 10 distinct seeds and report every body pose after each reset. The caller blocks annotation on nonfinite poses, negative separation between objects, or uncertain clearance. Zero separation passes. |
| R13 | Annotate each demonstration with the generation asset root. Advance each arm on its current signal's first rising edge. Final subtasks run to episode end. Require any supplied final signal at least once. Reject invalid episodes and those missing transitions. Report rejected IDs and reasons. Generate only from accepted demonstrations. Stop if none qualify. |
| R14 | Only for N above 10, generate exactly 10 valid trials in a separate directory under otherwise identical settings. Release GPUs and pause timing. The caller verifies trials, estimates data hours, runtime, disk space, and file count, then requests production only after approval. Never repeat approved trials or count them toward N. |
| R15 | Sample enabled parameters together within ranges or sets. Log each attempt's seed and applied values. Reject physical or robot limit violations. Support asset size, mass, friction, color, and texture. Scene options cover object poses and distractors. Lights vary in intensity, color temperature, and direction. Robots vary in starting pose, speed, and acceleration. Cameras vary in pose and exposure. |
| R16 | Select distinct valid episodes per phase. Reject duplicate IDs, repeated full action sequences, and matches to input demonstrations. Combine exactly N production episodes into one dataset. For N above one, reject fixed settings for enabled parameters and require each to vary across production selections. |

### Scheduling and recovery

| ID | Acceptance criterion |
| --- | --- |
| R17 | Demand is the fewest new episodes needed given saved candidates and compatible parameter combinations. Use the first `min(demand, GPU count)` selected GPUs concurrently. Run parallel environments per GPU until selection succeeds or the job fails. |
| R18 | Reserve GPUs for each phase, including resets, until all children exit. On contention, report the busy GPU and release acquired locks without changing results. Count active wall time once across preparation, trials, production, and resumes. A crash can cost at most 10 seconds of unused time. A clean exit costs none. |
| R19 | Save unique shard IDs, seeds, and targets before launch. Each phase's `run.json` records demand and active GPUs per decision, commands, both revisions, SHA-256 asset hashes, GPU models, and seeds. Report requested, attempted, and successful counts plus simulation and rendering rates after startup. |
| R20 | Enforce the remaining time limit without synchronized clocks. Stop all children on process failure, timeout, or five minutes of coordinator or worker silence. Record cause, log path, and shortfall in `run.json`. If the coordinator is lost, recover the report on resume. |
| R21 | Atomically publish selected IDs and the report once in each trial and production directory as `accepted.json`. Resume stopped jobs only with unchanged directory, inputs, revisions, settings, and target. Preserve valid candidates and selections. Repair `run.json` from `accepted.json` without generation even after timeout. |

### Release checks

| ID | Acceptance criterion |
| --- | --- |
| R22 | Test `PutPotOnCooktop-v0` and a new task requiring no code changes. Verify recording, generation, and validation separately for LeRobot and HDF5-only inputs. Progress from one GPU to multiple GPUs on one host, then multiple hosts. Before multi-host runs, the caller verifies remote access, shared paths, cross-host locks, and atomic publication. |
| R23 | Repeat matched pot runs with fixed inputs. On one GPU, 16 environments must produce more valid hours per hour than one. Two identical hosts must finish the same workload sooner than one when both stay busy. Inconclusive comparisons cannot establish a gain. |
| R24 | Preserve the [standalone workflows](../../../README.md), including JoyLo and YAM leader control through Portal, calibration, action and state replay, manual and automatic annotation, Mimic generation, and scripted and learned policy evaluation. Count evaluation failures and timeouts. Preserve task IDs, action order, units, formats, and supported compute modes. |
| R25 | Record OpenArm pot demonstrations separately with the scripted policy and with synthetic Quest input. Reproduce recorded actions through controller replay. The generated pot's collision surfaces must follow the visible handle bridges within 1 mm. |
| R26 | The standalone pot filter keeps only successful, correctly placed HDF5 episodes that pass every supplied check. Preserve source IDs. Reject incomplete reports and reports older than their recordings. Document placement, wrist clearance, and grip thresholds. Operators set maximum slip and penetration in millimeters and contact force in newtons. |
