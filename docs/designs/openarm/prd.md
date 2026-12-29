# OpenArm robot

## Goal

SimScale users can simulate only the YAM robot. Teams that own a bimanual OpenArm cannot generate data or evaluate policies for it.

Users select OpenArm on the command line. Existing YAM commands, recordings, and policies must keep working under the validation rules below. New robot metadata must preserve all existing fields.

To resume generation, keep any known target unchanged. For a verified legacy run with no recorded target, follow the exception in Resuming generation for R15. For either robot, preserve the original files and start a separate run if a known target changes, trimming removes every frame, or the run cannot otherwise be verified.

## Scope

OpenArm must support recording, replay, annotation, trajectory generation, and policy evaluation for all existing and future compatible tasks. The three existing tasks are listed below.

- `PutPotOnCooktop-v0`
- `HangMugOnTree-v0`
- `PutChargerInDrawer-v0`

A compatible task uses the shared robot interface and runs with CPU physics. Its task package supplies the scripted demonstration for recording. For annotation and generation, it also provides a Mimic variant with subtask signals for both arms. Adding a compatible task must require no changes to the shared pipeline or the OpenArm implementation.

OpenArm uses scripted demonstrations for all three tasks. JoyLo and the YAM leader arm cannot drive OpenArm. The [Quest 3 requirements](https://github.com/romoya-robotics/romoya-simscale/blob/13ac1546976b82267e904a1db097edf8373be89f/docs/designs/quest-teleoperation/prd.md#scope) cover operator control and limit OpenArm annotation and generation from Quest recordings to the pot task.

The maintainer's private OpenArm port of SimScale at commit `155c905` is the reference for robot behavior. The reference motor model requires CPU physics. The design records the full commit ID for `155c905` and the maintainer's approval of the specific reference run and settings snapshot used for R5 and R6.

This release adds no new tasks. OpenArm hardware control, GPU physics for OpenArm, and changes to YAM calibration are out of scope.

## Requirements

For every rejection below, identify the invalid or missing value and state what the user must supply instead.

Tasks use a shared robot interface. Each robot defines its own configuration, kinematics, controllers, and joint layout. Task code defines the objects, subtasks, and success conditions.

OpenArm actions and policy observations use the same joint order. Each arm contributes seven joint angles in radians followed by one finger's travel in meters. The left arm comes first. A finger position of 0 means closed. Larger values mean a wider opening. The design names the seven joints in order and the measured finger for each arm. Check actions, observations, and dataset labels against this list. For independent checks, look up each joint by name without using the recorder's or policy's index mapping.

Actions and policy joint states each have 16 values for OpenArm or 14 for YAM. This count excludes the full simulator state used to restore a scene.

| ID | Acceptance criterion |
| --- | --- |
| R1 | With `--robot openarm`, scripted recording, replay, annotation, generation, and evaluation use OpenArm for the selected compatible task. If `--robot` is absent, use the recording's robot or default to YAM when no recording names one. If the task has no script for the selected robot, reject scripted recording before startup. Name the task, requested robot, and supported robots. For JoyLo and the YAM leader, `scripts/launch_follower.py` must reject OpenArm before simulator startup and direct users to scripted recording. |
| R2 | Every new HDF5 recording and LeRobot dataset identifies its robot. Replay, annotation, and generation preserve the resolved name in their outputs. The design specifies where each format stores the name. |
| R3 | Before simulator startup, reject an unknown robot, a conflict between `--robot` and the recording, or a recording whose action or policy state size disagrees with its robot. Treat an unnamed recording as YAM. Report the invalid value and the expected values. |
| R4 | The robot configuration specifies whether tasks must declare supported sets of object instances. OpenArm requires a declaration for each compatible task. The task and its Mimic variant share the declaration. YAM keeps its existing selection rules. Reject unsupported sets before simulator startup or any output changes. Name the task, the rejected set, and the supported choices. Before testing each existing task, list the supported sets and 20 distinct seeds in the design. Test every listed set with all 20 seeds. Never replace a failing seed. At each reset, OpenArm must have no contact with the table or any task object. |
| R5 | Use an approved run captured on the reference port at `155c905`. Before testing, match the run's full commit ID and settings to those listed in the design. Replay its actions from the same start state. In the contact-free reference run, move each joint and finger through at least ten times its error limit. Use distinct trajectories for independently controlled joints and grippers. Hold the final pose for 10 seconds. At every control step, the error from the reference is at most 0.01 rad per arm joint, 1 mm per finger position, and 2 mm in Euclidean distance per end effector. |
| R6 | Verify the snapshot's full commit ID against the design. Compare the robot position, home pose, finger range, camera poses and lenses, contact settings, and the three existing tasks' OpenArm settings with an approved snapshot of the reference. Check for exact agreement in the reference units and coordinate conventions before conversion. The design lists the settings, conversions, and target precision. Converted values must match the reference converted to that precision. |
| R7 | In an OpenArm LeRobot dataset, `action` and `observation.state` each have 16 named values in the order above. In `meta/modality.json`, `original_key` is `action` for action groups and `observation.state` for state groups. Both fields use the same zero-based Python slices for the left arm `[0:7]`, left gripper `[7:8]`, right arm `[8:15]`, and right gripper `[15:16]`. In `meta/metadata.json`, each group's `shape` and ordered `joint_names` match its slice of the field in `meta/info.json`. The dataset includes the videos `observation.images.top_rgb`, `observation.images.left_rgb`, and `observation.images.right_rgb`. Its frame rate is 40 frames per second, the OpenArm control rate. Reject any other requested rate before writing an OpenArm export. Report the requested rate and the required 40 frames per second. |
| R8 | For every reset in R4, both fingers of each gripper must appear in its wrist image. The top image must show both grippers and every task object. The design specifies the minimum visible area per item at the test resolution before testing. |
| R9 | For each existing task, record and annotate a successful scripted OpenArm demonstration. At each recorded step, the saved action must exactly match an independent copy of the 16 values sent to the action manager, in the stored data type. Generate 10 successful episodes from that demonstration. HDF5 and LeRobot must contain exactly those 10 episodes in the same order. Apply the annotation and generation checks and the dataset checks below. |
| R10 | For each existing task, evaluate an OpenArm policy with 16 state and 16 action values. Test a success, a failure before timeout, and a timeout without success. For a valid policy, count and report each requested episode exactly once. Count both unsuccessful outcomes as failures. Verify each reported `q_score` against the task's scoring rule at episode end. Reject any state or action width mismatch, including 14 values on OpenArm or 16 on YAM. Report the robot, field, expected width, and actual width. Check declared widths before startup, states before inference, and actions before applying them. On mismatch, abort evaluation. Publish neither a result for that asset selection nor a new run summary. Apply the evaluation resume checks below. |
| R11 | Without a device option, OpenArm uses CPU physics in every script. If the user asks for GPU physics, reject the requested device or list before simulator startup. Explain that OpenArm needs CPU physics. Show the supplied value and the CPU option for that script. In evaluation, accept `--devices cpu` and reject GPU IDs, including lists. Use GPU rendering with CPU physics for the camera checks in R8. The README states this limit. |
| R12 | Users can obtain all required OpenArm files without private access. Before starting an OpenArm simulation, reject missing files or unexpected versions. List each file, its expected version, and the version found or its absence. Explain how to obtain the required version. YAM runs must work without OpenArm files. |
| R13 | Before publishing each OpenArm file, verify that the release manifest records the rights holder's approval for that file and version. This covers the model, meshes, calibration, code, and reference data in the repo and its downloads. State the license of each third-party file. |
| R14 | YAM keeps its task IDs, action order, units, existing recorded fields, frame rate, and settings. Apply the YAM regression checks below to all three existing tasks. Test action replay and evaluation with both CPU and GPU physics. Apply the evaluation resume checks to baseline and new YAM runs. |
| R15 | Before resuming replay or generation, verify the task ID and robot. Validate the width of every saved action and policy joint state in HDF5 and LeRobot. Treat an unnamed output as YAM only after verifying that it is a legacy output. Reject new outputs with missing robot metadata. For replay, verify the source recording and ordered episode selection, even when the saved actions match. If any check fails, report the output and the expected and actual values. Stop before starting the simulator or changing any output, even for a finished run. Preserve completed episodes and add only missing ones. In paired generation, an episode counts as complete only when both formats pass validation. Apply the R15 checks for settings, replay, generation, and robot mismatches below. |
| R16 | Replay each successful R9 demonstration without frame trimming. State replay exports one LeRobot frame per action with the recorded action, joint values, and corresponding pre-action images. Action replay restores the start state once and applies all actions in order. With the original settings, assets, and seed, it must reproduce task success. Report the actual outcome, including any failure. Both modes leave the recording unchanged. Apply the dataset checks to every LeRobot export. |
| R17 | Run all five OpenArm workflows for both tests below. Use new IDs for each task and its Mimic variant. Keep the shared pipeline and the OpenArm implementation unchanged. |

### Object selection for R4

For each existing task and both R17 tasks, test a supported set and an unsupported combination of valid object instances in all five workflows. If every available combination is supported, exclude one in a test configuration. For workflows that read a recording, change only the object selection in a test copy. Include an evaluation request with both supported and unsupported sets. Reject the entire request before any worker starts or writes results. Use supported sets for R9, R10, and R16.

Remove the OpenArm declaration in a test copy. In all five workflows, reject OpenArm requests before startup or output changes. Name the task and missing declaration. Verify that supported YAM selections still work.

### Policy checks for R10 and R14

Use reproducible test policies for the specified evaluation outcomes. The design identifies each policy, its inputs, and its seeds. Use a policy that supports both robots for the robot mismatch tests on evaluation resume.

For each existing task in R10, include a test with distinct joint values on each side and different nonzero finger positions. Choose commands within the joint limits that do not trigger grasp protection. At each step, compare the state received by the policy with an independent reading of the pre-action joints. Compare the returned commands with the targets sent to the action manager. Check all 16 values in the specified order, in radians and meters, at the receiving precision. Test the state and action separately. On separate copies of each field, swap the arms, swap two distinct joint values within one arm, and rescale one finger value from meters to millimeters. The check must identify the field and step in each case.

### Extension check for R17

Run two tests. First, register a copy of an existing task and its Mimic variant using only registration and configuration changes. Then use a test-only task with different object roles, new subtask signals for both arms, and a different success condition. Keep its logic and scripted demonstration in the test fixture. Shared code must not branch on robot, task, or asset names.

For each test, record a successful OpenArm demonstration. Apply both R16 replay checks to it. Annotate it using that task's signals. Apply the R9 boundary checks to each arm, including the new signals. Generate one successful episode in HDF5 and LeRobot and apply the dataset checks below. Evaluate a policy on one success and one failure. Verify the task ID and object roles in every workflow, the Mimic ID for annotation and generation, and the outcomes under the selected success condition.

### Annotation and generation checks for R9

For each arm, compare the saved subtask boundaries with an independent record of the task events during annotation. The design defines each event, its prerequisites, and how to map its first qualifying step to a recorded frame. Reject a missing, extra, or mistimed boundary. Each required boundary must match its expected step exactly. On separate copies, remove a boundary, add an extra one, and shift one by one step while preserving the rising edge. Report the arm, signal, and expected and actual steps. Identify any missing or unexpected event.

For each of the 10 successes, verify that the initial object poses fall within the task's configured ranges. Compare poses in the same scene coordinates, without offsets between parallel environments. Require 10 distinct starting configurations, each different from the source. Before testing, the design sets position and rotation tolerances in meters and radians. Two configurations differ only if at least one object's position or orientation differs by more than its tolerance. Verify that repeating one successful starting configuration fails this check.

#### Generated episodes

For every generated episode, verify that the simulator reports success. Check the final simulator state against the task goal. The design lists the measured quantities, thresholds, and units for these checks.

- **Pot.** The pot rests on the cooktop in the final state. Both grippers have released it.
- **Mug.** After the handover, the mug hangs from the mug tree. Neither gripper holds it.
- **Charger.** The charger is inside a drawer. Neither gripper holds the charger. All drawers are closed.

### Dataset checks for R9 and R14 through R17

#### Runtime checks

Apply these checks to every fresh and resumed LeRobot export for both robots. If trimming leaves no frames, fail the export and identify the episode and both trim counts. On every resume attempt, report the same failure and leave the export unchanged. Explain how to restart with less trimming in a separate folder. Do not skip or replace the episode, count it toward the target, or mark the run complete.

Before reporting success, decode every camera video. For each episode, compare every video's frame count and the data table's row count with `length` in `meta/episodes.jsonl`. Require an exact match. A missing, unreadable, short, or overlong video fails the check.

For paired generation, match episodes by trial and order. The design specifies how to match trials in new and legacy datasets. Before recovery, verify all committed pairs under R15. If a pair cannot be verified, stop before changing either dataset. Before reporting success, verify the requested number of successful episodes in both formats.

After trimming, export exactly one LeRobot frame per retained step, in order. Each camera image and policy joint state must come from the same pre-action scene. Verify every exported action and joint state against the values below. Require the same order and units and exact equality after conversion to the LeRobot field's data type. The design specifies the step mapping and conversions.

- **State replay.** Use the source HDF5 action and recorded joint values. Render the restored scene.
- **Paired generation.** Use the action and pre-action joint values from the matching generated HDF5 step. Use images from that trial.
- **Action replay.** Request each source action in order. Export the command sent to the action manager after any grasp clamping, together with the live joint values and images from just before that step. Compare the export with that live run. Live motion can differ from the source recording.

#### Acceptance tests

For both robots, capture each pre-action joint state directly from the simulator and each command at the action manager after any clamping. Keep these readings independent of the recorder. Every recorded and generated HDF5 step must match them exactly in the stored data type, joint order, and units. For paired generation, check each retained LeRobot step against the independent readings using the conversions above.

Test a successful paired trial with a retained step where clamping changes a command. Verify that the original passes. In both formats, replace the applied command with the requested one at that step. On a separate copy, swap two distinct joint readings in both formats. Each check must reject the matching errors and identify the episode, step, and field.

Test fresh exports in all modes and resumed exports wherever resume is supported. Trim all frames from an episode and verify that the export fails. Repeat on a fresh copy with one frame left and verify that the export succeeds with that frame.

For action replay, independently capture requested commands, applied commands, and live pre-action joint states. Verify each request against the source action and each applied command against the configured clamp rule. Use a test fixture where clamping changes a command and a live joint differs from the recorded value at export precision. Verify the correct export passes. On separate copies, substitute the requested command for the clamped one and the source joint value for the live one. Reject both substitutions even if the physical difference is within the replay limits.

Test a paired export with nonzero trimming at both ends and distinct values for each arm. In LeRobot only, swap the arms in one action and, on a separate copy, in one state. Keep the column names and shapes unchanged. Each check must identify the episode, frame, and field that differs.

Test camera alignment on fresh exports and resumed exports after video recovery. Use a scene with distinguishable consecutive frames and independent step references for each camera. Shift one wrist video by one frame and duplicate the last frame to preserve its length. The check must identify the camera, episode, and first mismatched frame. The design specifies how to allow for video compression.

### YAM regression checks for R14

Before testing the OpenArm changes, record the baseline revision, test inputs, seeds, settings, and expected outcomes. Fix the physics mode, environment count, and execution order for each comparison. Use the same assets, hardware, and simulator versions for both revisions. Retain all results, including inconclusive runs.

#### Recording and datasets

For each of the three tasks, run the existing YAM recording, state replay, annotation, and generation workflows before and after the change. Use each physics mode already supported by the workflow. Use the same simulated input commands to record a demonstration and the same saved demonstration to test replay and annotation. Use the same annotated input to test generation.

Vary the commands on consecutive steps. Enable grasp protection. Across the recordings, verify that the clamp changes the command for each gripper at least once. At each step, independently copy the 14 values sent to the action manager after gripper clamping. Each new HDF5 recording must contain exactly one action per recorded step. Each saved action must exactly match the independent copy from the same step in the stored data type.

Check that new recordings and exports preserve the existing HDF5 and LeRobot fields, types, shapes, units, and frame rates. With frame trimming off, state replay exports one frame per action with the same recorded actions and joint values, paired with images of the pre-action state. Run baseline annotation twice with the same input and seed. If the subtask boundaries differ, the comparison is inconclusive. Otherwise, the updated annotation must match every boundary for each arm. Generation must produce the requested number of successful episodes in each selected format. Apply the dataset checks above.

#### Action replay

Establish repeatability on the unchanged baseline before comparing revisions. The design specifies the setup and run order for each task and physics mode. A control outside tolerance makes the comparison inconclusive even within physical limits. It cannot establish a regression.

Apply these physical limits at every step.

- 0.01 rad per arm joint, object orientation, or revolute object joint.
- 1 mm per finger.
- 2 mm per object position or prismatic joint, including drawer travel.

1. For each task and physics mode, replay a successful recording from that mode five times on the baseline revision. Use the same recorded start state throughout. The baseline is inconclusive if any replay fails the task or the runs disagree on success at any step or at episode end.
2. Compare each control and updated replay with the first baseline at every step. Measure absolute differences in arm joint angles, finger positions, and articulated object joint positions, including drawer travel. Measure each object's Euclidean position error and the smallest rotation between orientations. Quaternions `q` and `-q` represent the same rotation.
3. At each step, find the largest pairwise difference across the five baselines for each measurement. Use that difference as the tolerance, with a floor of 0.000001 rad for angles or 0.000001 m for distances to allow for numerical noise. A nonfinite baseline value or any pair beyond a physical limit makes the comparison inconclusive.
4. Freeze the tolerances before running the sixth baseline replay as a control. Never use a control or updated replay to adjust them. Each control must have finite values, stay within tolerance, and match success at every step and at episode end. Otherwise the comparison is inconclusive. If the control passes, replay on the updated revision. Any nonfinite value, changed success flag, or breach of a physical limit on the updated revision always fails.
5. If the updated replay exceeds only the tolerance, repeat both the control and the updated replay once using the same physical limits and the tolerance from step 3. If the control passes, a repeated excess in the same measurement at the same step confirms a regression. A transient difference or unstable control is inconclusive. A failure on the updated revision under step 4 takes precedence.

For one joint at one step, use a zero baseline. Test two sets of signed deviations in microradians, `[0, 10, 20, 30, 40]` and `[0, -20, 20, 10, -10]`. Both have a largest pairwise difference of 40 microradians. A control at 40 microradians must pass for both sets. On a separate fixture, a control at 41 microradians must block release as inconclusive. Keep all other values identical.

#### Policy evaluation

1. For each task and physics mode, evaluate the same YAM policy five times on the baseline revision and once on the updated revision. Keep the timeout and episode assignments fixed. Each evaluation must include a success, a failure when an object falls off the table, and a timeout without success.
2. For each selected set of object instances, count exactly the requested episodes, including failures and timeouts. Match each episode once by environment slot and local episode index. Before aggregation, capture each episode's success flag, `q_score`, and set of termination causes from the simulator. Distinguish object falls from timeouts even when the scores match.
3. If any of these values differ across the five baselines, the comparison is inconclusive. Otherwise, the updated run must match all three for each episode. Include a mug episode with a timeout after the handover and before the mug hangs. It must count as a failure with a `q_score` of 0.5.
4. Preserve the existing YAM result fields and types. Each selection's `n_episodes`, `success_rate`, and `q_score` must match the baseline. So must the summary's `n_total_episodes`, `global_success_rate`, and `global_q_score`. Include timeout scores. Apply these checks to fresh and resumed evaluations.
5. With the default pot settings, check when the task first reports success after the pick. It must take 8 consecutive valid placement steps in action replay and 30 in policy evaluation.

#### Inconclusive results

An inconclusive comparison blocks release. Report the first divergent step or episode and the observed difference. Use the unchanged baseline to isolate the cause. If the setup is unstable, establish a repeatable test in the same physics mode and repeat the full comparison on both revisions. Do not discard outliers or widen the limits. Retain the original results and document any change to the setup.

### Legacy runs for R10, R14, and R15

A legacy run predates OpenArm support. Existing YAM recordings remain valid inputs. For replay, generation, and evaluation, distinguish legacy runs from damaged new runs independently of the robot field. If the run's origin or required settings cannot be verified, reject the resume without changing files. Explain how to start a separate run. For an unknown generation target, follow the exception in Resuming generation for R15.

The design defines what evidence identifies each run, how users supply it, and how to check it against the saved files. The README gives a working example for each workflow. For replay and evaluation, verify the original evidence on every legacy resume, including a second resume of a finished run. Generation saves verified metadata on the first accepted resume. Test its second resume without the external evidence.

### Resume settings for R15

For replay and generation, verify the source and all settings that affect the output before modifying any files. Include physics mode, seed, asset selection, task overrides, and frame trimming. For images, include the renderer and camera settings. The design distinguishes output settings from options that can change without affecting the output. Test each workflow with new runs for both robots and legacy YAM runs.

For each workflow and robot, remove the robot name from a copy of a new output with completed episodes. Keep the actions and states intact. Verify rejection before simulator startup with no changes to any output. Repeat with an interrupted output that has run metadata but no episodes.

### Resuming evaluation for R10 and R14

Save the resolved robot, physics mode, and policy identity before starting a new evaluation. Verify that each selection uses the same policy, including the contents of any checkpoint and preprocessing files actually loaded. A path alone cannot establish identity. Never combine results from different policies.

Before starting workers on resume, verify every completed and interrupted selection against the requested settings. Reject missing robot, physics mode, or policy identity in new runs. For legacy YAM runs, verify the original signature under the baseline rules. If the signature cannot verify the physics mode or the contents of the files loaded, require independent evidence from the original evaluation tied to each selection. A path or a new measurement of the current file cannot establish what ran earlier. On every legacy resume, check restarted selections against the original evidence as well.

Test `--resume` on separate copies of a baseline YAM run, a new YAM run, and an OpenArm run. Each has one completed asset selection and one interrupted selection. Use the original files, including legacy summaries without termination causes. Capture termination causes during testing. These checks do not require a new summary field. For the matching legacy case, supply evidence of the original physics mode and policy identity.

- For YAM, test both omitting `--robot` and passing `--robot yam`. For OpenArm, pass `--robot openarm`. With matching settings, reuse the completed result unchanged. Restart the interrupted selection from episode one. Preserve the original video files byte for byte, separate from the new videos. Count each selection once in the summary.
- Interrupt the same selection twice during video recording. After the final resume, verify that the videos from both attempts remain byte for byte intact and the summary counts the selection once.
- For all three runs, use a policy that loads a checkpoint and a preprocessing file. Keep the configuration, paths, and original evidence unchanged. Replace the checkpoint in place with different weights of the same shape. Separately, change only the preprocessing file.
- Test missing and conflicting legacy policy evidence and evidence from a different selection on separate copies. Remove the saved policy identity from a new run. Reject each invalid case, including both file replacements, before any worker starts. Leave the entire run directory unchanged.
- For each robot, remove the robot name from a copy of a new run. On another copy, remove the physics mode. Leave all other settings intact. Reject both copies as damaged new runs and leave their directories unchanged.
- Verify the robot and run settings before reusing results, modifying the run, or publishing a summary. Reject any mismatch or unverifiable setting. Test a changed seed separately. For YAM, test switching between CPU and GPU physics in both directions. Test a legacy run without evidence of its mode. Each rejection must leave the run unchanged.
- Test both directions of a robot mismatch using CPU physics and a policy that supports both robots. Request OpenArm on YAM results. On OpenArm results, request YAM explicitly and by omitting the robot option. Each rejection must name the saved and requested robots and leave the run directory unchanged.

### Resuming replay for R15

Only batched state-render-only replay supports `--resume`. Require `--replay_mode state`, `--state_render_only`, and a batch size greater than one. Test action replay, state replay without that flag, and a batch size of one separately. Reject each unsupported resume before simulator startup and leave the export unchanged.

Save the robot, task ID, source recording identity, ordered episode selection, and output settings for each new replay export. Include the number of frames discarded at each end. Reject any changed or unverifiable value before simulator startup or any change to the export. The design specifies how to verify the source and settings for new and legacy exports.

Resume matching interrupted exports for both robots and a legacy YAM export. For the legacy case, use an independent record of the original source contents, task, selection, and settings tied to that export. Preserve completed episodes and add only the missing ones in order. A second resume must add none. Remove the legacy evidence on a separate copy and verify rejection without changes.

Test two recordings with identical actions and different initial object poses. Resume the first export with the second recording and verify that the export stays unchanged. On separate copies, reverse the order of two selected episodes, change the selection, and change each trim count independently. Include a case where different trimming retains identical actions and states in the completed episodes. Reject each change without modifying the export.

For YAM, request a different frame rate that a fresh export accepts. Verify rejection for a mismatch with the saved rate. For OpenArm, test an invalid requested rate under R7. Separately, change only the saved rate and resume at 40 frames per second. Reject the damaged export without modifying it.

### Resuming generation for R15

Before writing the first episode, save the robot, Mimic task ID, requested total, output formats, annotated input identity, and output settings. Record the original seed, including a seed chosen automatically. Identify new runs independently of these settings.

Verify the contents of each source, including its annotations. The file path alone cannot establish identity. On resume, reuse the original seed if the user omits it. Compare an explicit seed with the original before deriving the seed for the remaining trials.

On resume, verify the requested Mimic task ID against the saved run and each existing output before counting episodes toward the target. Reject a changed task, target, output format, annotated input, original seed, or output setting. Reject new runs missing any required value. For a legacy run, reject any unverifiable value except as specified below for the target.

On rejection, report the original and requested settings and identify any missing values. Stop before starting the simulator or changing any output, including the quarantine locations.

Test new and legacy pot runs with HDF5 alone and with both formats. For matching legacy cases, provide an independent record of the original annotated contents, seed, and settings tied to the run. Resume matching runs and verify that completed episodes remain unchanged. On separate copies, verify that each of these changes fails before any output changes.

- Change a recorded target to a different total above the completed count. Test a new run and a legacy run with a known target.
- Switch output formats in either direction.
- Request the mug task with the same robot, target, and formats. The error must identify the task mismatch.
- Edit an annotation in place while keeping the recorded actions unchanged.
- Supply a different seed. Include a case where the requested seed equals the derived seed for the remaining trials and differs from the original.
- Change a setting that affects generation, such as gripper clamping.

For a legacy run, accept its original generation log as evidence of the task ID and output formats. Reject a legacy run when the only evidence of the input is its path, episode count, or copied group attributes. Test missing and conflicting evidence. A missing LeRobot folder does not prove that the run used HDF5 alone. If the log shows paired output, reject an HDF5-only resume even when that folder is missing. Reject conflicting evidence before changing any output.

Check all available target evidence for a legacy run, including the dataset, its log, and independent records tied to the run. Enforce the original target from any verified source. Reject conflicting values and evidence that cannot be read or tied to the run. If no verified source records a target, validate the requested total against the completed count. Adopt it only after all checks pass and warn that the original target is unknown.

Test a run with five completed episodes. Only the verified original command records a target of 10. Reject a request for 12 and accept 10 on a separate copy. Also test a conflicting log, an unreadable record, and a run with no recorded target. In the last case, verify the warning and enforce the adopted total on the next resume.

After all selected outputs pass validation, save the same run metadata as for a new run, including the resolved robot and target. Apply the new run checks on subsequent resumes. The design specifies how to identify legacy runs and match their logs.

For HDF5-only and paired runs, interrupt generation twice, after three and seven successes. Resume to 10 successes. Verify that each resume preserves completed episodes. Apply the R9 check for distinct starting configurations across all 10 episodes.

In either format combination, exclude an incomplete final HDF5 episode from the completed count. Reject a gap or an incomplete non-final episode before changing any files. Only after all resume checks pass, move the incomplete final episode to `/_resume_quarantine` without overwriting previous entries. Test two mid-write interruptions at the same index. Keep both partial copies and count only the completed replacement.

For HDF5-only runs, check the completed episode count before saving a target or changing any output. Reject the request if the count exceeds the requested total. Otherwise, preserve every completed episode and generate only the missing ones. A second resume on the finished run must leave all episodes in place and add none.

#### Paired generation

1. Check both datasets before changing either one. Reject a gap before a later episode, conflicting pairs, more completed pairs than requested, or LeRobot ahead of HDF5. Identify the first mismatch.
2. Check the trim counts against every complete HDF5 episode, including trailing episodes without a LeRobot entry. If any episode would retain no frames, reject the resume before recovery. Leave both datasets and both quarantine locations unchanged.
3. Count consecutive successful pairs from episode zero. For every listed LeRobot episode, require a complete data table and either a complete video or all raw frames per camera. If any episode fails these checks, stop before changing either dataset. After all checks pass, rebuild missing or damaged videos from complete raw frames.
4. If only HDF5 has extra trailing episodes, move them to the HDF5 group `/_resume_quarantine`. Move uncommitted LeRobot files to the LeRobot directory `.resume_quarantine/` under the dataset root. Preserve earlier quarantined files and groups without overwriting them. Exclude both quarantine locations from counts.
5. Generate only the missing pairs and apply the runtime dataset checks above. Repeat the resume on the finished run. The second resume must preserve all completed pairs and add none.

Test a trailing HDF5 episode with no LeRobot entry. If trimming removes every frame, verify that resume neither quarantines nor replaces it. Repeat with a separate run whose trailing episode retains one frame. Verify normal recovery under steps 4 and 5. Then test two interruptions at the same episode index, each with a trailing HDF5 episode and uncommitted LeRobot files. Verify that both quarantined copies survive and the recovered pair counts once.

### Robot mismatch on resume for R15

For both replay and generation, test both directions of a robot mismatch. Request OpenArm with YAM outputs and YAM with OpenArm outputs. Test both named YAM outputs and unnamed outputs with evidence that verifies their legacy YAM origin. Use a source that matches the requested robot in each case. Each mismatch must name the saved and requested robots. Separately, remove the legacy evidence and verify rejection for unknown origin without inferring a robot. Every rejection must leave all outputs unchanged and occur before simulator startup.
