# OpenArm robot

## Goal

SimScale users can simulate only the YAM robot. Teams that own a bimanual OpenArm cannot generate data or evaluate policies for it.

They need to run SimScale with OpenArm by naming the robot on the command line. YAM users must see no change.

## Scope

OpenArm must support recording, replay, annotation, trajectory generation, and policy evaluation for all existing and future compatible tasks. The three existing tasks are listed below.

- `PutPotOnCooktop-v0`
- `HangMugOnTree-v0`
- `PutChargerInDrawer-v0`

A compatible task uses the shared robot interface and runs with CPU physics. For annotation and generation, it also provides a Mimic variant with subtask signals for both arms. Adding a compatible task must require no changes to the shared pipeline or the OpenArm implementation.

A script records a successful OpenArm demonstration for each existing task. JoyLo and the YAM leader arm cannot drive OpenArm. The Quest 3 requirements cover operator control separately.

The maintainer's private OpenArm port of SimScale at commit `155c905` is the reference for robot behavior. The reference motor model requires CPU physics.

This release adds no new tasks. OpenArm hardware control, GPU physics for OpenArm, and changes to YAM calibration are out of scope.

## Requirements

Tasks use a shared robot interface. Each robot defines its own configuration, kinematics, controllers, and joint layout. Task code defines the objects, subtasks, and success conditions.

OpenArm actions and policy observations use the same joint order. Each arm contributes seven joint angles in radians followed by one finger position in meters. The left arm comes first. A finger position of 0 means closed. Larger values mean a wider opening.

Actions and policy joint states each have 16 values for OpenArm or 14 for YAM. This count excludes the full simulator state used to restore a scene.

| ID | Acceptance criterion |
| --- | --- |
| R1 | Given `--robot openarm`, each script that records, replays, annotates, generates, or evaluates in the simulator uses OpenArm for the selected compatible task. Without `--robot`, it uses the robot named in its input recording. If there is no input, or the input names no robot, it uses YAM. |
| R2 | Every new HDF5 recording and LeRobot dataset names its robot. Replay, annotation, and generation write the resolved robot name to their outputs. |
| R3 | Before simulator startup, reject an unknown robot, a conflict between `--robot` and the recording, or a recording whose action or policy state size disagrees with its robot. Treat an unnamed recording as YAM. Report the invalid value and the expected values. |
| R4 | Given each of the three tasks and 20 different seeds, OpenArm resets with no contact between the robot and the table or any task object. |
| R5 | Repeat a stored reference run from the same start state with the same actions. Move every arm joint and both grippers without contact, then hold the pose for 10 seconds. At every control step, the error from the reference is at most 0.01 rad per arm joint, 1 mm per finger position, and 2 mm in Euclidean distance per end effector. |
| R6 | The robot's position, home pose, finger range, camera poses, camera lenses, contact settings, and task settings match the reference exactly in the same units and coordinate conventions. The design documents any conversions needed to compare these values. |
| R7 | In an OpenArm LeRobot dataset, `action` and `observation.state` each have 16 named values in the order above. In `meta/modality.json`, `original_key` is `action` for action groups and `observation.state` for state groups. Both fields use the same zero-based Python slices for the left arm `[0:7]`, left gripper `[7:8]`, right arm `[8:15]`, and right gripper `[15:16]`. In `meta/metadata.json`, each group's `shape` and ordered `joint_names` match its slice of the field in `meta/info.json`. The dataset includes the videos `observation.images.top_rgb`, `observation.images.left_rgb`, and `observation.images.right_rgb`. Its frame rate is 40 frames per second, the OpenArm control rate. |
| R8 | Both fingers of an arm are visible in its wrist camera. At reset, both grippers and all task objects are visible in the top camera. |
| R9 | For each of the three existing tasks, annotate a successful scripted OpenArm demonstration and generate 10 successful episodes from it. The HDF5 file and LeRobot dataset for that task must each contain exactly those 10 episodes in the same order. Each episode must pass the task checks below. |
| R10 | For each of the three tasks, evaluation accepts a policy with 16 state values and 16 action values. It reports every requested episode, including failures. |
| R11 | Without a device option, OpenArm uses CPU physics in every script. If the user asks for GPU physics, the script stops before the simulator starts and says that OpenArm needs CPU physics. Cameras may still render on a GPU. The README states this limit. |
| R12 | A user without access to a private repo can get every file that OpenArm needs. If a file is missing or differs from the expected version, a script stops before the simulator starts. The error names the file and says how to get it. |
| R13 | The owner approves each OpenArm file for public release before it enters this repo or its downloads. This includes the model, meshes, calibration, code, and stored reference runs. The repo states the license of each third-party file. |
| R14 | YAM keeps its task IDs, action order, existing recorded fields, frame rate, and settings. For each of the three tasks in each supported compute mode, YAM must pass both the action replay and policy evaluation checks below. |
| R15 | Before replay or generation resumes, check the robot name and the size of every saved action and policy joint state in each HDF5 and LeRobot output. Treat unnamed outputs with episodes as YAM. If the robot or dimensions differ from those selected for the run, report the output and the expected and actual values. Stop before simulator startup or any output changes, even for a finished run. Preserve completed episodes and add only missing ones. For paired generation, apply the rules below. |
| R16 | For each task, replay a scripted OpenArm recording with frame trimming off. State replay exports one LeRobot frame per action, pairing the recorded action and joint values with images of the corresponding pre-action state. Action replay restores the start state once, applies each recorded action in order, and reports success or failure. Neither mode changes the recording. |
| R17 | In a test, register a copy of an existing task and its Mimic variant under new IDs. Using only task registration and task configuration changes, record and replay an OpenArm demonstration, annotate it, generate a successful episode, and evaluate a policy. Verify that each workflow uses the new task or Mimic ID. |

### Generated episodes

For every generated episode, verify that the simulator reports success. Check the final simulator state against the task goal.

- **Pot.** The pot rests on the cooktop in the last frame.
- **Mug.** After the handover, the mug hangs from the mug tree. Neither gripper holds it.
- **Charger.** The charger is inside a drawer and all drawers are closed.

### YAM regression check

#### Action replay

1. For each task and compute mode, use action replay to run the same sequence five times before adding OpenArm and once afterward. Keep the recorded start state, seed, settings, assets, hardware, and simulator versions fixed.
2. At each control step, compare the new run with the first baseline run. Measure absolute differences in arm joint angles, finger positions, and joint positions of articulated objects, including drawer travel. For each task object, measure position error by Euclidean distance and orientation error by the smallest rotation between the two orientations. Quaternions `q` and `-q` represent the same rotation.
3. Each error must stay within the largest pairwise difference for that measurement at that step across the five baseline runs. The limits of 0.01 rad per arm joint, 1 mm per finger, and 2 mm per object position also apply.
4. Task success must match at every control step and at episode end. If the five baseline runs disagree on success, the comparison is inconclusive and cannot pass.

#### Policy evaluation

1. For each task and supported compute mode, evaluate the same YAM policy five times before adding OpenArm and once afterward. Keep the seeds, settings, hardware, simulator versions, assets, timeout, and episode assignments fixed.
2. For each asset pair, count exactly the requested episodes, including failures and timeouts. Match each episode once by environment slot and local episode index.
3. Each episode's success flag and `q_score` must match all five evaluation baselines. If the baselines disagree, the comparison is inconclusive and cannot pass.
4. Include a mug episode that times out after the handover but before YAM hangs the mug. It must count as a failure with a `q_score` of 0.5.
5. With the default pot settings, check when the task first reports success after the pick. It must take 8 consecutive valid placement steps in action replay and 30 in policy evaluation.

### Resuming paired generation

1. Starting at episode zero, count only consecutive successful episodes saved in both formats in the same order. Each pair must come from the same trial. For recovery, a LeRobot episode needs its metadata, data table, and either a video or all raw frames for each camera.
2. If LeRobot is ahead of HDF5 or the paired episodes disagree, report the mismatch and stop before changing either dataset.
3. If HDF5 is ahead, quarantine its unmatched trailing episodes. Preserve the matched pairs and generate only enough new pairs to reach the original target. Retrying must neither count quarantined episodes nor duplicate completed pairs.
4. Before reporting success, verify that both formats contain the requested number of matching successful episodes. Decode every camera video and check its frame count against the episode metadata.
