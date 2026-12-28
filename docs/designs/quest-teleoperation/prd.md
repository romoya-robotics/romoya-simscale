# Quest 3 teleoperation

## Goal

Today, operators record demonstrations with a JoyLo device or a YAM leader arm. Both require custom hardware and support only YAM.

Operators need to control YAM and OpenArm in simulation with two Meta Quest 3 controllers. Policy developers need all three camera images and both end-effector poses at each step of the final dataset.

## Scope

Quest 3 recording and replay cover the pot, mug, and charger tasks on both robots. YAM supports annotation and generation for all three tasks. [OpenArm](https://github.com/romoya-robotics/romoya-simscale/pull/5) supports them only for the pot task.

The pose requirements in R14 apply to all supported robots, tasks, input devices, and recording scripts.

The simulator may render images during recording or later from saved states. Either way, the final dataset must meet R10 through R13.

These items are out of scope:

- Control of real robots.
- Robot camera views inside the headset. The operator watches the simulator window or its stream.
- Hand tracking without controllers, and other headsets.

## Requirements

### Control

| ID | Acceptance criterion |
| --- | --- |
| R1 | The README lists the hardware, the software, and the headset setup. After that setup, one command starts a session for any of the three tasks and either robot. No leader arm is needed. |
| R2 | During recording, each new grip squeeze engages the arm on that side at its current pose, without a jump. The end effector follows the controller's translation and rotation relative to that squeeze. The README specifies the reference frames, axis mapping, and scales. Releasing the grip holds the arm in place. A grip already held at recording start must be released before it can engage the arm. Both arms can move independently at once. |
| R3 | On tracking loss, the affected arm and gripper hold their last commands. A headset pause or disconnection freezes the scene and recording until the session resumes. Both sides hold their commands throughout the pause or disconnection. For each interruption, the simulator window shows the cause and how to resume. Each affected controller regains control only when the session is active, tracking is valid, and its grip is released. |
| R4 | During recording, squeezing a trigger commands that gripper to close. The gripper clamp limits further closing once the fingers grasp an object. Releasing the trigger commands it to open. The trigger works with the grip held or released, except during the hold in R3. At recording start and after recovery, the gripper holds its command until the trigger crosses a squeeze or release threshold documented in the README. |
| R5 | Right **A** starts recording from a stationary scene. During recording, right **B** requests a save and left **X** discards the episode. If the operator presses both in the same control step, the session ignores both presses and keeps recording. The simulator window warns the operator to release both buttons. The session accepts a new press of either button only after both are released. A completed save or discard resets the task. The scene stays still between recordings. The session ignores **A** while recording, **B** and **X** while idle, and all three buttons during a pause. |
| R6 | Every save requires at least one complete recorded control step. Each save request uses the last completed step when the operator presses **B** as the cutoff. That step determines the task result. By default, only successes can be saved. A startup option allows saving failures but never empty episodes. If a save is rejected or fails, the simulator window shows why and recording continues. A retry uses the new **B** press. |
| R7 | Neither success nor elapsed time ends a recording. If the task terminates on failure, such as an object falling off the table, the session discards the episode, resets the task, and shows the reason in the simulator window. This applies even when manual saves of failures are enabled. |
| R8 | Each arm obeys the configured speed and joint limits. The README gives their units and explains how they constrain the target from R2. Once the constrained target stops, a contact-free arm has 1 second of simulation time to settle within 10 mm and 5 degrees of that target. |
| R9 | The design specifies the reference computer's CPU model and NVIDIA RTX 5090 GPU. On that computer, run the default OpenArm pot recording command with a connected Quest 3. Recording averages at least 38 completed control steps per second over 60 seconds of wall-clock time, excluding pauses. The README documents the command and whether images render live or later. |

### Recorded data

| ID | Acceptance criterion |
| --- | --- |
| R10 | The documented LeRobot export includes all saved Quest 3 episodes by default. The README shows how to select episodes by ID to exclude failures. This export uses images captured during recording or rendered from saved states. It includes one frame per recorded step, including the first and last. The HDF5 recording and this export both label each episode as a success or failure using the task result from R6. |
| R11 | Each frame has the top, left wrist, and right wrist RGB images, both measured end-effector poses, and the measured joint positions and gripper openings. The action contains the joint and gripper targets sent to the simulator after all limits, including the gripper clamp in R4. |
| R12 | Each end-effector pose has a position in meters and a unit quaternion in XYZW order, both relative to the environment origin. It describes the end-effector link that the robot configuration names. For each arm, consecutive quaternions in an episode have a nonnegative dot product. The dataset metadata gives the name, unit, and link of each value. |
| R13 | The images, end-effector poses, joint positions, and gripper openings in each frame come from the same simulator state immediately before its action. For each arm, compare the pose computed from the recorded joint positions with the measured pose. The Euclidean distance is at most 1 mm and the smallest rotation between orientations is at most 0.5 degrees. |
| R14 | New HDF5 files from teleoperation, scripted recording, annotation, and generation include both R12 poses before each action. Every LeRobot export includes both poses per exported step, even for old recordings without poses. State replay measures them in each restored pre-action state. Action replay restores only the initial state. Its separate export takes all observations from the live simulation before each action. It labels the episode as a success or failure based on the replay outcome. The source label stays unchanged. If a required state cannot be restored, the exporter stops and identifies the episode and step. |
| R15 | Quest 3 recordings use the existing task IDs, action order, and units. Existing HDF5 and LeRobot field names, shapes, and values stay unchanged. Old recordings retain all previously supported workflows. New Quest 3 recordings support replay. For the robot and task combinations in scope, annotation and generation follow the rules below. |
| R16 | Each saved Quest 3 episode includes the initial state, settings, step timing, controller inputs, tracking and pause events, and simulator feedback used to compute actions. On the same computer and software, controller replay uses these inputs to recompute R11 actions without a headset or physics steps. Every value must match bit for bit. A settings mismatch stops replay before the first step and names the setting. Replay reports the first step with a different action. |
| R17 | The simulator window confirms each completed save with its episode ID. After an interruption, including a process exit during a save, every confirmed episode remains available and passes R10 and R16. A save interrupted before confirmation is either complete or absent. Rejected saves and failed writes add no episodes. Unsaved and discarded episodes are absent. |

### Annotation and generation under R15

The README lists each task's annotation checks, including any required steps after release. It explains when to save a demonstration for generation.

Annotation checks each Quest 3 episode independently. It skips episodes labeled as failures under R10, even if all subtask signals are present. It also skips successful episodes that fail the task's annotation checks, including recordings that end too early.

Annotation exports all remaining episodes and reports each skipped episode's ID and the reason. Generation accepts Quest 3 demonstrations only from these annotated episodes. Both workflows leave the source recordings and their R10 labels unchanged for replay.
