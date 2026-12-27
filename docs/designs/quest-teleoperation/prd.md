# Quest 3 teleoperation

## Goal

Today, operators record demonstrations with a JoyLo device or a YAM leader arm. Both require custom hardware and support only YAM.

Operators need to control YAM and OpenArm in simulation with two Meta Quest 3 controllers. Policy developers need all three camera images and both end-effector poses at each step of the final dataset.

## Scope

Quest 3 recording and replay cover the pot, mug, and charger tasks on both robots. As specified in the [OpenArm requirements](https://github.com/romoya-robotics/romoya-simscale/pull/5), OpenArm supports annotation and generation only for the pot task.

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
| R2 | During recording, each new grip squeeze engages the arm on that side at its current pose, without a jump. The end effector follows the controller's translation and rotation relative to that squeeze. The README specifies the reference frames, axis mapping, and scales. Releasing the grip holds the arm in place. Both arms can move independently at once. |
| R3 | On tracking loss, the affected arm and gripper hold their last commands. A headset pause or disconnection freezes the scene and recording until the session resumes. Both sides hold their commands. The operator sees why and how to resume. Each affected controller regains control only when the session is active, tracking is valid, and its grip is released. |
| R4 | During recording, squeezing a trigger commands that gripper to close within its grasp limits. Releasing the trigger commands it to open. This works with the grip held or released, except during the hold in R3. After recovery, the gripper waits for a new trigger movement. |
| R5 | Right **A** starts recording from a stationary scene. During recording, right **B** requests a save and left **X** discards the episode. A completed save or discard resets the task. The scene stays still between recordings. The session ignores **A** while recording, **B** and **X** while idle, and all three buttons during a pause. |
| R6 | By default, **B** saves only if the task reports success when the operator presses the button. A startup option also permits saving failures. If the session rejects a save or cannot write it, it explains why and continues recording so the operator can retry. |
| R7 | Neither success nor elapsed time ends a recording. If the task terminates on failure, such as an object falling off the table, the session discards the episode, resets the task, and tells the operator. This applies even when manual saves of failures are enabled. |
| R8 | Each arm obeys the configured speed and joint limits. The README gives their units and explains how they constrain the target from R2. Once the constrained target stops, a contact-free arm has 1 second of simulation time to settle within 10 mm and 5 degrees of that target. |
| R9 | Run the documented default recording command for the OpenArm pot task with a connected Quest 3 and an NVIDIA RTX 5090. Over 60 seconds of wall-clock time, excluding pauses, recording averages at least 38 completed control steps per second. The README states whether images render live or later. |

### Recorded data

| ID | Acceptance criterion |
| --- | --- |
| R10 | The documented workflow exports each saved Quest 3 episode to LeRobot with one frame per recorded step, including the first and last. The HDF5 recording and LeRobot export both identify the episode as a success or failure at the time of the save request. |
| R11 | Each frame has the top, left wrist, and right wrist RGB images, both measured end-effector poses, and the measured joint positions and gripper openings. The action contains the joint and gripper targets sent to the simulator after all limits and grasp protection. |
| R12 | Each end-effector pose has a position in meters and a unit quaternion in XYZW order, both relative to the environment origin. It describes the end-effector link that the robot configuration names. The dataset metadata gives the name, unit, and link of each value. |
| R13 | The images, end-effector poses, and joint positions in a frame show the simulator state just before the action in that frame takes effect. The pose computed from the recorded joint positions matches the recorded pose within 1 mm and 0.5 degrees. |
| R14 | Every new HDF5 file from teleoperation, scripted recording, annotation, or generation includes both poses from R12 before each action. Every new LeRobot export includes those poses for each exported step. For old recordings without poses, the exporter measures both link poses in the restored pre-action state. If it cannot restore that state, it stops and identifies the episode and step. |
| R15 | Quest 3 recordings use the existing task IDs, action order, and units. Existing HDF5 and LeRobot field names, shapes, and values stay unchanged. Old recordings retain all previously supported workflows. New Quest 3 recordings support replay. Successful demonstrations also support annotation and generation for the robot and task combinations in scope. |
| R16 | Each saved Quest 3 episode includes the initial state, settings, step timing, controller inputs, tracking and pause events, and simulator feedback used to compute actions. On the same computer and software, controller replay uses these inputs to recompute R11 actions without a headset or physics steps. Every value must match bit for bit. A settings mismatch stops replay before the first step and names the setting. Replay reports the first step with a different action. |
| R17 | After an interruption, including a process exit during a save, every confirmed episode still passes R10 and R16. An interrupted save is either complete or absent. Unsaved and discarded episodes are absent. |
