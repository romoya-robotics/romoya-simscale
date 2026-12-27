# Quest 3 teleoperation

## Goal

Operators need a JoyLo device or a YAM leader arm to record demonstrations. Both are custom hardware, and both match only the YAM robot.

Operators need to record demonstrations in the simulator with the two controllers of a Meta Quest 3. Policy developers need each recorded step to include all three camera images and the end-effector pose of each arm.

## Scope

This feature lets Quest 3 controllers drive YAM and OpenArm in the simulator, for the three existing tasks. It depends on the OpenArm feature, whose requirements are in `docs/designs/openarm/prd.md`.

It also adds end-effector poses to all new recordings and datasets, whichever device or script makes them.

A session may save simulator states and render the images from them later. The final dataset must meet the requirements below in either case.

These items are out of scope:

- Control of real robots.
- Robot camera views inside the headset. The operator watches the simulator window or its stream.
- Hand tracking without controllers, and other headsets.

## Requirements

### Control

| ID | Acceptance criterion |
| --- | --- |
| R1 | The README lists the hardware, the software, and the headset setup. After that setup, one command starts a session for any of the three tasks and either robot. No leader arm is needed. |
| R2 | During a recording, squeezing a grip makes the end effector of that arm follow the movement and rotation of that controller. The arm starts from its current pose, so it does not jump. When the operator releases the grip, that arm holds its pose. Both arms can move at the same time, and neither controller affects the other arm. |
| R3 | If a controller loses tracking, its arm and gripper hold their last command. If the headset session pauses, both arms and grippers do so, and no steps are recorded. An arm and its gripper respond again only after the operator releases that grip. The arm moves after the next squeeze. |
| R4 | While a controller is tracked, squeezing its trigger closes that gripper and releasing the trigger opens it. This works with or without the grip squeezed. |
| R5 | Before a recording starts, the scene does not move. Right **A** starts a recording. Right **B** saves it and resets the task. Left **X** discards it and resets the task. |
| R6 | If the task has not succeeded, **B** does not save. The operator sees the reason, and the recording continues. An operator can choose at startup to save failures too. |
| R7 | If the task ends by itself, such as when an object falls off the table, the session discards the recording, resets the task, and tells the operator. |
| R8 | The arm moves within the speed and joint limits of the teleoperation settings. When its limited target stops at a pose without contact, the end effector settles within 10 mm and 5 degrees of that target in 1 second. |
| R9 | For the OpenArm pot task with a connected headset, the control loop averages at least 38 steps per second over 60 seconds of recording. Pauses do not count. The test computer has an NVIDIA RTX 5090. |

### Recorded data

| ID | Acceptance criterion |
| --- | --- |
| R10 | The documented workflow turns a session into a LeRobot dataset. Each saved episode has one frame for every recorded step, including the first and the last. |
| R11 | Each frame has the top, left wrist, and right wrist RGB images. It also has the measured end-effector pose of each arm, the measured joint positions with both gripper openings, and the action. |
| R12 | Each end-effector pose has a position in meters and a unit quaternion in XYZW order, both relative to the environment origin. It describes the end-effector link that the robot configuration names. The dataset metadata gives the name, unit, and link of each value. |
| R13 | The images, end-effector poses, and joint positions in a frame show the simulator state just before the action in that frame takes effect. The pose computed from the recorded joint positions matches the recorded pose within 1 mm and 0.5 degrees. |
| R14 | Each new teleoperation HDF5 file contains the poses of R12. So does each new LeRobot dataset from teleoperation, replay, or generation, for any leader device. This includes a new export of an old recording. |
| R15 | The names, shapes, and values of the existing HDF5 and LeRobot fields do not change. Recordings made before this feature still replay, annotate, and generate. |
| R16 | Each session saves its controller input and settings. Replaying that input without a headset, with the same settings and start state, gives exactly the same recorded actions. If a setting differs, the replay stops and names it. |
| R17 | If a session ends early, every episode saved before then stays readable. An episode that the operator did not save is absent from the recording. |
