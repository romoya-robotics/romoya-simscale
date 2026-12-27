# OpenArm robot

## Goal

SimScale users can simulate only the YAM robot. Teams that own a bimanual OpenArm cannot generate data or evaluate policies for it.

They need to run SimScale with OpenArm by naming the robot on the command line. YAM users must see no change.

## Scope

This feature adds OpenArm to the simulator for the three existing tasks. The maintainer's existing OpenArm port of SimScale, at commit `155c905`, is the reference for its behavior. That port is not public.

- **Pot task.** OpenArm supports recording, replay, annotation, generation, and evaluation.
- **Mug and charger tasks.** OpenArm supports recording, replay, and evaluation. Annotation and generation need OpenArm demonstrations of those tasks, so they are out of scope.

JoyLo and the YAM leader arm cannot drive OpenArm. Here, a scripted program makes the recordings. Operators use the Quest 3, which has its own requirements document.

These items are also out of scope:

- Control of OpenArm hardware.
- GPU physics for OpenArm. The reference motor model runs only with CPU physics.
- New tasks, and changes to YAM calibration.

## Requirements

OpenArm actions and joint states have 16 values in this order: 7 left arm joints, the left finger, 7 right arm joints, and the right finger. Arm joints are in radians. Fingers are in meters, where 0 is closed and a larger value is more open.

| ID | Acceptance criterion |
| --- | --- |
| R1 | Given `--robot openarm`, each script that records, replays, annotates, generates, or evaluates in the simulator uses OpenArm, within the scope above. Without `--robot`, it uses the robot named in its input recording. If there is no input, or the input names no robot, it uses YAM. |
| R2 | Every new recording names its robot. Annotation and generation keep that name in their output. |
| R3 | A script stops before the simulator starts if the robot name is unknown or if `--robot` differs from the robot of the input recording. A recording that names no robot counts as YAM. The error names the bad value and the valid values. |
| R4 | Given each of the three tasks and 20 different seeds, OpenArm resets with no contact between the robot and the table or any task object. |
| R5 | Given the same start state and actions as a stored reference run, OpenArm stays within 0.01 rad of each reference arm joint position and 2 mm of each reference end-effector position at every control step. The run moves every joint and both grippers without contact, then holds its pose for 10 seconds. |
| R6 | The robot's position, home pose, finger range, camera poses, camera lenses, contact settings, and task settings equal the reference. The design lists and explains each difference. |
| R7 | An OpenArm LeRobot dataset has 16 values in `action` and in `observation.state`, in the order above, with a name for each joint. It has the videos `observation.images.top_rgb`, `observation.images.left_rgb`, and `observation.images.right_rgb`. Its frame rate is 40 frames per second, the OpenArm control rate. |
| R8 | Both fingers of an arm are visible in its wrist camera. At reset, both grippers and all task objects are visible in the top camera. |
| R9 | For the pot task, a scripted OpenArm recording passes through annotation, generation, and LeRobot export. The HDF5 file and the LeRobot dataset each contain the 10 requested successful episodes. In the last frame of each episode, the pot rests on the cooktop. |
| R10 | For each of the three tasks, evaluation accepts a policy with 16 state values and 16 action values. It reports every requested episode, including failures. |
| R11 | Without a device option, OpenArm uses CPU physics in every script. If the user asks for GPU physics, the script stops before the simulator starts and says that OpenArm needs CPU physics. Cameras may still render on a GPU. The README states this limit. |
| R12 | A user without access to a private repo can get every file that OpenArm needs. If a file is missing or differs from the expected version, a script stops before the simulator starts. The error names the file and says how to get it. |
| R13 | The owner approves each OpenArm file for public release before it enters this repo or its downloads. This includes the model, meshes, calibration, code, and stored reference runs. The repo states the license of each third-party file. |
| R14 | YAM keeps its task IDs, action order, recorded fields, frame rate, and settings. For each of the three tasks, a YAM action sequence from the same start state gives the same joint and object positions as before this feature. The two results differ by no more than two runs of the old code do. |
