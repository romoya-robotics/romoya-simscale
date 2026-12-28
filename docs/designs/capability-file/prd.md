# Capability file

## Goal

People and programs that start SimScale need to know whether it supports a run before they launch Isaac Sim.

Today they must search the README, the YAML settings, and the Python code. Some limits exist only as README text, such as CPU physics for pot evaluation with held-out materials. Some mistakes pass the settings check. For example, it accepts a negative light intensity and gives an unknown task the shared default settings.

They need one file that answers the question without starting Isaac Sim.

## Scope

The file describes the commit that contains it. It covers five stages: teleoperation in simulation, replay, annotation, generation, and evaluation.

- A **combination** is a stage, task ID, robot, and compute mode. For teleoperation, it also includes the controller.
- The **compute modes** are hybrid, with physics on the CPU, and GPU, with physics on the GPU. Both render cameras on the GPU.
- A **randomizable property** is a value that users can vary between episodes through a command option or the YAML settings, such as an object's starting position.

These items are out of scope:

- New robots, controllers, tasks, randomizable properties, or condition operators. The feature that adds one also adds its entry to the file.
- Variation that only a task's Python code controls, such as motion noise during generation.
- Checks of the user's computer or asset files.
- Real robots, camera renderers, and the throughput benchmark.

SimScale cannot yet evaluate success conditions that users write outside Python. R7 defines how the file describes them once it can.

## Requirements

| ID | Acceptance criterion |
| --- | --- |
| R1 | The repo contains the file as JSON at one path given in the README. A program can read it from a checkout with a standard JSON parser. It does not need to install SimScale, run its code, or have a GPU. |
| R2 | The file has an integer format version. Adding entries or fields keeps the version. Removing or renaming a field, or changing its meaning, increases it. The README describes every field. |
| R3 | The file lists every robot, controller, compute mode, and task ID, plus the object names of each task. Task IDs and object names match the values that the commands accept. For each compute mode, the file gives the device argument that each stage's command accepts. |
| R4 | For every combination of listed names, the file gives exactly one answer, supported or unsupported. Each unsupported answer includes a reason. A name that is not in the file is unsupported. |
| R5 | The PR that adds or changes an answer gives [evidence](#evidence-for-combinations) for it. "Not tested" is not a reason to mark a combination unsupported. |
| R6 | The file lists every randomizable property with the details [below](#randomizable-properties). The PR that adds an entry lists runs for every combination that the entry supports, with any one controller for teleoperation. The runs show that the property varies between resets when its setting allows several values and stays fixed when the setting allows only one. One run can cover several properties. |
| R7 | The file lists every state field and operator that a user-defined condition can use, with the details [below](#conditions). It lists only those that the same commit can evaluate. Until SimScale can evaluate such conditions, both lists are present and empty. |
| R8 | SimScale's commands agree with the file. Given an unsupported combination or randomization value, a command exits with a nonzero code before Isaac Sim starts. The error names each unsupported value and gives the reason. This check covers only the names that the command receives and the randomization that the run enables. For example, teleoperation still starts with the shared lighting defaults, which it does not use. |
| R9 | CI fails, without a simulator, if the file and SimScale's settings disagree on a robot, task ID, object name, or randomizable property. The README's guides for adding a task or robot include the step that updates the file. |
| R10 | Every combination that works before this feature stays supported. Its commands, defaults, and output formats stay the same. The only exception is that commands reject randomization values outside the limits in the file, even if they accepted those values before. |

### Evidence for combinations

- **Supported.** A run with the simulator versions in `uv.lock` completes at least one episode and writes the stage's normal output. The PR lists the command and result.
- **Unsupported.** The PR lists a failing run on the commit before the change, or links to the code or documentation that sets the limit.

Replay, annotation, generation, and evaluation runs must exit with code 0. The teleoperation command has no normal end, so its run passes when the HDF5 file contains the saved episode. Stopping the command afterward does not count as a failure.

A teleoperation run uses the controller's own client program. Simulated device inputs may replace the hardware.

### Randomizable properties

The first version covers object position and yaw, starting joint positions, arm controller gains, materials, and lighting. Each entry gives the following details.

| Detail | Content |
| --- | --- |
| Setting | The name and location that a user sets, and the objects, arms, or joints it applies to. |
| Value | The form of the value: one number, one number each for X and Y, a lower and upper bound, or a set of names. For names that come from a user's folder, the entry says which option selects the folder. |
| Meaning | What each number measures. For example, `region_size` is a full width that includes the object's footprint, `position_range` is a distance to either side of the object's center, and `kp_scale` multiplies the nominal gain. |
| Unit | The unit of each number, or a statement that it has none. |
| Limits | The smallest and largest allowed numbers, if any, and whether each limit is itself allowed. In a lower and upper bound, the lower number never exceeds the upper. |
| Support | The exact combinations that can vary it. |
| Exceptions | Values that only some combinations support. Each exception names the value and the exact combinations that do not support it. For example, the README requires CPU physics for pot evaluation with held-out materials. If a command cannot detect the value, such as the contents of a user's folder, the exception says so and R8 does not apply to it. |
| Dependencies | Options that it requires and settings that it cannot be combined with. For example, lighting requires a folder of environment maps, and an object cannot set both `region_size` and `position_range`. |
| Timing | Whether the value changes only at reset or also during an episode. If a setting or command option decides this, the entry names it and gives the result of each choice. |
| Sharing | Whether each parallel environment gets its own value. All of them share the lighting, for example. |

### Conditions

- Each **state field** entry gives its name, value type, shape, unit, and reference frame. It also names the robots, tasks, and objects or arms that provide it. Quaternion fields state their component order.
- Each **operator** entry gives its name, the number and types of its operands, its result type, and the limits of any parameter. If operands must have matching units, the entry says so.
