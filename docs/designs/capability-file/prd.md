# Capability file

## Goal

People and programs need to know whether SimScale supports a run before they start Isaac Sim.
Today they must piece together the answer from the README, YAML settings, and Python code.
The settings loader accepts a negative light intensity and gives an unknown task the shared defaults.

One JSON file must give callers the same answers as SimScale's commands.

## Scope

The file describes the commit that contains it. It covers teleoperation in simulation, replay, annotation, generation, and evaluation.

- A **combination** consists of a stage, task ID, robot, and compute mode. Teleoperation also includes the controller.
- The **compute modes** are hybrid, with CPU physics, and GPU, with GPU physics. Both render cameras on the GPU.
- A **randomizable property** is a value that SimScale samples according to a command option or YAML setting.

A pose schedule sets poses in a fixed order. The file describes its effect on random sampling.
Variation controlled only by task code, such as motion noise during generation, falls outside the file.

This feature adds no robots, controllers, tasks, randomizable properties, or condition operators.
A feature that adds one must update the file in the same change.
Real robots, camera renderers, throughput benchmarks, and checks of the user's computer or asset files are out of scope.

## Requirements

| ID | Acceptance criterion |
| --- | --- |
| R1 | The README gives one path to the JSON file in the repo. A program can read it with a standard JSON parser without installing SimScale, running its code, or using a GPU. |
| R2 | The file has an integer format version. The README describes each field. Readers stop on unknown versions and ignore unknown fields in known versions. Removing, renaming, or redefining a field increases the version. Additions keep the version unless ignoring them could give an older reader a wrong answer. In that case the version increases. |
| R3 | The file lists all stages, task IDs, robots, controllers, compute modes, and each task's object names. For each command it maps accepted device arguments and defaults to compute modes. For example, evaluation uses hybrid mode for `--devices cpu` and GPU mode for `--devices 0,1`. |
| R4 | Every combination of listed names has exactly one answer, supported or unsupported. Each unsupported answer gives a reason. Unknown names are unsupported. A supported combination can still have restrictions on individual settings. |
| R5 | A PR that adds or changes an answer provides [evidence for that combination](#evidence-for-combinations). |
| R6 | The file describes every [randomizable property](#randomizable-properties). A PR that adds or changes a property entry supplies [evidence for the affected combinations](#evidence-for-properties). |
| R7 | The file lists exactly the [state fields and operators](#conditions) that this commit can evaluate in user-defined conditions. Both lists are present and empty until SimScale can evaluate such conditions. |
| R8 | Each stage command applies the [startup checks](#startup-checks) before starting Isaac Sim. On rejection, it exits with a nonzero code and reports each invalid input, its value, and the reason on standard error. |
| R9 | Without starting Isaac Sim, CI checks [agreement with the commands and settings](#agreement-with-the-commands-and-settings). The README's guides for adding tasks and robots include the file update. |
| R10 | Every previously working combination keeps its names, commands, defaults, and output formats. A run that met the [support criteria](#evidence-for-combinations) before this feature must still work unless its randomization request violates R8. |
| R11 | A PR that upgrades Isaac Sim or Isaac Lab in `uv.lock` must recheck the claims in R5 and R6. It may reuse evidence only when it shows that the run uses none of the changed components. |

### Startup checks

The file describes how each command resolves defaults, YAML settings, profiles, and command-line overrides.
Given the same inputs, a reader must be able to determine the task, robot, compute mode, and active randomization settings without running SimScale.
For example, evaluation defaults to GPU 0 even when the charger task's YAML specifies CPU physics.

Each command checks the names it receives or can resolve before launch, including object names in profiles and recordings.
The teleoperation follower may start before the controller connects. In that case, at least one listed controller must support the resolved task, robot, compute mode, and settings together.
Callers that know the controller use its specific answer. Checking a controller that connects after launch is outside R8.

The command rejects the following inputs.

- An unknown name, an unsupported combination, or an object name outside the selected task. For example, `--asset mug=example` is invalid for `PutPotOnCooktop-v0` regardless of the path.
- A request to enable a property the combination does not support.
- An active randomization setting with the wrong form, an invalid value, a missing prerequisite, a conflict, or an applicable exception in the file.

A randomization setting is active when the resolved options enable sampling for that property.
Unused ranges for disabled properties do not trigger these checks. For example, teleoperation ignores the shared lighting defaults.

The file identifies decisions that depend on local assets, such as whether a folder contains held-out materials.
When the inputs alone cannot settle a decision, the file tells callers what remains unknown. R8 enforces only restrictions the command can establish from its inputs.

### Evidence for combinations

The baseline is the last commit before the PR. Each run uses the versions in the tested commit's `uv.lock`.
The PR records each command and result.

- **Supported.** A run on the proposed revision completes at least one episode and writes the stage's normal output. Replay, annotation, generation, and evaluation must exit with code 0.
- **Unsupported.** The PR cites code or documentation that rules out the combination, or shows a baseline failure caused by the combination with otherwise valid inputs. Missing files, machine problems, and lack of testing cannot establish a restriction.

Teleoperation uses the controller's own client, which may use simulated device inputs.
The follower keeps running. Its run passes when the HDF5 file contains the saved episode.

If a baseline run meets the support criteria, it takes precedence over a conflicting reference. The PR corrects the reference or narrows it to the affected setting.
An answer without evidence blocks release.

### Randomizable properties

The first version covers object position and yaw, starting joint positions, arm controller gains, materials, and lighting.

| Detail | Content |
| --- | --- |
| Setting | Each option and YAML path, its default, what activates or disables sampling, and the objects, arms, or joints it affects. |
| Value | The accepted form and number of values, including X and Y pairs and lower and upper bounds. The entry lists built-in choices and names the option for any user-supplied folder. |
| Meaning | What each number measures. For example, `region_size` gives the full width including the object's footprint. `position_range` gives the distance to either side of the center. `kp_scale` multiplies the nominal gain. |
| Unit | Each number's unit or a statement that it has none. |
| Limits | Minimum and maximum values, if any, and whether each endpoint is included. Range endpoints must be finite. The lower bound cannot exceed the upper bound. |
| Support | The combinations and options under which the sampled value affects the episode. The entry identifies when recorded state replaces it. |
| Exceptions | Each restricted value, the combinations it excludes, and how a command can detect it. For example, the README calls for CPU physics when evaluating the pot task with held-out materials. |
| Dependencies | Required options and conflicting settings. Lighting needs a folder of environment maps. An object cannot set both `region_size` and `position_range`. |
| Timing | When sampling occurs, including resets and changes within an episode. The entry names each option or setting that changes this behavior and explains each choice. |
| Sharing | Which combinations allow parallel environments and whether they sample separately. Environments in one simulator scene share the lighting. Separate evaluation workers have independent scenes. |

With lighting enabled, `dome_intensity_range` requires exactly two finite, nonnegative numbers in order.
The command rejects `[-1, 20]`, `[20, 1]`, and `[1, 2, 3]` before startup. It accepts `[300, 300]` as a fixed intensity.

With `--enable_pose_schedule`, each scheduled object follows its listed poses instead of sampling position and yaw randomly.
The file identifies this as an override. The schedule can still use the configured ranges to compute poses.

### Evidence for properties

The PR reports simulator runs for each affected combination that supports the property. This includes new uses of an existing property.
For teleoperation, one controller that supports the property suffices. One run can cover several properties.

The recorded values must show what the stage uses after any state restoration. Separate logs suffice.
For example, replay and annotation can replace sampled poses with recorded poses before the first action.

- For each timing option, show a variable case and a fixed case. Observe at least two resets for reset sampling or two sampling events for changes within an episode.
- The variable case must show at least two distinct values. If draws repeat, collect more observations. The fixed case must show the configured value every time.
- Where parallel environments are available, compare at least two in the same scene to verify sharing.

For each new or changed limit, exception, or exclusion, the PR identifies the affected inputs.
It cites the constraint or demonstrates it with otherwise valid inputs. A recommendation alone cannot prohibit a working run.
For each newly rejected value, the PR explains why the value is invalid.

### Agreement with the commands and settings

CI requires all of the following.

- All R3 names match, including controllers. Device arguments, defaults, precedence, and compute mode mappings agree with the commands and settings.
- Every R4 combination has exactly one answer. Every unsupported answer has a reason.
- R6 entries match the available properties, options, YAML paths, activation rules, defaults, value forms, limits, dependencies, and exceptions.
- The R7 lists match the fields and operators the commit can evaluate.
- For every combination and property, the command's startup decision agrees with the file for inputs the command can resolve. Every shipped configuration passes for its supported uses.
- Tests cover valid requests and each R8 rejection category, including the intensity examples. They verify the exit code, error message, and that Isaac Sim never starts on rejection.

### Conditions

- Each **state field** entry gives its name, value type, shape, unit, and reference frame. It names the robots, tasks, and objects or arms that provide it. Quaternion fields state their component order.
- Each **operator** entry gives its name, the number and types of its operands, its result type, and the limits of any parameter. If operands must have matching units, the entry says so.
