# Capability file

## Goal

People and programs need to know whether SimScale supports a run before they start Isaac Sim.
Today they must piece together the answer from the README, YAML settings, and Python code.
The settings loader accepts a negative light intensity and gives an unknown task the shared defaults.

Callers must be able to use one JSON file to predict each command's startup decision and identify checks that require local assets.

## Scope

The file describes the commit that contains it. It covers teleoperation in simulation, replay, annotation, generation, and evaluation.

- A **combination** consists of a stage, task ID, robot, and compute mode. Teleoperation also includes the controller.
- The **compute modes** are hybrid, with CPU physics, and GPU, with GPU physics. Both render cameras on the GPU.
- A **randomizable property** is a value that SimScale samples according to a command option or YAML setting.

Variation controlled only by task code, such as motion noise during generation, falls outside the file.

This feature adds no robots, controllers, tasks, randomizable properties, or condition operators.
A feature that adds one must update the file in the same change.
Real robots, camera renderers, throughput benchmarks, machine checks, and validation of asset file contents are out of scope.

## Requirements

| ID | Acceptance criterion |
| --- | --- |
| R1 | The README gives one path to the JSON file in the repo. A program can read it with a standard JSON parser without installing SimScale, running its code, or using a GPU. |
| R2 | The file has an integer format version. The README describes each field. Readers stop on unknown versions and ignore unknown fields in known versions. Removing, renaming, or redefining a field increases the version. Additions keep the version unless ignoring them could give an older reader a wrong answer. In that case the version increases. |
| R3 | The file lists all stages, task IDs, robots, controllers, compute modes, and each task's object names. For each command it lists required object roles, valid names per input, the compute mode for each device argument and default, [allowed environment counts](#environment-counts), and [option requirements](#option-requirements). For example, evaluation uses hybrid mode for `--devices cpu` and GPU mode for `--devices 0,1`. |
| R4 | Every combination of listed names has exactly one answer, supported or unsupported. Each unsupported answer gives a reason. Unknown names are unsupported. A supported combination can still have restrictions on individual settings. |
| R5 | A PR that adds or changes an answer provides [evidence for that combination](#evidence-for-combinations). |
| R6 | The file describes every [randomizable property](#randomizable-properties). Supply [evidence for the affected combinations](#evidence-for-properties) when a PR adds or changes a property entry. The same evidence is required when changes to code or settings could affect the behavior an entry describes, even if the entry is unchanged. |
| R7 | The file lists exactly the [state fields and operators](#conditions) that this commit can evaluate in user-defined conditions. Both lists are present and empty until SimScale can evaluate such conditions. |
| R8 | Each stage command applies the [startup checks](#startup-checks) before starting Isaac Sim. If a startup or deferred check rejects the run, the command exits with a nonzero code. Standard error identifies each invalid input, its value or absence, and the reason. |
| R9 | Without starting Isaac Sim, CI checks [agreement with the commands and settings](#agreement-with-the-commands-and-settings). The README's guides for adding tasks and robots include the file update. |
| R10 | Preserve working names, commands, defaults, and output formats. A run that met the [support criteria](#evidence-for-combinations) must still work unless its resolved randomization settings or explicit sampling requests violate R8. Provide [compatibility evidence](#backward-compatibility) for each affected command path. |
| R11 | Recheck every entry when `uv.lock` changes an Isaac Sim or Isaac Lab package, even if the capability file is unchanged. This includes upgrades, downgrades, and changes to pinned Git revisions. Supply R5 evidence for every combination and R6 evidence for every property. Verify all R7 fields and operators, including units and conventions. |

### Startup checks

A reader is a program that uses the JSON file and its documented rules. CI uses an independent reader to check the commands.
The startup decision covers support and input validation. A command can still fail later when it loads assets or checks saved results.

The file gives each command's defaults, including task and variant settings from YAML, and the order in which overrides apply.
For each command, list the inputs it reads from recordings, profiles, and other overrides. State when each input is required.
The caller supplies the reader with the command options and those inputs.
After applying precedence and defaults, the command and reader reject missing required values.
The command and reader track the source of each resolved value, even when an override repeats a default.
Given the same inputs, the reader must reach the same startup decision without running SimScale.
For example, evaluation defaults to GPU 0 even when the charger task's YAML specifies CPU physics.

Report all independent errors together. If an unknown task prevents a role check, still report an invalid environment count.

The file flags decisions that depend on local assets. Startup checks use the resolved inputs and their sources.
The command and reader defer only checks that depend on whether local asset directories exist or what they contain.
Both identify the deferred checks and accept otherwise valid inputs without inspecting the assets.
The command applies each deferred check as soon as normal asset resolution supplies the missing information, before using the setting.
This can happen after Isaac Sim starts.

Each command rejects unsupported combinations and unknown names in the inputs it uses.

Evaluation applies the same startup checks for `--dry-run` and `--resume`, even when no pair needs work.
After these checks pass, the evaluator discovers local asset pairs. The reader neither performs this discovery nor inspects saved results.
If discovery fails, the evaluator reports the cause and exits with a nonzero code before starting workers. This also applies to dry runs.

A dry run prints the selected pairs and reports deferred capability checks without resolving them. It starts no workers.
With both `--dry-run` and `--resume`, the dry run takes precedence and skips saved-result checks.
With `--resume` alone, the evaluator checks whether saved results match the run.

If the teleoperation follower starts before a controller connects, at least one listed controller must support the resolved run.
Callers that know the controller use its specific answer. Checking a controller that connects after launch is outside R8.

#### Option requirements

List each command's prerequisites and conflicts that can be determined from the resolved inputs alone.
Enforce them before launch, even when randomization is off. These examples assume otherwise valid inputs.

- Manual annotation requires the Kit window. Reject `--headless` or an explicit visualizer list that omits `kit` in manual mode. Accept `--auto --headless`.
- Evaluation with `--record-video` requires `rgb` in the resolved observations. Reject `--observations proprioception` and accept `--observations rgb,proprioception` when recording video.

#### Object names

Always check asset roles against the selected task. After resolving all sources, reject missing required roles.
For example, the follower must reject `PutChargerInDrawer-v0` if only the charger resolves. The error names the missing `cabinet`.
These checks use role names alone. Under R10, a role that worked on the baseline must remain valid for that input.

For `PutPotOnCooktop-v0`, the asset roles are `pot` and `cooktop`.
Reject both `--asset mug=example` and `--asset Workstation=example`.
When an enabled property uses `domain_randomization.materials.per_object`, accept `Workstation` and reject `mug` for the pot task.
Ignore the mapping if all properties that use it are disabled.

Consider pot replay with `--enable_domain_randomization` and a profile that adds only `mug` to `per_object`.
These cases use the task defaults, which leave shader variation off.

- With no material options, defer the mapping check. Still reject `--asset mug=example`.
  Replay enables replacement if the repository's `assets/materials/` directory is present, even if empty. In that case, reject `mug`. If the directory is absent, ignore the mapping.
- Supplying `--materials_path` enables replacement by default. Reject `mug` before launch without inspecting the folder.
- With either `--enable_material_replacement` or `--enable_material_properties`, reject `mug` before launch.
- With `--disable_material_replacement` alone, ignore the mapping.

#### Environment counts

For each command, list the options and aliases that set the environment count, how the command selects the default, and which counts it allows for the resolved settings. Enforce these limits before launch even when randomization is off.

Replay defaults to one environment and `--replay_mode state`. The optional `--state_render_only` flag requires state mode.
Parse every `--batch_size` or `--num_envs` value as an integer. Apply the count limits only to the last value across both aliases.
For example, accept `--state_render_only --batch_size 0 --num_envs 4` as four environments. Reversing the two count options gives zero and must fail.

| Resolved replay options | Allowed environment counts |
| --- | --- |
| Action or state replay without `--state_render_only` | 1 |
| State replay with `--state_render_only` | Any positive integer |
| `--diagnostics_dir` | 1 |
| `--resume` | Greater than 1, with `--state_render_only` in state mode |

The count must satisfy every applicable row.
Reject `--resume` alone because it requires `--state_render_only` and more than one environment.
Report `--resume` and `--diagnostics_dir` as conflicting because no count satisfies both.
`--diagnostics_only` requires `--diagnostics_dir` and cannot be combined with `--state_render_only`.

#### Randomization

For each property, the file distinguishes controls that enable sampling from settings that only set bounds.
It lists the enabling values for each control. Apply the command's precedence rules first.
Command defaults, YAML settings (including task and variant settings), and values inherited from recordings are implicit.
Options supplied on the command line, task profiles, and other overrides supplied for this run are explicit.
Validate the resolved controls used to determine activation before deciding whether a property is enabled.
For example, a joint noise magnitude must be finite and nonnegative, even when annotation restores recorded joints.

An explicit control value requests sampling if it enables the property, even when it replaces another enabling value.
A range that only sets bounds never requests sampling by itself. Examples include the pot's `region_size` and `orientation_range_deg`.
An explicit shared switch requests each property whose other activation conditions hold. An inherited value alone never requests sampling.

Reject an explicit request if the sample cannot take effect in the scene or controller during an episode.
Decide from the resolved mode and settings, regardless of recording length.

- At episode start, count only samples still in effect after setup, resets, and initial state restoration. A discarded setup sample never counts.
- Measure that state just before the first control step or render-only replay frame. In teleoperation, measure after reset, before the follower steps, even if recording starts later.
- At each later update, count only samples that survive any state restoration at that update.

Scene changes count even when cameras are off and the recording contains no images.
A request for shader variation applies to the material as a whole. It does not require every shader to use every sampled parameter.

Validate the settings of each enabled property even if no sample takes effect.
Validate every other randomization setting the command uses, including defaults and ranges used to configure resets or compute scheduled poses.
For example, reject a pot `region_size` of `[0.38]` in replay. The reset uses this range even if replay later restores recorded poses.
Ignore only settings that neither configure the run nor request sampling.
Reject invalid forms, nonfinite numbers, values outside the allowed set or limits, missing prerequisites, and conflicts.
Apply the combination's limits and dependencies even when a default activates the property. Only explicit requests require a possible sampling event.

| Case | Expected decision with otherwise valid inputs |
| --- | --- |
| Replay or annotation restores recorded poses over inherited reset samples | Accept the run. The recording determines those poses, even if a profile sets the pot's `orientation_range_deg` to 30. |
| Annotation resets during setup, resets again for the episode, then restores recorded joints | Accept an inherited joint noise magnitude of `0.05` radians. Reject a profile that sets `config_overrides.kwargs.init_joint_pos_randomization` to any positive value, including `0.05` or `0.1` radians. Accept `0` because it fixes the joint offset at zero. |
| Teleoperation uses `--enable_pose_schedule` | Accept scheduled poses with no random offset. Validate the ranges used by the schedule. Reject a one-element `region_size` such as `[0.38]` or a nonfinite yaw range. |
| Teleoperation inherits lighting ranges | Ignore these unused defaults. The same rule applies to unused ranges of other disabled properties. |
| Generation saves only state and actions to HDF5 | Accept `--enable_domain_randomization --hdris_path maps` without `--save_lerobot` when sampling at reset, at 30-step intervals, or both. The same cases pass with RGB recording enabled. Reject the request if both reset and interval sampling are off. |
| Lighting is enabled | Require exactly two finite, nonnegative values in `dome_intensity_range`, lower bound first. Reject `[-1, 20]`, `[20, 1]`, and `[1, 2, 3]`. Accept `[300, 300]` as a fixed intensity. |

Lighting randomization requires both domain randomization and an environment map path. Otherwise ignore the lighting ranges.
When domain randomization is off, ignore the map path even if supplied on the command line.
R8 checks whether the path was supplied. It does not check whether the folder exists or contains usable maps.

Consider an explicit lighting request with a 30-step interval.

- Accept a 20-step action replay even with reset sampling off. The mode supports interval draws even though this recording ends before the first one.
- In render-only replay, reject the request when `randomize_on_reset` is false. No control steps occur, so an interval cannot trigger a draw.

The README recommends CPU physics for pot evaluation with held-out materials. The file marks this guidance as advisory.
Accept otherwise valid GPU runs with `--use-unseen-materials`, a custom material folder, or both.
The flag requests a split. It does not establish what the folder contains.

### Evidence for combinations

The baseline is the PR's merge base with its target branch.
Include the evidence required by R5, R6, R10, and R11 in the PR or link to it there.
For each run, record the revision, command, result, and simulator versions from that revision's `uv.lock`. Include the pinned Git revision for source dependencies.

R5, R6, and R11 require evidence for the proposed revision. Use the specified baseline for each comparison.
Reuse a prior run only if you document that its claim, inputs, relevant code, and dependencies are unchanged for the revision under test.
Compare the two lockfiles for the same platform and options, including all direct and indirect packages the run requires.
If the comparison is incomplete, repeat the run.

- **Supported.** A run on the revision under test completes at least one episode and writes the stage's normal output. Replay, annotation, generation, and evaluation must exit with code 0.
- **Teleoperation.** Use the controller's own client, with simulated device inputs if needed. The follower keeps running. Its run passes when the HDF5 file contains the saved episode.
- **Unsupported.** Cite a limiting code path or show a reproducible failure caused by the combination with otherwise valid inputs. A rejection by the capability check itself, missing assets, machine problems, or lack of testing cannot establish a restriction.

To investigate a prelaunch rejection, a focused test may exercise the underlying stage with the same resolved inputs and simulator versions.
Record the test command and outcome. This evidence rule also applies to property restrictions. A focused test cannot replace an R10 command comparison.

A combination is new only if the baseline lacked one of its names. Adding a file entry for existing names does not make the combination new.
To rule out a new combination, supply the limiting code path or a failing run on the proposed revision.
To rule out an existing combination, supply either form of evidence for both the baseline and the proposed revision. Documentation alone does not suffice.

#### Backward compatibility

Record the baseline of the first implementation PR in its description. R10 protects qualifying runs on that revision and on each PR's own baseline.
List the affected combinations, command modes, and output formats, including those that depend on changed shared code, settings, or packages. Check each distinct path even when several share one R4 combination.
For example, a change to shared replay logic requires separate checks for action replay, state replay with physics, and render-only replay.

R10 also protects successful commands that intentionally run no new episode with valid simulation inputs.
After successful pair discovery, evaluation `--dry-run` must still list the pairs and exit successfully without starting workers.
Evaluation `--resume` must also succeed without workers when all pairs have matching, complete results.
Neither case establishes R5 support.

For each applicable baseline, include these comparisons in the PR.

- Compare supported names, options, and defaults.
- For each affected path with a protected run, repeat at least one successful baseline command on the proposed revision. Require success on both revisions. Match inputs and seeds where supported. Use separate output directories and equivalent saved results for resumes.
- Compare output formats, including file layout, fields, types, shapes, units, and action order where applicable. Record the results. Sampled values may differ within the declared limits.
- Verify each new rejection separately. Show why the baseline run did not qualify or identify the R8 randomization rule it violates. A rejection cannot replace a required successful run.

A failure on a protected path, including after a simulator upgrade, is a regression. Regressions and missing evidence block release.

### Randomizable properties

The first version covers object position and yaw, starting joint positions, arm controller gains, materials, and lighting.

| Detail | Content |
| --- | --- |
| Setting | Each option and YAML path, its default, what activates or disables sampling, and the objects, arms, or joints it affects. |
| Value | The accepted form and number of values, including X and Y pairs and lower and upper bounds. The entry lists built-in choices and names the option for any user-supplied folder. |
| Meaning | What each number measures. For example, `region_size` gives the full width including the object's footprint. `position_range` gives the distance to either side of the center. `kp_scale` multiplies the nominal gain. |
| Unit | Each number's unit or a statement that it has none. |
| Limits | Minimum and maximum values, if any, and whether each endpoint is included. Range endpoints must be finite. The lower bound cannot exceed the upper bound. |
| Support | The combinations and options that let the stage use the sampled value under the [randomization rules](#randomization). Identify when recorded state replaces it and which targets use each parameter. |
| Exceptions | Each restricted value, the combinations it excludes, and whether and how commands can detect it before launch. |
| Dependencies | Required options and conflicting settings. An object cannot set both `region_size` and `position_range`. |
| Timing | When sampling occurs, including resets and changes within an episode. The entry names each option or setting that changes this behavior and explains each choice. The entry specifies which resets restart each interval and which environments share the counter. |
| Sharing | For allowed [environment counts](#environment-counts), whether the property is sampled separately for parallel environments. Environments in one simulator scene share the lighting, including every slot in a replay batch. Separate evaluation workers have independent scenes. |

An explicit reset is a call to reset the environment, including a setup call. An automatic reset occurs inside a control step.
Lighting intervals count control steps since the last explicit environment reset.
Each such reset restarts the scene's interval, including a partial reset during parallel generation.
With lighting enabled, `randomize_on_reset` controls whether an explicit reset also samples lighting.
Automatic episode resets during evaluation neither restart this interval nor trigger a lighting draw.
Replay resets once per episode when running singly and once per batch when running in parallel.

### Evidence for properties

Report runs for each affected combination that supports the property, including new uses of an existing property. Under R11, cover every supported use.
For teleoperation, one controller that supports the property suffices. One run can cover several properties.
A focused test may control reset timing in the actual stage with the same simulator versions.
Record the test command and results. R5 still requires a completed episode for each supported combination under review.

Record the values in effect at episode start and at each later update under the [randomization rules](#randomization). Separate logs suffice.
Every sampled value must match the configured bounds or allowed choices in the declared units.
For a derived value, apply the documented conversion first. For example, compare stiffness against the nominal gain times the scale bounds.
Two intensities of 100 and 200 fail for `[300, 1200]` even though they differ.

- For each supported sampling time, show a variable case and a fixed case. Observe at least two resets, scheduled sampling steps, or independent startups per case, as applicable.
- Log each draw and the value the stage applies, even when values repeat. Verify that each target receives every parameter it uses at the declared time. Check for missing or extra draws and updates.
- For each unused value, verify and record why the target does not use it. An unused draw cannot prove support. For example, SimScale skips the sampled index of refraction for OmniPBR. Verify it on a nonmetallic `UsdPreviewSurface` shader with `useSpecularWorkflow` set to 0.
- Enable lighting and set `randomize_interval_steps` to 30. Check each supported mode below.
  - In modes that advance physics, including state and action replay without `--state_render_only`, test reset sampling both on and off. Expect one intensity draw and application per scene at reset when enabled and none at reset when disabled. Count the first control step after the last reset before the episode as step 1. Run 60 control steps without another reset. In both cases, sample and apply intensity exactly once at step 30 and once at step 60, and at no other step.
  - In parallel generation, repeat both cases with two active environments. Reset just one after step 20 and continue counting through step 60 without further resets. The only interval draw and update for the scene must occur at step 50. At the partial reset, expect one shared intensity draw and update if reset sampling is on and none if it is off.
  - In evaluation, repeat with an automatic episode reset in one environment at step 20. With either reset sampling setting, expect no lighting change at that boundary. The scene must still sample and apply intensity once at step 30 and once at step 60, with no other interval updates.
  - For render-only replay, enable reset sampling. Render at least 60 frames after each reset in both single and batched replay. Verify one intensity draw and application per scene at reset and no interval draws or updates during those frames.
- The variable case must show at least two distinct values. If draws repeat, collect more observations. The fixed case must show the configured value every time.
- Zero joint noise and scheduled poses use fixed offsets. For the fixed joint case, verify zero offset from each affected joint's nominal reset position. For scheduled objects, verify the pose at reset matches the schedule with zero random offset. Both cases allow sampler calls with bounds `[0, 0]`. Log any such calls.
- For options that stop sampling altogether, repeat the observation and verify that the disabled draws and updates stop. Check that other sampling times still follow the configuration. If R8 rules out the run, verify the rejection instead. Check restored poses against the recording.
- When the selected options allow parallel environments, compare at least two active environments in the same scene to verify sharing.

For each new or changed limit, exception, or exclusion, identify the affected inputs and cite the constraint or demonstrate it with otherwise valid inputs.
Under R11, apply this check to every restriction, including unchanged ones. Verify the constraint on the proposed revision.
For each new randomization rejection, explain why the setting is invalid or why the explicit request cannot take effect. A recommendation alone cannot prohibit a working run.

### Agreement with the commands and settings

CI requires all of the following.

- Parse the file at the README path with a standard JSON parser. Verify that the independent reader stops on an unknown version and ignores an unknown field in a known version.
- When the baseline contains a capability file, check format changes against R2. For example, a field rename without a version increase must fail.
- All R3 names, including controllers, match their allowed inputs. Required roles match each stage and task. Device arguments, defaults, precedence, and compute mode mappings agree with the commands and settings.
- Environment counts agree with each command's options, aliases, defaults, and restrictions. Replay cases cover the default batch size, both flag names and their precedence, nonpositive counts, 1, and larger batches across replay modes, `--state_render_only`, diagnostics, and resume. Check these decisions with randomization off and on.
- Every R4 combination has exactly one answer. Every unsupported answer has a reason.
- R6 entries cover every available property. Check every detail in the property table against the commands and settings, including timing and sharing. Separate R6 runs verify simulator behavior.
- The R7 lists and all entry details match the fields and operators the commit can evaluate.
- For every combination, property, and option requirement, give the command and an independent reader the same inputs. Compare their startup decisions and lists of deferred checks. The reader uses the JSON file and its documented rules without running SimScale. Test each option conflict with valid and invalid inputs. Every shipped configuration passes for its supported uses.
- Compare reader and command decisions when a required recording or profile value is present, missing, or supplied by an override. Include an explicit value equal to the default.
- When the controller is unknown at startup, compare the follower and reader using the rule that at least one controller must support the run. Check each named controller's answer separately against R4.
- For pot replay, verify that the command and reader defer the mapping check when material library availability is unknown. Test the deferred check separately by simulating both directory states, present and absent. Cover the explicit material options and the invalid asset role.
- For `--batch_size 0 --diagnostics_only` without `--diagnostics_dir`, verify that one replay invocation reports both the invalid count and the missing directory option.
- Compare the reader and command on every R8 example and each rejection category a command can receive. Verify the exit code and error message for each rejection. Intercept simulator launch. Startup rejections must prevent launch. Accepted commands must reach it when simulation work remains.
- For evaluation, reject `--dry-run --num-envs 0` before starting any workers. Check that both `--dry-run` and `--resume` reject `--record-video --observations proprioception` even with results for every pair.
- Test evaluation `--dry-run` with and without `--resume`. For each case below, verify that the evaluator and reader accept the same otherwise valid inputs before discovery. No workers start and no saved results are checked.
  - With matching indices, expect the selected pairs and exit code 0.
  - With a missing category, an empty category, or mismatched indices under `--pairing by-index`, expect a diagnostic and a nonzero exit.
  - With the same mismatched indices and `--pairing cartesian`, expect every combination and exit code 0.
- For evaluation `--resume` without `--dry-run`, use the evaluator's existing checks to match saved results. Reject a seed mismatch. When all pairs have matching, complete results, exit with code 0 without workers. On a valid partial resume, start workers for every unfinished pair and skip the completed pairs.

### Conditions

- Each **state field** entry gives its name, value type, shape, unit, and reference frame. It names the robots, tasks, and objects or arms that provide it. Quaternion fields state their component order.
- Each **operator** entry gives its name, the number and types of its operands, its result type, and the limits of any parameter. If operands must have matching units, the entry says so.
