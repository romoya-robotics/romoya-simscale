# OpenArm design

[Product requirements](prd.md)

## Design

Extend [RobotSpec](../../../simscale/robot/spec.py) so one task manager serves both robots.
Task packages register base and Mimic IDs, roles, allowed sets, scripts by robot, signals and scoring.
Load robot-specific scene, control and kinematics code after `launch_app()`.

Add `scripts/record_scripted.py` with `--task`, repeated `--asset ROLE=PATH`, `--robot`, `--device`, `--seed` and `--output` for a new HDF5 file.
Share one resolver in `simscale/configs` with the follower, replay, annotation, generation and evaluation.
Use `--robot` when supplied. Otherwise use the recorded robot or default to YAM. Treat unnamed inputs as YAM and reject conflicts.
Apply robot overrides after each task and variant mode layer, then CLI overrides. Validate in `schema.py`.
Isolate YAM gains, gravity overrides and six-joint rest poses.

Before workers, simulation or writes, check every selection, script, device, file and declared or saved width against [R1 through R4 and R11](prd.md#requirements).
OpenArm requires declared sets and GPU rendering. Default to CPU physics and reject GPU physics. Show `--devices cpu` for evaluation or `--device cpu` elsewhere.
Reject OpenArm in the follower and point to scripted recording.

### Calibration and reference

**Reference approval pending.** Keep the full `155c905` commit ID and source settings in the private design record.
Require maintainer approval tied to SHA-256 hashes of the motion run and settings snapshot before testing. Match each artifact's full commit and settings to that record.

Compare source values and conventions exactly before conversion, including inherited settings for each task, variant and mode.

| Source under `simscale/` | Snapshot fields |
| --- | --- |
| `configs/robot/openarm.yaml` | Base and tool poses, home angles, limits, finger travel, pad geometry, friction, force averaging, contact thresholds and blocked travel. |
| Model and controller | File hashes, simulator versions, masses, inertia, armature, gravity, solver, drive profile, gains, effort limits, feedback, residuals and timing. |
| Cameras | Environment-relative top and hand-relative wrist poses, OpenGL axes and pinhole `fx, fy, cx, cy` in pixels at 640 × 480. |
| `configs/tasks/` | Spawn bounds, schedules, masses, contacts, clamp, assists, thresholds and durations. Check pot offset and friction ranges, mug assist friction and gain randomization, charger pad checks, cabinet physics and handle attachment. |

Keep meters, radians, seconds and SI drive units. Use `math.radians` for yaw degrees. Reorder YAML WXYZ to Isaac Lab XYZW once.
Compare independent conversions exactly at binary64 for settings and binary32 for simulation tensors.
Use `max(1, round(seconds / 0.025))` for positive OpenArm durations. Preserve zero delays and YAM step counts.

Use explicit arm drives with zero solver gains and implicit finger drives. On reset, clear only affected histories and seed the previous endpoint with actual joint positions.
At each 40 Hz boundary, update feedback, gravity compensation and residuals.
Hold these terms, the previous position target and velocity `(new - previous) / 0.025` for 25 CPU PhysX steps of 1 ms.
Apply calibrated quantization at the boundary. Each substep recomputes motor torque from live positions and velocities, clips it, then adds the residual.

### Capture and resume

Pair each pre-action scene with the command sent after clamping. State replay restores each scene. Render-only replay skips physics.
Action replay restores once and exports live readings, applied commands and actual outcome.
Export steps `[trim_start:length - trim_end]` in order, one frame per step. Reject empty slices. Cast to the destination type without rescaling.
Decode every video and apply the [dataset checks](prd.md#dataset-checks-for-r9-and-r14-through-r17).

Validate the entire run before resume, even if complete. Make no writes until all checks pass. Ignore only display and logging preferences.
Reject conflicts, unknown origin or damaged metadata. Recheck legacy evidence on every replay and evaluation resume, including restarted selections.

- Replay resume requires `--replay_mode state --state_render_only`, batch size above one, identical source bytes and ordered episode IDs.
- Generation reuses or checks the original seed before deriving the continuation seed. Check every trim and pair before repair or quarantine. Follow [R15](prd.md#resuming-generation-for-r15) for target adoption and recovery.
- Evaluation verifies the original signature and hashes of loaded code, configuration, checkpoint and preprocessing files before dispatch. Recheck at load. Restart interrupted selections in new directories. Keep prior videos and completed results. Abort width mismatches before inference or application without publishing a result or summary.

## Data types

| Record | Fields and conventions |
| --- | --- |
| RobotSpec | Name, modes, rate, cameras, declaration requirement and ordered arms. Each maps to an articulation, joints, fingers, limits, pads and tool. Resolve indices by name. OpenArm shares one articulation. |
| Action and policy state | OpenArm has 16 columns. For `openarm_left_` then `openarm_right_`, append `joint1`, `joint2`, `joint3`, `joint4`, `joint5`, `joint6`, `joint7` in radians and `finger_joint1` in meters. Zero means closed. YAM keeps 14 columns. |
| Protected grasp | Limit closure to measured closure plus `gripper_grasp_clamp_extra` meters, bounded by full travel. Measure closure from open toward closed. Mirror the applied OpenArm target to `finger_joint2`. |
| Dataset | Store `yam` or `openarm` in HDF5 `/data` attribute `robot` and LeRobot `meta/info.json` field `robot`. Preserve `robot_type`. Derive R7 labels and slices from the layout. Reject OpenArm rates other than 40 fps before export. |
| Pre-action measurements | Store both tool poses and gaps measured from both fingers separately from policy and restoration state. Use [Quest R11 through R14](../quest-teleoperation/prd.md#requirements) and [pipeline R7](../pipeline-integration/prd.md#episodes). |
| Run | Before the first attempt persist a version and run ID independent of robot metadata. Save robot, task ID, SHA-256 input and asset hashes, resolved settings, original seed, physics, environment layout, cameras, renderer, rate, trims and workflow fields above. Generation adds Mimic ID, formats and target. |
| [Legacy evidence](prd.md#legacy-runs-for-r10-r14-and-r15) | Replay, generation and evaluation accept `--legacy-evidence FILE`. JSON entries contain `selection`, pre-support `revision`, `command`, `settings`, `logs`, `input_sha256` and `output_sha256` by file. Match original logs by run ID or original path plus recorded hashes. |
| Pair | Write one unique trial ID to the HDF5 episode and LeRobot episode row. Match order, IDs, retained actions and states. For legacy pairs require an independent ordered log binding both episode hashes. |

## Risks

| Risk | Impact | Mitigation |
| --- | --- | --- |
| Missing approval | R5 and R6 blocked. | Proceed with W3 and W4 independently. Keep private calibration out of public files. |
| Missing rights | Release blocked. | Before publication verify each version, SHA-256, public source, license and rights holder approval in the release manifest. Include calibration and reference data. Check all required files before OpenArm startup and list all mismatches and remedies. |
| Wrong joint order | Both exports agree on wrong values. | Independently read named joints and copy action manager inputs. Run the PRD corruption tests. |

## Work items

Submit [one PR per row](../../agents/workflow.md) with tests. Update the README and [capabilities](../capability-file/prd.md) with each supported change.

| Item | Change | Requirements | Depends on |
| --- | --- | --- | --- |
| W1 | Freeze YAM fixtures and baseline results. Add the verification runner. | R14 | None |
| W2 | Validate release files and reference evidence. | R5, R6, R12, R13 | W1, reference approval |
| W3 | Define robot layouts, task declarations and startup checks. | R1, R3, R4, R11 | W1 |
| W4 | Drive scenes, actions, observations and Mimic kinematics from the layout. | R1, R14, R17 | W3 |
| W5 | Add calibrated arm drives and reset handling. | R5, R6 | W2, W4 |
| W6 | Bind model, cameras, contacts and task overrides. | R4, R6, R8 | W5 |
| W7 | Record synchronized steps and export robot metadata. | R2, R7, R9, R14 | W4 |
| W8 | Validate run identity and legacy evidence. | R3, R10, R15 | W7 |
| W9 | Implement both replay paths and resume checks. | R15, R16 | W8 |
| W10 | Verify paired generation and recover interrupted writes. | R9, R15 | W8 |
| W11 | Add scripted recording. Script and annotate pot placement. | R1, R9, R16 | W6, W9, W10 |
| W12 | Script and annotate mug handover. | R1, R9, R16 | W11 |
| W13 | Script and annotate charger placement. | R1, R9, R16 | W12 |
| W14 | Check policy widths, scoring and evaluation resume. | R10, R14 | W13 |
| W15 | Exercise both extension fixtures and rerun every suite. | R14, R17 | W14 |

## Verification

All tests are planned. Run `uv run --locked scripts/check_openarm.py SUITE CASE` from the repo root with an external `UV_PROJECT_ENVIRONMENT`.
`CASE` is JSON with absolute paths for `asset_roots` by task, `fixtures`, `baseline` and a fresh `output`.
Run all three tasks. Pass seed 0 and CPU physics unless a case specifies otherwise. Test omitted options separately.
Each suite includes all positive and negative cases for its [requirements](prd.md#requirements).

| Requirement | Test command (`SUITE`) | Expected result |
| --- | --- | --- |
| R1, R2, R3, R11 | `startup` | All five workflows resolve the same robot. Invalid requests fail before startup or writes. |
| R4, R8 | `reset` | Every set and seed passes contact and visibility checks below. Reject the whole mixed evaluation request. |
| R5, R6 | `reference` | Match settings first. Replay approved actions from the same initial state. Require no contacts and distinct motions per independent control. Require measured excursions of at least 0.1 rad per joint and 10 mm per finger. Include 400 final hold steps. At every step allow ≤ 0.01 rad per joint, 1 mm per finger and 2 mm Euclidean error per tool. |
| R7, R9, R16 | `data` | Per task, record and annotate one success. State replay matches every source step. Action replay succeeds without trimming. Verify ten distinct successes in identical order and all three synchronized 40 Hz videos. |
| R10 | `policy` | Count each outcome once. Check both widths independently and repeat all resume cases. |
| R12, R13 | `release` | A clean public install works. Reject unapproved files before publication and wrong versions before launch. YAM runs without OpenArm files. |
| R14 | `yam` | All [baseline comparisons](prd.md#yam-regression-checks-for-r14) pass. Inconclusive results block release. |
| R15 | `resume` | Preserve completed episodes. Reject mismatches without writes. Recover only missing work, including repeated interruptions. |
| R17 | `extend` | Both [extension tests](prd.md#extension-check-for-r17) pass without shared or robot edits. |

### Reset and episode checks

Declare these sets once per task for both IDs. Use [published categories](../../../README.md#task-asset-roles) unless specified.

| Task | Supported pairs in role order |
| --- | --- |
| Pot | `cooking_pot_000000` and `induction_cooktop_000000`. Also support the bundled `Pot_eval` and `Cooktop_eval` pairs with matching suffixes `000000` and `000003`. |
| Mug | `mug_teacup_000000` and `mug_tree_000000`. |
| Charger | `charger_000000` and `two_drawer_cabinet_000000`. |

Use every integer seed from 0 through 19 for every pair. Never replace a failure.
Require zero robot contacts with the table or objects. At 640 × 480 require at least 64 visible instance-mask pixels per finger in its wrist view and per gripper and object in the top view.
Check generated poses against reset ranges. Compare all starts pairwise, including the source.
Require an object displacement above 0.001 m or shortest rotation above 0.001 rad in environment coordinates.

Independently reconstruct each arm's events from raw contacts, poses and commands.
Freeze the linked event predicates and prerequisites at W1. Substitute the configured tool for `link_6` and use one-second motion windows.
Latch the first qualifying pre-action sample at its zero-based action index. Require prerequisites on earlier steps.
Restart rolling windows when eligible. Use the configured opening direction for release deltas in meters.

Before reset, require simulator success, release by both grippers and the checks below. Confirm support by upward contact force > 0 N.

| Events and prerequisites | Final state |
| --- | --- |
| [Pot](../../../simscale/envs/mimic/put_pot_on_cooktop_mimic_env.py) | Cooktop supports pot. Stacked height error < 2 cm, tilt < 0.2 rad and XY distance below the larger footprint half-diagonal. |
| [Mug](../../../simscale/envs/mimic/hang_mug_on_tree_mimic_env.py) | After handover the tree supports the mug. Center height > table height + half mug height + 5 cm. XY distance < max(tree half-diagonal, 10 cm). Height drift < 3 cm over 1 s. |
| [Charger](../../../simscale/envs/mimic/put_charger_in_drawer_mimic_env.py) | Drawer floor supports charger. Center inside drawer cavity in drawer coordinates, > 5 mm above initial height and below cabinet top. Height range ≤ 2 cm over 1 s. Every absolute drawer displacement < 3 cm. |

For the alignment fixture, show a unique step marker in every view. Independently capture each pre-action image and encode with identical settings.
Require the correct decoded reference to minimize mean absolute RGB error uniquely. A one-frame wrist shift must fail even after recovery.

### Policy and YAM regression fixtures

Use a dual-robot `ScriptedOutcomes` policy with named joints, object poses, a target checkpoint and a preprocessing file.
At seed 0 run success, drop off the table just after pickup, then timeout. For timeout hold the pot after pickup, the mug after handover and the charger after opening.
Expected `q_score` triples are pot `(1, 0, 0)`, mug `(1, 0, 0.5)` and charger `(1, 0.3, 0.7)`.
Charger placement earns the last 0.3 before closure. Success also requires closure.
Use both bundled pot pairs for evaluation resume. Test asymmetric commands separately.

At W1 freeze the baseline commit, inputs, hardware, software, settings and expected outcomes.
For YAM, run pot, mug and charger in order, CPU then GPU, one environment, seed 0. Test action replay and evaluation in both modes. Test other workflows in each supported mode.
Run five baseline replays, freeze tolerances, run the sixth control, then the candidate. Follow R14 for repeats, double annotation and five baseline evaluations.
