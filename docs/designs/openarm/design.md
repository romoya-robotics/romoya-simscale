# OpenArm design

[Product requirements](prd.md)

## Design

Extend [RobotSpec](../../../simscale/robot/spec.py) to share each task manager across robots.
Tasks declare base and Mimic IDs, roles, sets, scripts by robot, signals and scoring.
Load scene, control and kinematics after `launch_app()`.

Add `scripts/record_scripted.py --task ID --robot openarm --device cpu --seed 0 --output FILE` with one `--asset ROLE=PATH` per role.
In `simscale/configs` resolve `--robot` → recorded robot → YAM. Unnamed recordings imply YAM. Reject conflicts.
Merge defaults → task → variant → CLI. Each YAML layer applies base → mode → `robots.<name>` → its mode.
Deep-merge resolved `robot` over calibration YAML.
Validate in `schema.py`. Isolate YAM tuning and rest poses.

Before launch, dispatch or writes, check every selection, script, file, device and known width against [R1–R4 and R11](prd.md#requirements).
OpenArm requires declared sets, CPU physics (default) and GPU rendering. Reject GPU physics and show `--devices cpu` for evaluation or `--device cpu` elsewhere.

### Calibration

**R5 and R6 await maintainer approval.** Match the motion run and settings snapshot to the private approval record by full [reference revision](prd.md#scope) and SHA-256.
Compare settings exactly in source units and axes before conversion.

| Source | Compare for each task, variant and mode |
| --- | --- |
| Robot | Base and tool transforms, home, limits, finger travel, pad geometry, friction, force averaging, contact thresholds and blocked travel. |
| Dynamics | File hashes, simulator versions, masses, inertia, armature, gravity, solver, gains, limits, feedback, residuals, quantization and timing. |
| Cameras | Environment-relative top and hand-relative wrist poses, OpenGL axes, pinhole `fx, fy, cx, cy` in pixels at 640 × 480. |
| Tasks | Spawn ranges, schedules, mass, contacts, clamp, assists, thresholds and durations. Include pot offset and friction, mug assist friction and gain ranges, charger pads, cabinet physics and handle attachment. |

Keep SI units. Convert yaw degrees with `math.radians` and YAML WXYZ to Isaac Lab XYZW once.
Match independent conversions exactly at binary64 (settings) and binary32 (tensors).
Positive OpenArm durations use `max(1, round(seconds / 0.025))`. Preserve zero and YAM step counts.

After limits and grasp protection, send and record the clamped, unquantized command.
Implicit finger drives hold the new position target with zero target velocity and feedforward effort.
Explicit arms use zero solver gains. Reset affected histories and seed the previous endpoint from measured angles.
Let `Q` apply calibrated floor quantization per signal. Quantize gains once.
At 40 Hz compute `p = Q(previous)` and `v = Q((new - previous) / 0.025)`.
Set `f = Q(gravity(previous) + bounded_feedback(p, Q(q)))` and `r = residual(p)`. Save the unquantized new endpoint.
Hold for 25 physics steps of 1 ms. Each uses live, unquantized angles `q` and velocities `dq` for torque `clip(Kp*(p-q) + Kd*(v-dq) + f, -limit, limit) + r`.

### Capture and resume

Pair each command with its pre-action measurements. State replay restores every scene. Action replay restores once and exports live readings and outcome.
Require `trim_start + trim_end < length`. Export `[trim_start:length - trim_end]`, casting without rescaling. Apply [dataset checks](prd.md#dataset-checks-for-r9-and-r14-through-r17). Decode every video.

Validate even finished runs before launch or writes. Reject unverifiable resumes. Ignore only display and logging preferences.
For legacy replay and evaluation, recheck original evidence and all additions every time.
After validation, record each such attempt in `attempts/<id>/resume.json` with legacy origin, run fields and selection. Commit each output with its hash.

- [Replay resume](prd.md#resuming-replay-for-r15) requires render-only state mode with batch size > 1, identical input bytes and ordered episode IDs.
- [Generation](prd.md#resuming-generation-for-r15) checks trims, pairs and original seed before recovery or seed derivation. On first accepted legacy resume store verified metadata, pair evidence and original or adopted target for subsequent checks.
- [Evaluation](prd.md#resuming-evaluation-for-r10-and-r14) verifies each signature and hashes of loaded code, settings, checkpoint and preprocessing files before dispatch and at load. Restart interrupted selections in fresh directories. Preserve results and videos. Reject wrong widths before inference or application without publishing results or summary.

## Data types

| Record | Fields |
| --- | --- |
| RobotSpec | Name, physics devices, recording methods, rate, cameras, declaration requirement and ordered arms with named articulation, joints, limits, fingers, pads and tool. OpenArm shares one articulation. |
| Action and policy state | YAM keeps 14 columns. OpenArm uses 16. For `openarm_left_` then `openarm_right_`, append `joint1`, `joint2`, `joint3`, `joint4`, `joint5`, `joint6`, `joint7` (rad), then `finger_joint1` (m, zero closed). Always mirror the applied target to `finger_joint2`. |
| Protected grasp | Cap closure from open at measured closure plus `gripper_grasp_clamp_extra` (m), within travel. |
| Dataset | Store `robot` (`yam` or `openarm`) in HDF5 `/data` attributes and LeRobot `meta/info.json`. Preserve YAM `robot_type`. OpenArm requires `robot_type=bimanual_openarm` and 40 fps. Derive R7 labels and slices. |
| Pre-action | HDF5 episode `obs/` and LeRobot `observation.` fields `tool_pose[2,7]` (environment XYZ meters, unit XYZW) and `pad_gap_m[2]` from both fingers, float32, left first. Use the same prefixes for `ee_tcp`. Follow [Quest R11–R14](../quest-teleoperation/prd.md#requirements) and [pipeline R7](../pipeline-integration/prd.md#episodes). |
| Run | New runs start with root `resume.json` containing version, unique `run_id`, robot, task ID, input and asset hashes, settings, original seed, physics, environment layout, cameras, renderer, rate, trims and workflow fields above. Generation adds Mimic ID, formats and target. |
| [Legacy evidence](prd.md#legacy-runs-for-r10-r14-and-r15) | `--legacy-evidence FILE` supplies JSON per selection with pre-support revision, command, settings, logs and original input hashes. Match logs by run ID or original path and always verify independent SHA-256 hashes of immutable episode data or attempt files. |
| Pair | Match order, retained values and string `trial_id` across HDF5 episode attributes and LeRobot episode rows. For legacy episodes require an independent ordered record binding both episode hashes. |

## Risks

| Risk | Impact | Mitigation |
| --- | --- | --- |
| Missing approval | Blocks W9 and dependents. | Keep reference evidence private. Distribute only cleared calibration under `simscale/configs/robot/`. |
| Missing rights or files | Blocks release or startup. | Before publishing any file, require manifest entries for rights holder approval, license, SHA-256 and public source per version. Report every mismatch and remedy before OpenArm launch. |
| Shared indexing error | Both exports agree incorrectly. | Independently read named joints and copy action manager inputs. Run corruption tests. |

## Work items

Submit [one PR per row](../../agents/workflow.md). Document each change in the README and [capabilities](../capability-file/prd.md).
Test mapped cases on fixtures, then available tasks. For every shared code change, run the affected R14 checks.

| Item | Change | Requirements | Depends on |
| --- | --- | --- | --- |
| W1 | Freeze YAM inputs and results externally. Start the verification runner. | R14 | None |
| W2 | Validate release manifests and installed files. | R12, R13 | W1 |
| W3 | Define layouts, declarations and startup checks. | R1, R3, R4, R11 | W2 |
| W4 | Resolve scene, actions and observations by name. | R1, R14, R17 | W3 |
| W5 | Record synchronized steps and robot metadata. | R2, R7, R9, R14 | W4 |
| W6 | Verify runs and legacy evidence. | R3, R10, R15 | W5 |
| W7 | Implement both replay paths and resume checks. | R15, R16 | W6 |
| W8 | Verify pairs and recover generation. | R9, R15 | W6 |
| W9 | Publish versioned assets and calibration. Bind model, cameras and contacts. | R6, R8, R12, R13 | W4, reference and rights approval |
| W10 | Implement calibrated drives, resets and Mimic kinematics. | R5, R6, R17 | W9 |
| W11 | Add scripted recording, pot overrides, script and signals. | R1, R4, R6, R8, R9, R16 | W7, W8, W10 |
| W12 | Add mug overrides, script and signals. | R1, R4, R6, R8, R9, R16 | W11 |
| W13 | Add charger overrides, script and signals. | R1, R4, R6, R8, R9, R16 | W12 |
| W14 | Check widths, scoring and evaluation resume. | R10, R14 | W13 |
| W15 | Test both extensions and rerun every suite. | R14, R17 | W14 |

## Verification

All suites are planned. From the repo root with external `UV_PROJECT_ENVIRONMENT`, run
`uv run --locked scripts/check_openarm.py SUITE "$CASE"`.
In the external `$CASE` directory, read `assets/<task-id>/`, `fixtures/`, `reference/` and `baseline/`. Write to `output/<run-id>/`.
Cover every [PRD case](prd.md#requirements), defaulting to seed 0 and CPU physics.

| Requirements | Suite | Expected result |
| --- | --- | --- |
| R1, R2, R3, R11 | `startup` | Scripted recording, replay, annotation, generation and evaluation agree on robot and metadata. `launch_follower.py` accepts YAM and rejects OpenArm with directions to scripted recording. Invalid requests fail before launch or writes. |
| R4, R8 | `reset` | Every set and seed passes contact and visibility checks. |
| R5, R6 | `reference` | Match settings and initial state. Replay contact-free with a distinct profile per joint and gripper. Move ≥ 0.1 rad per joint and ≥ 10 mm per finger. Hold for 400 control intervals (10 s). At each control step allow ≤ 0.01 rad per joint, 1 mm per finger (all four) and 2 mm Euclidean error per tool. |
| R7, R9, R16 | `data` | Per task, record and annotate one success. Both untrimmed replays pass. Generate ten distinct successes in matching order with three synchronized 40 Hz videos. |
| R10 | `policy` | Widths, outcomes, scores and resumed counts match. |
| R12, R13 | `release` | Clean public install works. Block unapproved publication and incorrect versions. YAM needs no OpenArm files. |
| R14 | `yam` | All [baseline comparisons](prd.md#yam-regression-checks-for-r14) pass. Inconclusive results block release. |
| R15 | `resume` | New and legacy runs retain completed episodes across interruptions. Reject mismatches without writes. |
| R17 | `extend` | Both [extensions](prd.md#extension-check-for-r17) pass without shared or robot edits. |

### Reset and episode checks

Share these [sets](../../../README.md#task-asset-roles) across base and Mimic IDs. Run each with every integer seed 0–19 without substitution.

| Task | Supported pairs |
| --- | --- |
| Pot | `cooking_pot_000000` and `induction_cooktop_000000`. Also match suffixes `000000` and `000003` across `Pot_eval` and `Cooktop_eval`. |
| Mug | `mug_teacup_000000` and `mug_tree_000000`. |
| Charger | `charger_000000` and `two_drawer_cabinet_000000`. |

Resume pot evaluation with only `000000` and `000003`. Adding `000004` must reject the whole OpenArm request.
Require zero robot contacts with table or objects at reset. At 640 × 480 require ≥ 64 visible mask pixels per finger in its wrist view and per gripper and object overhead.
For R9, including R15 resumes, check spawn ranges. Compare the ten generated starts and their source pairwise. Require an object displacement > 0.001 m or shortest rotation > 0.001 rad in environment coordinates.

Reconstruct each arm's configured Mimic signals independently from contacts, poses and commands.
Latch each event at its first qualifying zero-based pre-action index after its prerequisites.
For OpenArm motion compare step `i` with `max(first eligible step, i - 40)` unless specified. Moves are minimum Euclidean tool displacements unless directed.

- **Pot.** Left grasp → right moves 4 cm → both grasp → both lift pot bottom ≥ 5 cm above cooktop → pot center > 5 cm above cooktop center and < 10 cm away in XY → neither gripper grasps the pot → wait 1 s.
- **Mug.** Left grasp → lift > 5 cm → right moves 4 cm → both grasp → right alone holds mug > 5 cm above initial height → same hold with left tool > 16 cm from mug origin → right moves 2 cm → left moves 2 cm → right moves ≥ 1 cm along environment +X with right `joint2` increasing over the same window → height and XY checks below with right released → wait 0.5 s. Also mark one step after the left move, right advance and wait.
- **Charger.** Left grasp → held lift > 3 cm → right moves 4 cm → drawer opens > 5 cm → held charger inside open drawer XY bounds → placement meets height and stability checks below without left grasp at `i` → drawer travel decreases ≥ 1 cm → all closed with charger placed → right release. Mark the step after lift. Detect left tool motion ≥ 2 cm from drawer opening while grasping. Mark each release (left after drawer opening, right after closure) at the first step where that finger’s `command[i] - command[i - 1] ≥ 1 mm`. Mark another boundary 1 s after each release.

Generated episodes require simulator success, both grippers released and upward support force > 0 N before reset.

| Support | Final geometry |
| --- | --- |
| Cooktop | Pot stacked height error < 2 cm, tilt < 0.2 rad, XY distance below the larger footprint half-diagonal. |
| Tree | After handover, mug height > table + half mug height + 5 cm, XY distance < max(tree half-diagonal, 10 cm), height drift < 3 cm over 1 s. |
| Drawer floor | Charger center inside drawer-local cavity, > 5 mm above initial height and below cabinet top. Height range ≤ 2 cm over frames `i-39` through `i`. Every absolute drawer displacement < 3 cm. |

Uniquely mark frames in every test view. Encode independent pre-action images identically. Require a unique minimum mean absolute RGB error at the matching decoded frame. Reject a one-frame wrist shift even after recovery.

### Policy and YAM fixtures

Run dual-robot `ScriptedOutcomes` with named joints, object poses, checkpoint and preprocessing file at seed 0.
Test success, then a fall off the table after pickup, then timeout. For timeout, hold after pickup (pot), handover (mug) or opening (charger).
Expected `q_score` values are pot `(1,0,0)`, mug `(1,0,0.5)`, charger `(1,0.3,0.7)`. Test asymmetric commands separately.

W1 freezes revision, hashed inputs, hardware, software, settings and outcomes.
Run YAM pot, mug, charger in order, one environment, CPU then GPU for action replay and evaluation. Test other workflows in each supported mode.
Follow R14 for repetitions, controls and tolerances.
