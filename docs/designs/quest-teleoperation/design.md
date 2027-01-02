# Quest 3 teleoperation design

[Product requirements](prd.md)

## Design

Pair each applied action with its pre-action state. Render all three dataset cameras later to keep recording responsive.

### Control

`scripts/teleop_quest.py` starts CloudXR and calls `launch_app()` for one environment. Show status and recovery instructions locally or over WebRTC. Use [OpenArm](../openarm/prd.md#requirements) at 40 Hz with CPU physics and GPU rendering. Keep YAM at 30 Hz.

In `simscale/teleoperation/quest/`, process live or synthetic input before physics. Apply [R5](prd.md#control) to new presses only. Ignore simultaneous **B** and **X** until both release. Warn and continue recording.

- Fix the tracking frame at setup. Map the headset's horizontal heading, left and up to environment +X, +Y and +Z. Log grip poses in this frame.
- Ignore grips held at start until release. Each fresh squeeze anchors that controller and its measured link. Apply displacement and relative rotation in the fixed frame at unit scale. Release holds the current pose.
- Advance a joint reference from engagement using position-first damped least squares. Shorten increments to respect joint bounds and exclusion zones (rad), joint speed (rad/s) and link speeds (m/s and rad/s). Forward kinematics defines the reachable target. Correct measured pose error within the same limits.
- Seed each trigger at start and recovery. Independently of grip, close on crossing above 0.6 and open on crossing below 0.4. Clamp further closing on grasp using the robot's closing direction.
- Tracking loss holds that side's last applied targets, including the gripper. Pause or disconnect holds both sides. Ignore paused presses through release. Require active tracking, an active session and released grip to rearm. Render without stepping while idle, paused or disconnected.

### Recording

Right **A** starts from idle. Capture feedback, copy the final action at the action manager, then step physics. Cache the resulting state and task result. Success and timeouts never end recording. Terminal failure forces discard and reset. Show the reason.

Right **B** selects the last completed step and its result. Reject empty attempts. Require success unless `--save-failures` is set.
Stage a temporary HDF5 file in the session's new directory. Close, validate and sync it. Publish by atomic rename without replacement before displaying its ID.
Left **X** discards. Reset after a completed save or discard. If a save fails or is rejected, show why in the viewport and keep recording. Each new **B** press sets a new cutoff.

The [pipeline](../pipeline-integration/prd.md#episodes) validates rendered attempts before offering Redo and Cancel. Only valid attempts also allow Save and Scale.

### Replay and generation

Extend `scripts/replay_data.py` to accept a session directory or file. Export all saved Quest IDs untrimmed by default or select `--episode_ids`. Never modify sources. Stop on restore failure with episode ID and step.

| Mode | Behavior |
| --- | --- |
| State | Restore settings, randomization and each pre-action state. Use `ReplayTimeline.before_action(i)` for legacy timing. Refresh transforms and cameras. Remeasure both links even for old recordings. Quest export uses `--state_render_only` without physics and preserves source joints, actions and labels. |
| Action | Restore once. Apply all actions without automatic resets. Latch terminal failure. Export live pre-action observations, applied targets and the replay outcome separately. |
| Controller | Reject mismatched settings by name before step zero. Run the same deterministic controller and clamp on logged inputs and feedback without physics or headset. Report the first step whose action bytes differ. |

For verified legacy resumes, backfill missing measurements in a staged LeRobot copy from source or paired HDF5 states at retained indices. Rebuild metadata, verify preserved values and videos, then atomically exchange directories. Append only missing episodes.

Annotate each [eligible](prd.md#scope) Quest success independently. Check ordered rising edges, required final signals and source windows per arm. Include pot retreat after both releases, both charger retreats and the mug's post-hang gates. Report every skipped ID and reason, including failures. Generate only from accepted annotations.

## Data types

| Record | Fields |
| --- | --- |
| Quest `<id>.hdf5` | Number files per session. Store `success` on `data/demo_0`. Include initial scene and controller state, settings, seed and ordered ticks with both grip poses, squeezes, triggers, buttons and tracking events. Include pauses and disconnects between steps. |
| Quest step `i` | Tick index, simulation time and interval (s), lossless feedback (joints, fingers, link poses, Jacobians, grasp flags and bounds), applied action and post-action `states[i]`. Mark timing explicitly. Use `initial_state` for frame zero and `states[i-1]` thereafter. |
| Poses | Add `obs/eef_pose` before each action in teleoperation, scripted, annotated and generated HDF5 files and `observation.eef_pose` to every LeRobot export. Store 14 floats, left then right. Each configured link contributes environment-relative XYZ (m) and unit XYZW. Negate quaternions with negative dot product against the previous sample per arm and episode. Name components, units and links in metadata. |
| LeRobot | Add `observation.pad_gap_m` measured from both pads per side. Timestamp measurements and `top_rgb`, `left_rgb`, `right_rgb` together. Preserve existing fields and policy layouts (YAM 14, OpenArm 16, radians and meters). Add source ID and success to `meta/episodes.jsonl`. |

## Risks

| Risk | Impact | Mitigation |
| --- | --- | --- |
| Stale images | Wrong action pairing | Verify visual step markers in each camera. |
| Interrupted save | Missing replay inputs | Embed the trace in the episode. Ignore temporary files on restart. |

## Work items

Build on OpenArm support. Include tests. Document setup, control settings, annotation checks, save timing and export commands in the README. Update [capabilities](../capability-file/prd.md) with each new combination.

| Item | Change | Requirements | Depends on |
| --- | --- | --- | --- |
| W1 | Share pre-step measurements across HDF5 recorders. | R11-R14 | None |
| W2 | Extend LeRobot fields and metadata. | R10-R14 | W1 |
| W3 | Align both simulator replay modes and legacy inputs. | R10-R15 | W2 |
| W4 | Upgrade verified legacy exports on resume. | R14, R15 | W3 |
| W5 | Handle session events and independent grips. | R2-R7 | None |
| W6 | Implement bounded inverse kinematics and the shared clamp. | R2-R4, R8 | W5 |
| W7 | Capture feedback and replay inputs offline. | R11, R16 | W6 |
| W8 | Publish episodes and read sessions by ID. | R5-R7, R10, R17 | W4, W7 |
| W9 | Filter annotation and generation inputs. | R15 | W8 |
| W10 | Connect CloudXR, show status and check live control. | R1-R9, R15-R17 | W9 |

## Verification

All tests are planned. Set `UV_PROJECT_ENVIRONMENT` to an absolute path outside the checkout. Run `uv run --locked scripts/check_quest.py SUITE --seed 0 --device cpu` for each applicable pair. Repeat supported GPU cases with `--device cuda:0`.

| Requirement | Test command (`SUITE`) | Expected result |
| --- | --- | --- |
| R1-R4, R8 | `control` | Head turns preserve axes. Check both grips, trigger edges, holds and recovery. Overreach respects limits. One simulated second after the target stops, contact-free error is at most 10 mm and 5 degrees. |
| R5-R7, R17 | `save` | Check conflicts, empty saves, retries, terminal failure and exits around rename. Only complete saves survive. Verify R10 and R16 for every confirmed ID. |
| R9 | `live` | Default OpenArm pot recording with Quest 3, AMD Ryzen 9 9900X3D and NVIDIA GeForce RTX 5090 completes at least 2,280 steps in 60 wall-clock seconds excluding pauses. |
| R10-R13 | `frames` | Decode every view. Match steps, endpoints, timestamps, labels and independent action readings. Check unit norms and adjacent dots per arm and episode. Reject negative dots and shifted frames. Forward kinematics from recorded joints agrees within 1 mm and 0.5 degrees. |
| R14, R15 | `compatibility` | Check every writer and legacy workflow. Resume populated replay and generation twice without changes to completed values or videos. Vary replay outcomes. Identify missing states by episode and step. Exclude failures and incomplete successes from generation. |
| R16 | `controller` | Match every bit. Separately change one setting and one action. Identify the setting before replay and the first divergent step. |
