# Quest 3 teleoperation design

[Product requirements](prd.md)

## Design

Pair each applied action with its pre-action state. Render all three dataset cameras later to keep recording responsive.

### Control

`scripts/teleop_quest.py` starts CloudXR and one environment via `launch_app()`. Show status and recovery locally or over WebRTC. Use 30 Hz for YAM and 40 Hz with CPU physics and GPU rendering for [OpenArm](../openarm/prd.md#requirements).

Process live or synthetic input in `simscale/teleoperation/quest/` before physics. Follow [R5](prd.md#control) on press edges. Simultaneous **B** and **X** warn the operator to release both. Ignore both until then and keep recording.

- At setup, map the headset's horizontal heading, left and up to environment +X, +Y and +Z. Keep the map fixed across head turns. On recenter or reference-space change, hold both sides before accepting new poses. Rebuild and log the map before rearming, including on reconnect.
- Ignore grips held at start until released. Each fresh squeeze anchors that controller and measured link. Seed the joint reference from measured joints. Add the controller displacement to the anchored link position at unit scale. For rotations from local to environment coordinates, request `R_controller @ R_controller0.T @ R_link0`. The suffix `0` marks the squeeze. Release replaces the request with the measured pose and holds it.
- Live and offline, use the same deterministic `kinematics(chain, q)` for link pose and geometric Jacobian at the current joint reference. Advance it with position-first damped least squares. Add joint ranges and forbidden intervals (rad), joint speeds (rad/s) and link speeds (m/s and rad/s) to each robot YAML. Limit each reference step from its seed or previous value. Send the reference as the arm position command, subject to the same limits from the last command, including on engagement. Never cross forbidden intervals. Forward kinematics of the limited joint reference defines the constrained target. The robot drives track it after release. Quest adds no extra feedback state.
- Freeze the reference when the target is within 1 mm and 0.5 degrees of the request. Also freeze if all limited joint increments are smaller than 1e-6 rad in magnitude. Track the frozen target until the request changes.
- Tracking loss holds that arm and gripper's last commands without updates or reclamping. Pause or disconnect holds both sides. Rearm each affected side only with an active session, valid tracking and released grip. At rearm, replace the old request with the measured link pose and reseed from measured joints. Hold that pose until a fresh grip squeeze. Ignore paused presses through release. Render without stepping while idle, paused or disconnected.
- Sample each trigger at start and rearm. Use the last applied gripper target until the first crossing. Regardless of grip, close on crossing above 0.6 and open on crossing below 0.4. On each active step, including rearm, limit closing on grasp in the robot's closing direction. Retain the post-clamp target until another crossing or a stricter limit.

### Recording

At startup and every reset, clear grip anchors. Initialize both arms’ requests, joint references and last arm and gripper commands from the reset scene. Right **A** starts from idle. Disable automatic resets during recording. Capture feedback, then copy the final action at the action manager. Step physics, then cache the state and task result before any reset. Continue past success and timeouts.

**Standalone.** On terminal failure, show why, discard and reset even with `--save-failures`. Right **B** selects the last completed step and its result. Reject empty attempts and, unless that flag is set, failures.
Show the remaining exportable time using LeRobot's timestamp, float32 spacing and video clock checks. At the first timing violation, reject this and all later cutoffs before writing. Keep recording untrimmed. Warn that saving now requires discarding with **X** and starting over with **A**.
Stage a temporary HDF5 file in the session directory. Close, validate and sync it. Commit by atomic rename without replacement. Confirm the ID in the viewport.
Left **X** discards. Reset after save or discard. On rejection or write failure, explain in the viewport and keep recording. Each retry uses the new **B** cutoff and result.

**[Pipeline W6](../pipeline-integration/design.md#work-items)** owns the handoff before publication or reset. It renders and validates attempts, including terminal failures, before offering Redo or Cancel. Valid attempts also allow Save or Scale. Scale returns only its save. Earlier saves survive.

### Replay and generation

Replay and annotation accept a Quest file or session directory. Use the numeric file ID throughout, including `--episode_ids` in `scripts/replay_data.py`. Export all saved IDs untrimmed by default. Preserve sources. Before each restore, validate required arms, objects and fields against the scene. Stop on error with episode ID and step.

| Mode | Behavior |
| --- | --- |
| State | Restore settings, randomization and each pre-action state via `ReplayTimeline.before_action(i)`. Refresh transforms and cameras. Remeasure links and gaps. Quest export uses `--state_render_only` without physics and preserves source joints, actions and labels. |
| Action | Restore once. Apply all actions without automatic resets. Latch terminal failure. Export live pre-action observations, applied targets and the replay outcome separately. |
| Controller | Resolve replay settings independently from the current configuration, robot model and requested overrides. Compare every field, including the arm chain, with the recording. Name any mismatch and stop before step zero. Run the same deterministic controller and clamp on logged inputs and feedback without physics or headset. Report the first step whose action bytes differ. |

`ReplayTimeline` resolves pre-action or post-action timing per episode from markers, state counts and joint observations. For ambiguous legacy data, the operator supplies the recorder's layout per source episode with repeatable `--legacy_timing ID=pre` or `ID=post`. Reject invalid or conflicting entries. Verify the same layout on resume. If timing remains uncertain, stop with ID and step only where it affects a required restore. Action replay needs only the initial state.

Simulation exporters supply poses and pad gaps. Preserve caller-defined schemas and resume checks for direct `LeRobotRecorderManager` use. Only simulation exports require the new metadata. Limit replay resumes to [batched state-render-only mode](../openarm/prd.md#resuming-replay-for-r15). For that mode and paired generation, verify [settings and provenance](../openarm/prd.md#resume-settings-for-r15) before any resume. Match any retained joint values to pre-action readings. For each stored view (all three views for Quest), check every capture step or reconstructed alignment against the pre-action source after trimming. Verify video or recovery PNG hashes on every resume. Export indices alone cannot detect stale images.

For pre-Quest media, reject any conflicting logged steps or hashes. Use the original capture log as proof only if it covers every retained frame and the original media hash matches. For missing evidence, render the retained pre-action states with the verified settings. Match PNG pixels directly. For video, encode the reference sequence with the original settings and compare decoded frames pixel for pixel. A match verifies content only. On mismatch or unverifiable timing, media or states, report the episode and step. Preserve originals and request a fresh export.

Migrate verified pre-Quest exports in a staged copy. For each retained episode, derive `source_id` and `success` from the selected replay episode or paired generated HDF5 episode. Apply the label rule below. Preserve generation pairs by `trial_id` and order. Backfill missing capture metadata, poses and pad gaps using `before_action(i)` at original indices. Rebuild metadata and verify existing values and videos before atomic directory exchange. Retain original files and hashes for subsequent checks. Record hashes for the migrated copy. Append only missing episodes.

Annotate each [eligible](prd.md#scope) success independently. Check ordered rising edges, final signals and source windows per arm. Include pot retreat after both releases, both charger retreats and the mug's post-hang gates. Store the file ID as `source_id` on each accepted annotation. Report every skipped ID and reason, including failures. Generate only from accepted annotations.

## Data types

| Record | Fields |
| --- | --- |
| Quest `<id>.hdf5` | Assign unique IDs per session. Set `success` on `data/demo_0`. Store initial scene and controller state, settings and seed. Log ordered ticks with both grip poses (tracking frame XYZ in meters, unit XYZW), squeezes, triggers, buttons and tracking events. Include the initial frame map, map changes, pauses and disconnects between steps. |
| Quest step `i` | Tick index, simulation time and interval (s), lossless feedback, applied action and post-action `states[i]`. Mark timing explicitly. Use `initial_state` for frame zero and `states[i-1]` thereafter. |
| Feedback | Arm joints (rad), fingers (m), link poses, grasp flags and bounds. Use measured poses for grip anchors and holds. |
| Arm chain settings | From the resolved robot at zero joint angles, save each joint's name, axis direction and origin (m) in arm order plus the configured link pose, all in environment coordinates. Jacobian columns follow that order, with XYZ linear (m/rad) then angular (rad/rad) rows. |
| Simulation measurements | Use OpenArm's pre-action fields in teleoperation, scripted, annotated and generated HDF5 (`obs/`) and every simulation LeRobot export (`observation.`). Store `tool_pose[2,7]` and `pad_gap_m[2]` as float32, left first. Measure each gap from both fingers. Each configured link contributes environment-relative XYZ (m) and unit XYZW. Negate quaternions with negative dot product against the previous sample per arm and episode. Name components, units and links in metadata. |
| Simulation cameras | In `meta/episodes.jsonl`, list zero-based source steps per camera in retained frame order. Use `capture_steps` for steps reported at capture or `aligned_steps` for reconstructed matches. Store SHA-256 hashes for each video and its ordered source PNGs. For migrated media, hash only available originals. Verify PNGs before recovery and record the rebuilt video's hash. |
| Simulation LeRobot exports | Timestamp measurements and `top_rgb`, `left_rgb`, `right_rgb` together. Preserve existing fields and policy layouts (YAM 14, OpenArm 16, radians and meters). Add `source_id` and boolean `success` to `meta/episodes.jsonl`. Omit `success` only for state replay of unlabeled legacy episodes. |

## Risks

| Risk | Impact | Mitigation |
| --- | --- | --- |
| Stale images | Wrong action pairing | Verify visual step markers in each camera. |
| Render or codec variation | Valid legacy exports fail comparison | Reject only the unverified resume. Keep originals and export to a separate folder. |
| Slow live control | Miss R9 | Measure the connected loop at W7 and repeat on the final command. |
| Interrupted save | Missing replay inputs | Embed the trace in the episode. Ignore temporary files on restart. |

## Work items

Build on OpenArm support. Include tests. Document setup, launch, control settings, deferred rendering, annotation checks, save timing, legacy timing inputs and export commands in the README. Update [capabilities](../capability-file/prd.md) with each new combination.

| Item | Change | Requirements | Depends on |
| --- | --- | --- | --- |
| W1 | Share pre-step measurements across HDF5 recorders. | R11-R14 | None |
| W2 | Align replay and check resume timing. Verify legacy rendering before W3. | R10-R15 | W1 |
| W3 | Prepare and test migration of pre-Quest LeRobot exports. | R14, R15 | W2 |
| W4 | Enable new export fields and resume migration together. | R10-R15 | W3 |
| W5 | Handle session events and independent grips. | R2-R7 | None |
| W6 | Share forward kinematics, bounded inverse kinematics and the clamp. | R2-R4, R8, R16 | W5 |
| W7 | Connect CloudXR, capture feedback and test offline controller replay. Measure R9 before adding publication. | R9, R11, R16 | W6 |
| W8 | Check export timing before publication. Publish and read episodes by ID. | R5-R7, R10, R17 | W4, W7 |
| W9 | Show status and verify live recording and recovery. | R1-R9, R15-R17 | W8 |
| W10 | Filter annotation and generation inputs. | R15 | W8 |

## Verification

All tests are planned. Use synthetic inputs for `control` and `save`. Set `UV_PROJECT_ENVIRONMENT` to an absolute path outside the checkout. Run `uv run --locked scripts/check_quest.py SUITE --seed 0 --device cpu`. Each suite runs all supported pairs. Repeat supported GPU cases with `--device cuda:0`.

| Requirement | Test command (`SUITE`) | Expected result |
| --- | --- | --- |
| R1, R2 | `control` | Launch all six pairs without a leader via README commands. Head turns preserve axes. Recenter mid-grip and reconnect with a changed origin. Verify holds, correct axes and no jump after each recovery. Verify known translations and rotations on both arms simultaneously. With controller and link anchors 90 degrees apart in yaw, a turn about environment +X must request the same turn in place. Check ignored initial grips, release under lag and jump-free re-engagement. |
| R8 | `control` | For engagement, fast translations, rotations and overreach, check each applied step against joint ranges, joint speeds and link speeds in the robot YAML. No step crosses a forbidden interval. Hold a reachable request on a multi-step path feasible in one simulated second. Fail if the reference never stops within two simulated seconds or freezes outside 1 mm and 0.5 degrees of the request. When the constrained target stops, keep holding for one simulated second from the first frozen step. The measured link must then be within 10 mm and 5 degrees of the frozen target without contact. |
| R3, R4 | `control` | Each interruption shows cause and recovery. Pause and disconnect freeze both commands, simulation time and step count. Lose tracking while closing and check that the other side responds. At the action manager, verify unchanged targets until rearm. Interrupt an unfinished move and release the grip while disconnected. On rearm, verify bounded commands hold the rearm pose until a fresh grip squeeze. Repeat for tracking loss and pause. |
| R3, R4 | `control` | Start with the trigger already above 0.6 and the gripper open. Verify no closing until a fresh crossing above 0.6. Repeat each interruption with the grip held through recovery. Cross a trigger threshold during the interruption. Once tracking and the session recover, both affected commands must stay fixed until grip release. Without a grasp, the gripper must wait for a new crossing after rearm. Repeat with an unchanged trigger. If a grasp began during tracking loss, clamp immediately on rearm. After grasp loss, even a fresh grip must not restart closing until the trigger next crosses above 0.6. Test clamping and both trigger edges with and without grip. |
| R2, R4-R7 | `save` | Ignore wrong-phase and paused presses through release. Conflicts warn and block both buttons until release. Continue past success and timeout. Reject empty attempts. Only `--save-failures` permits nonterminal failures. Terminal failure forces standalone discard. Check the pre-reset failure state at the pipeline handoff. Check explanations and stationary idle. End with displaced arms and closed grippers. After each reset path, press **A** with grips and triggers released. Verify both sides hold their reset targets and allow a jump-free first squeeze. |
| R6, R17 | `save` | After rejection or a failed write, retry with a changed outcome. Verify the new cutoff, label and displayed ID. At both rates, export the last valid cutoff. Reject the first invalid float32 gap and a later successful cutoff without publishing or stopping. Verify the warning, discard and save a new attempt. Exit mid-write. Ignore the truncated temporary file and recover exactly the confirmed IDs. Repeat around rename, allowing only the complete in-flight save as an extra. Verify R10 and R16 for every recovered ID. |
| R2-R5, R9 | `live` | With Quest 3, verify both controllers' axes, grips, triggers and buttons against R2-R5. Check holds, recovery and messages locally and over WebRTC for tracking loss, pause, recenter and reconnect. Recheck axes after recovery. With the headset connected, default OpenArm pot recording on AMD Ryzen 9 9900X3D and NVIDIA GeForce RTX 5090 must complete at least 2,280 steps in 60 wall-clock seconds excluding pauses. |
| R10-R13 | `frames` | Check default and selected IDs in both modes. Match state replay labels to the source. In all three views, match each decoded visual step marker to the recorded pre-action step for state replay and the live pre-action step for action replay, including both endpoints. Reject a one-frame shift in one camera with unchanged metadata. Compare timestamps, joints and poses with independent pre-action readings for both arms. Compare gaps with both pads under asymmetric motion. Check shared field names, shapes, types, units and arm order in both formats. Verify component names and configured links per robot. Reject shifted frames, including shifts of joints and poses together. Reject nonunit quaternions and negative adjacent dots per arm and episode. Independent forward kinematics from recorded joints agrees with measured poses within 1 mm and 0.5 degrees. |
| R11 | `frames` | Compare every Quest HDF5 and LeRobot action with the recording's independent action manager trace. Require exact equality in each stored type. For action replay, use its own live trace. Exercise speed limiting and grasp clamping. Reject an action-only shift or a requested target substituted for a limited one in either format. |
| R14 | `compatibility` | Check pre-action poses from every writer, including legacy replay. Make action replay disagree with the source label. Its export must match the independently observed replay outcome. For unlabeled legacy inputs, state export omits success. On a copy, move a visible object in one later pre-action state only. State replay must show the move. Action replay must restore only the initial state and export the same live motion and outcome as before. Source labels stay unchanged. A missing required state, missing object or failed restore stops export with ID and step. |
| R15 | `compatibility` | Compare recording, both replay modes, annotation and generation before and after the change with the same inputs, settings and seed. Preserve task IDs, action order, units and existing HDF5 and LeRobot field names, shapes and values. Resume and append to two-camera and numeric-only recorder fixtures without HDF5. Preserve their custom schemas without `source_id` or `success`. |
| R15 | `compatibility` | Test both timings with equal counts and without joint observations. With the same initial state but ambiguous later motion, action export succeeds. State export requires timing evidence. Check both `--legacy_timing` layouts. Reject conflicting entries or a changed layout on resume. Reject action replay resume before simulator startup without changing the export. Repeat separately for state replay without `--state_render_only` and with batch size one. |
| R15 | `compatibility` | Before W3, compare original legacy PNGs and decoded videos with new renders and encodes under matching settings. Test supported batch sizes, renderers and drivers. Report pixel differences. Require zero for each reconstructed match. At W3, test a one-pixel mismatch. Require rejection without writes and a successful separate export from the source. |
| R15 | `compatibility` | Resume interrupted batched state exports and paired generation twice. For both workflows, change only the requested renderer on separate copies before and after migration. Reject each resume before simulator startup or writes. Test logs with and without hashes and outputs from the unchanged pre-Quest writer without capture logs. Compare `source_id` and `success` with the source for retained and appended episodes. Unlabeled legacy state replay must omit `success`. Check pre-action alignment of poses and gaps on retained and appended frames after trimming. Verify prior values, videos, original and migrated hashes and generation pair IDs. Reject missing required states, unmatched media hashes, unverifiable timing, post-action joints or a shifted view with distinguishable frames even with correct indices. Reject conflicting capture steps even for identical frames. For pre-Quest media missing logs or hashes, require a pixel match and record only `aligned_steps`. Leave both datasets unchanged on rejection. |
| R15 | `compatibility` | In mixed sessions, annotate exactly the eligible successes. Match skipped IDs and reasons. Generate from accepted IDs only. Compare source file hashes before and after each replay mode, annotation and generation. Require identical hashes, including skipped episodes. |
| R16 | `controller` | Replay a trace with arm lag, tracking loss on each side, pause, recenter, disconnect, rearm, fresh grips and trigger crossings. Verify reference poses against independent forward kinematics during lag. Match every action bit. On a copy, perturb a joint axis only in the recorded chain settings. Stop before step zero and name that axis. Separately alter recorded actions at two steps and require the earlier index. |

At Pipeline W6, use the [`record` suite](../pipeline-integration/design.md#verification). Verify that Redo and Cancel discard the attempt. Only valid attempts offer Save and Scale. Verify reset after Redo or Save and exit after Cancel or Scale. Scale returns only its save. All earlier saves survive.
