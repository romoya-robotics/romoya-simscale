# SimScale pipeline integration design

[Product requirements](prd.md)

## Design

The caller checks hosts and [capabilities](../capability-file/prd.md), then runs `uv run --locked scripts/pipeline.py REQUEST INPUT` from the pinned checkout's root.
For this proposed command, use a request below and an absolute JSON path to recording options or a job. Keep standalone commands unchanged.

| Blocking request | Behavior |
| --- | --- |
| `record` | Start CloudXR and the selected view. Isolate attempts so **Scale** returns only the current save. |
| `start prepare reset` | Require HDF5 demonstrations. On the first GPU, return all body poses for ten distinct seeds before randomization. |
| `start prepare annotate` | Only after the caller's [R12 checks](prd.md#generation) pass, annotate with the same asset root. Stop if no demonstration passes R13. |
| `start trials 10` | Only for N > 10. Release GPUs and pause timing for caller verification, estimates, and explicit approval. |
| `start production N` | The caller requests production after annotation and any required approval. Publish N selected episodes in both formats. |
| `resume` | Replace `start` for stopped jobs only. Require unchanged paths, inputs, commits, settings, and target. |

### Selection

`simscale/pipeline/episodes.py` validates [R9](prd.md#episodes) before choices or selection.
Reuse recorded LeRobot frames. Render HDF5-only inputs together by restoring each randomized scene and pre-action state without physics steps.

`selection.py` excludes duplicate IDs and action hashes, demonstration hashes, and, in production, selected trial hashes.
For target T and C eligible episodes, demand starts at `max(0, T - C)`.
At zero, search T-sized subsets in episode ID order for an R16 match. Prune branches where remaining candidates cannot supply missing variation.
If no subset qualifies, demand is one under [R17](prd.md#scheduling-and-recovery). One compatible sample can differ from a retained episode in every enabled parameter.
For N = 2, no pair of `000`, `011`, and `101` varies all three parameters. Adding `111` completes a pair with `000`.

### Scheduling and recovery

`coordinator.py` locks the job and journals assignments before dispatch.
Reserve the first `min(demand, GPU count)` GPUs. Spread attempts across GPUs, then generators, then environments. Default to one generator per GPU.
Start only assigned generators. Cap concurrent attempts at demand. Recompute after each batch.

Launch `supervisor.py` locally or over SSH. Use standard input and output for heartbeats and deadlines.
The coordinator debits one persistent budget across phases and resumes. Prepay at most ten seconds of active time. Refund unused time on clean exit.
Supervisors renew before expiry. Each deadline equals the local monotonic request time plus the coordinator's remaining prepaid duration.
Stop all process trees on failure, expiry, or five minutes of coordinator or worker silence. Lock each host and GPU pair on shared storage until its process tree exits.

Separate worker directories avoid concurrent writes at the cost of final assembly.
The coordinator saves selected IDs before assembly. Verify selected trials or both published production formats before atomically creating the phase's `accepted.json` once.
On resume, match the phase and target. If accepted, restore `run.json` from `accepted.json` without generation even after timeout. If acceptance is absent, recover the journal, candidates, and selection first.

The caller counts accepted OpenArm production only if at least two distinct GPUs ran production across attempts and resumes.
Across exports, count `duration_s` for the lexicographically first eligible `episode_id` per `action_sha256`.

## Data types

| Record | Fields and conventions |
| --- | --- |
| Task YAML | R3 fields. Convert WXYZ to XYZW at load. Track counters and completion per environment. Start successors fresh on their predecessor's success step. |
| Job JSON | ID, absolute job and output paths, asset root, commits, and R11 settings including ordered GPUs and time limit in hours. |
| Episode | R7 frames and R10 reports. Pad gaps use both fingers. Gaps and environment positions use meters. Rotations use unit XYZW quaternions. Include the last interval in `duration_s`. Hash applied actions as little-endian float32 rows by step in robot action order. |
| Job journal | Remaining seconds, next seed, assignments (ID, host, GPU, generator, seed, target). Reserve disjoint ranges within `[0, 2^31 - 1]` across phases and resumes. |
| Phase directory | `run.json` holds R19 metadata and R20 failures. Only trials and production get `accepted.json` with selected IDs and the full report. |

## Risks

| Risk | Impact | Mitigation |
| --- | --- | --- |
| Busy GPU | R18 contention | Fail immediately, name the GPU, and release acquired locks without changing results. |
| Shared storage failure | R21 partial publication | Check cross-host locks and atomic publication before launch. Consume only accepted output. |
| Missing rights | R27 blocks release | Keep the reference pin and map private. Enforce [OpenArm R12 and R13](../openarm/prd.md#requirements). |

## Work items

Build on OpenArm, [Quest](../quest-teleoperation/prd.md), and capability support.
Submit [one PR per item](../../agents/workflow.md) with tests. Update affected docs and capabilities.
Close remaining reference gaps individually before each layout check.

| Item | Change | Requirements | Depends on |
| --- | --- | --- | --- |
| W1 | Map reference files privately. Add the regression runner. | R24, R27 | None |
| W2 | Validate requests and layouts before startup. | R1, R2, R11 | W1 |
| W3 | Load YAML scenes and evaluate conditions. | R3, R4 | W2 |
| W4 | Capture synchronized frames and hash actions. | R7, R10 | W3 |
| W5 | Batch state replay and validate episodes. | R8, R9 | W4 |
| W6 | Connect controllers and implement recording choices. | R5, R6 | W5 |
| W7 | Export resets and annotate each arm. | R12, R13 | W6 |
| W8 | Sample parameters together and enforce limits. | R15 | W7 |
| W9 | Select episodes and compute demand. | R16, R17 | W8 |
| W10 | Journal assignments and schedule one GPU. | R17, R19 | W9 |
| W11 | Supervise workers, locks, and time. | R18, R20 | W10 |
| W12 | Publish paired outputs and recover stopped jobs. | R16, R21 | W11 |
| W13 | Connect trial acceptance to production. Test external caller gates and hour counting. | R12, R14, R19 | W12 |
| W14 | Verify pot controller replay and handle geometry. | R25 | W6 |
| W15 | Filter pot episodes by source ID and fresh reports. | R26 | W14 |
| W16 | Verify one GPU and the environment gain. | R22, R23, R27, R28 | W13, W15 |
| W17 | Schedule multiple GPUs on one host. | R17-R22, R27, R28 | W16 |
| W18 | Supervise multiple hosts with multiple GPUs each. | R17-R23, R27, R28 | W17 |

## Verification

All tests are planned. W1's runner reads `PIPELINE_CASE`, an absolute fixture path for caller, assets, hosts, settings, and fresh outputs.
Check each ID's full [criteria](prd.md#requirements). Test pure logic offline with pytest.

| Requirement | Test command | Expected result |
| --- | --- | --- |
| R1, R2 | `scripts/check_pipeline startup` | `start` and `resume` reject missing jobs, settings, and incompatible inputs together before launch. Failures give cause and log path. |
| R3, R4 | `scripts/check_pipeline task` | Only start poses change. Holds require consecutive steps. Resets stay local. |
| R5, R6 | `scripts/check_pipeline record` | OpenArm responds at 40 Hz in hybrid mode. Invalid attempts allow only Redo or Cancel. Earlier saves survive. |
| R7-R10 | `scripts/check_pipeline episodes` | Untrimmed frames match actions and times. Reject shifted or corrupt data. Exclude quarantine. |
| R11-R13 | `scripts/check_pipeline prepare` | Reject phase mismatches, unknown or negative separation, and missing transitions. Accept zero separation. |
| R14-R16 | `scripts/check_pipeline generate` | Require ten verified trials and approval only for N > 10. Both formats contain N distinct successes with required variation. |
| R17, R18 | `scripts/check_pipeline schedule` | Example demand drops from one to zero. Only assigned generators start. Sharing requires capability and host evidence. |
| R19-R21 | `scripts/check_pipeline recover` | Delayed replies never extend deadlines. Crashes waste at most ten seconds each. Resume production after accepted trials. Count hours once per eligible hash. |
| R22, R23 | `scripts/check_pipeline scale` | Resume both tasks with both inputs. Both repeats show higher valid hours per hour with 16 environments versus one and shorter runtime with two identical busy hosts versus one. |
| R24-R26 | `scripts/check_pipeline standalone` | Preserve supported workflows. Count failures and timeouts. Quest replay matches bitwise. Handle error stays within 1 mm. Reject stale or incomplete reports. |
| R27, R28 | `scripts/check_pipeline release` | Recheck applicable R1-R26 and reference workflows on each layout reached before advancing or releasing. Require environment gain in stage one and host gain in stage three. Release requires full coverage without private dependencies. |
