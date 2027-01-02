# SimScale pipeline integration design

[Product requirements](prd.md)

## Design

For every command, set `UV_PROJECT_ENVIRONMENT` to an absolute path outside the checkout.
After host and [capability](../capability-file/prd.md) checks, the caller runs `uv run --locked scripts/pipeline.py REQUEST INPUT` from the pinned checkout's root.
Pass a request below and the absolute recording or job JSON path. Reject mismatches and unsupported layouts before startup. N equals `settings.target`. For N > 1, reject fixed enabled parameters on the first job request before reserving GPUs.

| Blocking request | Behavior |
| --- | --- |
| `record` | Start CloudXR and the selected view. Isolate attempts so **Scale** returns only the current save. |
| `start prepare reset` | Require HDF5 demonstrations. On the first GPU, return all body poses for ten distinct seeds before randomization. |
| `start prepare annotate` | After the caller verifies [R12](prd.md#generation), reserve the first GPU. Render HDF5-only demonstrations, apply R9 to all demonstrations, then annotate valid ones. Stop if none pass R13. |
| `start trials 10` | Only for N > 10. Release GPUs and pause timing for caller verification, estimates, and explicit approval. |
| `start production N` | The caller requests production after annotation and any required approval. Publish N selected episodes in both formats. |

For `start`, reserve the required GPUs, then atomically record the phase and operation or target in `job_path/journal.json` before dispatch.
The first reset includes the job and SHA-256 hashes by path for the task, scene, demonstrations, and resolved assets in that write.
On later requests, reject changed jobs or inputs before writing. Keep standalone commands unchanged.
After a failure, retry with `start` if the journal lacks that request. For a stopped request in the journal, replace only `start` with `resume`, as in `resume production 20`.

### Selection

Modules below are relative to `simscale/` unless under `scripts/`.
`pipeline/episodes.py` applies [R9](prd.md#episodes) before choices or selection.
Reuse supplied LeRobot frames. Render HDF5-only inputs in one launch across files. Restore each scene, randomization, and pre-action state without physics steps.

Identify generated episodes by job, phase, assignment, and environment slot. Reject repeated IDs.
`pipeline/selection.py` excludes demonstration hashes and, in production, selected trial hashes.
For target T and D distinct eligible action hashes, demand starts at `max(0, T - D)`.

When D reaches T, try the first T distinct hashes in episode ID order.
Require observed variation only in production with N > 1.
If variation fails, retain alternatives. For N = 2 with (hash, value) pairs `(A,0)`, `(A,1)`, `(B,0)`, select the last two.

Use `scipy.optimize.milp` only for this fallback. With a zero objective and one binary variable per candidate, select exactly N episodes.
Allow at most one per hash and at most `N - 1` per value of each enabled parameter.
Only proven infeasibility raises demand to one. [R17](prd.md#scheduling-and-recovery) assumes a compatible new sample can vary all parameters against one retained episode. Fail on inconclusive results or errors.

### Scheduling and recovery

`pipeline/coordinator.py` alone holds an exclusive lock on a persistent writable file in `job_path`.
Use the first GPU for preparation and the first `min(demand, GPU count)` for generation.
Spread attempts across GPUs, then generators, then environments. Start only assigned generators. Cap concurrent attempts at demand and recompute after each batch.

Administrators authorize a fixed launcher using `systemd-run --pipe` locally or via SSH.
This setup keeps descendants in the service's control group even when they start new sessions and leave the worker's process group.
Run unprivileged system services per job for the coordinator and per physical GPU UUID for `pipeline/supervisor.py`.
Set the owning job ID in the unit metadata at creation. Require exclusive unit creation and empty control groups before reuse.
Run the solver as a cancellable coordinator child so monitoring continues. Configure systemd to kill descendants on main process exit. Before resume, confirm that all prior services owned by this job have stopped. Other jobs block only reservations for GPUs they hold.

Reserve all required GPUs before committing assignments and seed advances together. Then dispatch batches by pipe to `pipeline/worker.py`.
Reuse assigned generators. Stop idle generators and release unused GPUs after cleanup.
Workers durably record each preparation operation and generation attempt as it starts. Only starts establish GPU activity.

Charge active wall time once, starting after the initial snapshot or after validation on later requests.
Keep at most ten seconds prepaid on disk. Refund unused time on clean exit, including contention.
From startup, each host runs an independent systemd watchdog per service. Kill its entire control group at prepaid expiry or after five minutes of silence, whichever comes first.
Set or extend the coordinator's monotonic deadline only after persisting the debit. Enforce it through publication, even without workers.
GPU supervisors request time over standard streams before launching workers and renew before expiry.
Before worker launch and on renewal, set the local deadline to monotonic request time plus the returned prepaid balance. Reject stale or expired grants.
Stop all job processes on failure, unexpected disconnect, budget exhaustion, or five minutes of coordinator or worker silence.

Workers write separate directories to avoid concurrent dataset writes. Persist selection before assembly.
Verify selected trials or both published production formats before creating the phase's `accepted.json` atomically, once.
On resume, validate inputs under the job lock. If the requested phase has `accepted.json`, restore its `run.json` and return success.
If time expired without acceptance, recover the failure report and exit nonzero.
These report-only requests, including validation, keep the five-minute silence limit but require no budget or GPUs.
Otherwise charge recovery time. Reconstruct the report, candidate metadata, and selection in memory.
For generation, compute demand before reserving GPUs. Zero demand requires none. Write recovered files only after securing all required reservations.

For manual runs, start one job per GPU. Set `envs_per_generator` above one for parallel simulations.
Across manual and automated jobs, use unique job IDs and separate job and output directories.
To reduce duplicate attempts, prefer disjoint `[seed, seed_limit)` ranges sized for trials, production, and retries. Limits apply per job. Ranges may overlap across jobs.
If the next assignment would exceed the range, fail the job. Resume requires unchanged settings, so a larger range requires a new job.
For the 5,000-hour total, the caller applies [R19](prd.md#scheduling-and-recovery) across all production `accepted.json` files and exports.

## Data types

Names, IDs, paths, and commits are strings. All paths are absolute. Counts, indices, and seeds are integers.
Report poses in environment coordinates with meters and unit XYZW quaternions.
Store job records in `job_path` and phase directories under `output_path`. Publish completed files atomically.

| Record | Fields and conventions |
| --- | --- |
| Task YAML | R3 fields. Convert WXYZ to XYZW at load. Track counters and completion per environment. Start successors fresh on their predecessor's success step. |
| Recording JSON | `asset_root`, `task` path, `robot`, `controller`, `view`, `seed`, `output_path`. |
| Job JSON | `job_id`, `job_path`, `output_path`, `asset_root`, `caller_commit`, `simscale_commit`, `settings` object. |
| Settings | `task` path, `robot`, `demonstrations` list of objects with `hdf5` and optional `lerobot` paths, positive `target`, `compute_mode`, ordered `gpus` list of `[host, index]` pairs, required `generators_per_gpu` (caller supplies 1 by default), `envs_per_generator`, `seed`, numeric `time_limit_h`. Optional exclusive integer `seed_limit` defaults to `2**31`. Require `0 <= seed < seed_limit <= 2**31`. Optional `randomization` maps R15 parameters to objects with either `min` and `max` or a `values` list in capability units. |
| Recording result | `output_path/result.json` contains `choice` and `saved_paths`. **Scale** lists only its save. |
| Preparation | `prepare/reset.json` lists `seed`, `body_path`, `position_m`, and `quaternion_xyzw` per body and reset. Use the job's `asset_root` and verify resolved assets against the job snapshot. Store rendered LeRobot datasets in `prepare/lerobot/<index>/` by zero-based demonstration index. Require `prepare/annotated.hdf5` with only R13 successes before generation. Reuse renders and annotations only after verifying their journaled hashes. |
| Episode | R7 frames and R10 reports. Measure pad gaps from both fingers in meters. Include the last interval in `duration_s`. Hash applied actions as little-endian float32 rows by step in robot action order. |
| Job journal | Original job, SHA-256 hashes by path for inputs, completed renders, and annotations, numeric `remaining_s`, `next_seed`, `phase`, `operation` or `phase_target`, and `assignments` list. |
| Assignment | Unique `assignment_id`, `host`, `gpu_index`, `generator_index`, `seed`, `share` (attempt count up to `envs_per_generator`). Initialize `next_seed` once per job from `settings.seed`. Reject `next_seed + share > seed_limit`. Assign `share` consecutive seeds from `next_seed`, then advance it by `share`. Persist advances across phases and resumes. |
| Phase files | Each `start.json` records host, GPU index, and UUID. Include the operation for preparation or the assignment ID and slot for generation. `run.json` includes these starts, R19 metadata and R20 failures. `selection.json` lists each selected `episode_id`, `action_sha256`, and `duration_s` from R10. `accepted.json` includes `robot`, that selection, and the full report. |

## Risks

| Risk | Impact | Mitigation |
| --- | --- | --- |
| Missing systemd support | No reliable descendant cleanup | Check launcher permissions and control groups before integrated jobs. Reject unsupported hosts. |
| Busy GPU | R18 contention | Fail immediately, name the GPU, and release acquired GPU reservations without changing results. |
| Shared storage failure | R21 partial publication | Check cross-host locks and atomic publication before launch. Export only accepted production. |
| Missing rights | R27 blocks release | Keep the reference pin and map private. Enforce [OpenArm R12 and R13](../openarm/prd.md#requirements). |

## Work items

Build on OpenArm, [Quest](../quest-teleoperation/prd.md), and capability support.
Submit [one PR per item](../../agents/workflow.md) with focused tests. Update affected docs and capabilities. Run the full applicable suites at W17 through W19.
W1 privately lists numbered PRs for R27 gaps, dependencies, and evidence. Each layout check requires all applicable fixes first.

| Item | Change | Requirements | Depends on |
| --- | --- | --- | --- |
| W1 | Map reference files privately. Add the public runner `scripts/check_pipeline.py`. | R24, R27 | None |
| W2 | Validate requests and GPU layouts in `scripts/pipeline.py`. Add job locking, snapshots, and the journal. | R1, R2, R11 | W1 |
| W3 | Load YAML scenes in `envs/tasks` and evaluate conditions in `envs/task_terms.py`. | R3, R4 | W2 |
| W4 | Capture synchronized frames and hash actions. | R7, R10 | W3 |
| W5 | Batch state replay and validate episodes. | R8, R9 | W4 |
| W6 | Connect controllers in `teleoperation` and handle choices in `pipeline/record.py`. | R5, R6 | W5 |
| W7 | Set up GPU reservations, sharing checks, launcher, and worker cleanup. | R2, R18, R20 | W6 |
| W8 | Integrate resets, rendering, and per-arm Mimic annotation in `pipeline/prepare.py`. Journal output hashes. | R8, R12, R13 | W7 |
| W9 | Sample jointly in `domain_randomization` and enforce limits. | R15 | W8 |
| W10 | Declare SciPy directly. Select episodes and compute demand. | R16, R17 | W9 |
| W11 | Journal assignments. Schedule Mimic batches in `pipeline/worker.py` on one GPU. | R17, R19 | W10 |
| W12 | Enforce time budgets and monitor heartbeats. | R18, R20 | W11 |
| W13 | Publish paired outputs and recover stopped jobs. | R16, R21 | W12 |
| W14 | Require accepted trials for N > 10. Test caller gates and hour totals across jobs. | R12, R14, R19 | W13 |
| W15 | Check controller replay and handle geometry in `scripts/check_pipeline.py`. | R25 | W6 |
| W16 | Join fresh reports by source ID in `scripts/filter_pot.py`. Require placement. | R26 | W15 |
| W17 | Verify one GPU and the environment gain. | R22, R23, R27, R28 | W14, W16 |
| W18 | Schedule multiple GPUs on one host. | R17-R22, R27, R28 | W17 |
| W19 | Supervise multiple hosts with multiple GPUs each. | R17-R23, R27, R28 | W18 |

## Verification

All tests are planned. Run `uv run --locked scripts/check_pipeline.py SUITE CASE` for each row.
The runner acts as the caller through the public commands. `CASE` is an absolute path to a JSON array of named cases with a `name` string and `recording` and `job` objects.
For `scale`, supply a case per R22 task and required layout. The runner records paired inputs, derives HDF5-only runs and the R23 comparisons required at this stage, and checks coverage. Give each run fresh paths and a unique job ID.
Check each ID's full [criteria](prd.md#requirements). Test pure logic offline with pytest.

| Requirement | Test command (`SUITE`) | Expected result |
| --- | --- | --- |
| R1, R2 | `startup` | `start` and `resume` reject missing inputs and mismatches together before launch. Failures exit nonzero with cause and log path. |
| R3, R4 | `task` | Only start poses change. Holds require consecutive steps. Resets stay local. |
| R5, R6 | `record` | OpenArm responds at 40 Hz in hybrid mode. Invalid attempts allow only Redo or Cancel. Earlier saves survive. |
| R7-R10 | `episodes` | Interrupt `prepare annotate` during rendering. On resume, render only unfinished inputs. Reuse supplied frames. Untrimmed frames match actions and times. Reject shifted or corrupt data. Exclude quarantine. |
| R11-R13 | `prepare` | Reject fixed enabled parameters for N > 1 before reset. Reject phase mismatches, unknown or negative separation, and missing transitions. Accept zero separation. Interrupt and resume preparation. Check the active host and GPU index for reset and annotation before generation. |
| R14-R16 | `generate` | Require ten verified trials and approval only for N > 10. Both formats contain N distinct successes with required variation. |
| R17, R18 | `schedule` | Identical parameter values pass trials with distinct actions. The duplicate-hash example needs no new episodes. Simulate a busy GPU after 12 seconds of recovery. Charge only elapsed time. Preserve outputs, assignments, and seeds. Retry `start` after initial contention. The caller sends 1 generator per GPU by default. Sharing requires matching capability and host evidence. |
| R17-R21 | `isolation` | Script outcomes offline with 16 environments and `[0, 21)`. Ten trials succeed on seeds 0 through 9. After approval, assign 10 through 20 for N = 11. Fail one attempt and reject the retry at the limit. Resume jobs with disjoint ranges and verify their bounds. Also allow two jobs with the default limit. When one host has two GPUs, run one job per GPU concurrently. Interrupt and resume one without disrupting the other. Repair a stopped job's report while another job holds its former GPU. |
| R19 | `hours` | Check R19 totals for two independent single-GPU jobs, separately and together. When supported, check an automated multi-GPU job alone and combined with both. Also test synthetic production `accepted.json` files offline. For one hash shared by eligible jobs A and B, count episode `a` (4 s) over `b` (5 s). A distinct eligible hash adds 6 s for a total of 10 s. Exclude trials, unaccepted episodes, and other robots. Reverse job order and repeat exports. Results stay identical. |
| R19-R21 | `recover` | After approval, interrupt production and resume with unchanged N. Reject altered inputs. Preserve trials and count hours once per eligible hash. Count GPUs at operation or attempt start. Stall publication with zero demand. Separately stall a remote supervisor with workers running. Each service and its descendants stop at prepaid expiry. Charge all active time and lose at most ten unused seconds per crash. With zero budget, repair accepted and failed reports without GPU work. Test the five-minute silence limit separately. |
| R22, R23 | `scale` | Resume both tasks with both inputs. In both repeats, 16 environments beat one in valid hours per hour and two identical busy hosts beat one in elapsed time. |
| R24-R26 | `standalone` | Preserve supported workflows. Count failures and timeouts. Replay the pot task's Quest actions bit for bit. Handle error stays within 1 mm. Reject stale or incomplete reports. |
| R27, R28 | `release` | Recheck applicable R1-R26 and reference workflows on each layout reached before advancing or releasing. Require environment gain in stage one and host gain in stage three. Release requires full coverage without private dependencies. |
