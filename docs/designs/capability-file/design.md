# Capability file design

[Product requirements](prd.md)

## Design

Publish `capabilities.json` at the checkout root so callers can predict startup without installing SimScale.
Generate it from command definitions, resolved YAML defaults, robot settings, and rules in `simscale/configs/capabilities.py`.
Explicit rows take more space than wildcards but give each combination one answer.

Before launch or pair discovery, pass ordered arguments, recording metadata, profiles, and overrides to `simscale/configs/validation.py`.
The validator uses the exporter's records. Independent readers use only the JSON, [startup rules](prd.md#startup-checks), and caller inputs.
Both return resolved values, all independent errors, and deferred rule IDs.

1. Reject unknown task IDs before loading defaults. Follow each input's source order. Merge maps recursively unless marked for replacement. Replace lists and scalars.
2. Keep each value's source even when an override repeats a default. Command defaults, YAML, and recordings are implicit. Command-line options, profiles including saved generation profiles, and other run overrides are explicit.
3. Reject missing required inputs, unknown names, and unsupported combinations. A follower awaiting a controller needs at least one listed controller that permits the run. Check roles per input. Apply all matching [option rules](prd.md#option-requirements) and [count limits](prd.md#environment-counts) even with randomization off.
4. Validate activation controls, then enabled properties and every setting used, including scheduled or restored pose ranges. Ignore unused settings. Only explicit enabling controls request [sampling](prd.md#randomization). Reject requests that cannot take effect after restoration at episode start or a later update, regardless of recording length.

The [loader](../../../simscale/configs/loader.py) applies shared, task, then variant settings, each followed by its mode overrides.
Apply configuration overrides last. Merge the resulting robot section over robot YAML.
Outside evaluation, use `--device` if supplied. Otherwise use the task mode's device without profile overrides.

| Stage | Command-specific rules |
| --- | --- |
| Teleoperation | `--asset` overrides task defaults. Use one environment. |
| Replay | Apply task assets, recording, profile, then `--asset` per role. Parse every `--batch_size` and `--num_envs` as an integer. Limit only the last value. |
| Annotation | Use replay mode with one environment. Take assets only from the recording, then the profile. Manual mode requires Kit. |
| Generation | Use `mimicgen` and replay's asset order. On resume, default to the saved profile. Reject a mismatch between the saved profile and the profile with resolved assets. |
| Evaluation | `--asset-category` replaces the category map. `--devices` defaults to GPU 0 even when task YAML says CPU. |

Launch with the validated inputs only if no errors remain. Report deferred IDs and check each as soon as asset resolution permits, before use.
On startup or deferred failure, print each invalid input, value or absence, and reason to stderr. Exit nonzero.

The evaluator discovers pairs after validation. Discovery failure prevents worker launch.
After successful discovery, `--dry-run` lists pairs and deferred IDs and exits zero without resolving them, checking results, or starting workers.
This takes precedence over `--resume`, which otherwise verifies results and runs only unfinished pairs.

## Data types

| JSON field | Contents |
| --- | --- |
| `format_version` | Integer starting at 1. Increment for removals, renames, changed meanings, or additions unsafe to ignore. |
| `tasks`, `robots`, `controllers`, `compute_modes` | Task IDs map to object names. The other arrays list names. Modes are `hybrid` and `gpu`. |
| `commands` | Map each stage to its script, YAML mode, and inputs. Specify types, aliases, source order, merge policy, defaults by task, valid names, required roles, and device mappings. |
| `combinations` | One row per stage, task ID, robot, compute mode, and controller only for teleoperation. Include Boolean `supported` and a reason string if false. |
| `properties` | Map names to [property details](prd.md#randomizable-properties), including units, activation rules, limits, targets, timing, restoration, and sharing. |
| `state_fields`, `operators` | Empty arrays until SimScale evaluates user-defined [conditions](prd.md#conditions). |

`rules` maps IDs to checks. For example, replay resume requires a batch larger than one.

`{"when":[["stage","=","replay"],["resume","=",true]],"require":[["batch_size",">",1]]}`

Each test compares an input, `source.NAME`, or `asset.FACT` with a literal or `{"ref":"NAME"}`.
Use `=`, `!=`, `<`, `<=`, `>`, `>=`, or `in` for comparisons. Test presence with `present` and a Boolean. Only `present` with `false` matches an absent input.
If every condition holds, enforce every requirement. A false condition skips the rule. Use `in` for alternatives.
Defer only outcomes that could change with unknown directory facts. For [pot replay](prd.md#object-names), disabled materials skip `per_object` even when library availability is unknown.

## Risks

| Risk | Impact | Mitigation |
| --- | --- | --- |
| Stale file | Callers approve invalid runs. | Regenerate in CI. Update the file with each feature. |
| Missing evidence | Commands reject working runs. | Block publication. Neither advice nor missing tests establishes a restriction. |

## Work items

Submit [one PR per item](../../agents/workflow.md) with tests. Record the first implementation baseline in W1.

| Item | Change | Requirements | Depends on |
| --- | --- | --- | --- |
| W1 | Define records, export, and version checks. | R1, R2, R10 | None |
| W2 | Add the evidence runner and compatibility comparisons. | R5, R6, R10, R11 | W1 |
| W3 | Enumerate names and verify combination rows. | R3, R4, R5 | W2 |
| W4 | Resolve inputs and collect errors. | R3, R8 | W3 |
| W5 | Validate pose, joint, and gain settings. | R6, R8 | W4 |
| W6 | Add appearance rules and deferred checks. | R6, R8 | W5 |
| W7 | Test the independent reader against a temporary export in CI. | R7, R9 | W6 |
| W8 to W12 | Connect and compare one stage per PR in table order. | R3, R8, R9, R10 | W7, then prior stage |
| W13 | Commit compact JSON within the 500-line limit. Enable CI comparison. Document fields, rules, path, and task and robot updates in the README. | R1, R2, R9 | W12 |

## Verification

All tests are planned. Use the [CI environment](../../agents/python.md#checks) for pytest.

| Requirement | Test command | Expected result |
| --- | --- | --- |
| R1, R2, R3, R4, R7 | `uv run --no-sync pytest tests/test_capabilities.py` | Stop on unknown versions. Ignore extra fields in known versions. Match names, defaults, and conditions. Require one answer per key and reasons for exclusions. |
| R6, R8, R9 | `uv run --no-sync pytest tests/test_startup.py` | Intercept launch in every [agreement case](prd.md#agreement-with-the-commands-and-settings). Decisions and deferred IDs match. Verify diagnostics, exits, and worker starts. |
| R5, R6, R10, R11 | `uv run --locked scripts/check_capabilities.py cases.json` | Verify [combinations](prd.md#evidence-for-combinations), [property observations](prd.md#evidence-for-properties), and [both compatibility baselines](prd.md#backward-compatibility). |

Derive required cases from changed entries and affected paths, including unchanged properties. For Isaac Sim or Isaac Lab lock changes, cover every entry.
Fail on missing cases or results. Identify each case in the `cases.json` array by revision, combination, command mode, output format, and applicable property or condition ID.
For teleoperation, use each controller's own client with simulated inputs. Attach commands, inputs, seeds, results, restrictions, and locked versions including Git revisions to each PR.
