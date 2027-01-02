# Capability file design

[Product requirements](prd.md)

## Design

Publish `capabilities.json` at the checkout root so callers can predict startup without installing SimScale.
Generate it from command definitions, resolved YAML defaults, robot settings, and rules in `simscale/configs/capabilities.py`.
Explicit rows take more space than wildcards but give each combination one answer.

Before launch or pair discovery, pass ordered arguments, recording metadata, profiles, and overrides to `simscale/configs/validation.py`.
The validator uses the exporter's records. Independent readers use only the JSON, [startup rules](prd.md#startup-checks), and caller inputs.
Both return resolved values and sources, all independent errors, and deferred rule IDs.
Report each resolution error once. Inputs that fail resolution have no value or source. Never treat a failed input as missing or substitute a default.
After overrides, propagate each failure to all values that still depend on the failed input. Skip dependent tests, including combination lookups. Continue independent checks.

1. Parse every CLI occurrence using the command's types and choices. Report parse errors even on overridden arguments. Follow each input's source and repetition rules. Merge maps recursively unless marked for replacement. Replace lists and scalars.
2. Check names only on winning values the command uses. Unknown names fail resolution. Validate task and robot names before loading their respective defaults.
   Track the winning source per value, even when an override repeats a default. Implicit sources are `default`, `yaml`, and `recording`. Explicit sources are `cli`, `profile`, and other run overrides (`override`). Saved generation profiles count as `profile`.
3. Reject missing required inputs and unsupported combinations. A follower awaiting a controller needs at least one listed controller that permits the run.
4. Check roles per input. Apply all matching [option rules](prd.md#option-requirements) and [count limits](prd.md#environment-counts) even with randomization off. Limit violations preserve resolved values and sources. Report each violated constraint once.
5. Validate activation controls, then enabled properties and every setting used, including scheduled or restored pose ranges. Ignore unused settings. Only explicit enabling controls request [sampling](prd.md#randomization). A requested sample must be able to take effect after restoration at episode start or a later update. Ignore recording length.

The [loader](../../../simscale/configs/loader.py) applies shared, task, then variant settings, each followed by its mode overrides.
Apply configuration overrides last. Merge the resulting robot section over robot YAML.
Outside evaluation, use `--device` if supplied. Otherwise use the task mode's device without profile overrides.

| Stage | Command-specific rules |
| --- | --- |
| Teleoperation | `--asset` overrides task defaults. Use one environment. |
| Replay | Apply task assets, recording, profile, then `--asset` per role. Parse counts as integers. The last occurrence across `--batch_size` and `--num_envs` determines the count. If that occurrence fails to parse, the count fails to resolve. |
| Annotation | Use replay mode with one environment. Ignore task asset defaults. Apply recorded assets, then profile assets. Manual mode rejects `--headless` or an explicit visualizer list without `kit`. The list is optional. |
| Generation | Use `mimicgen` and replay's asset order. On resume, prefer the supplied profile, then the saved profile. Reject a resolved profile that differs from the saved one, if present. |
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
| `commands` | Map each stage to its script, YAML mode, and inputs. Specify types, choices, aliases, repetition rules, source order, merge policy, defaults by task and robot, valid names, required roles, and device mappings. |
| `combinations` | One row per stage, task ID, robot, compute mode, and controller only for teleoperation. Include Boolean `supported` and a reason string if false. |
| `properties` | Map names to [property details](prd.md#randomizable-properties), including units, activation rules, limits, targets, timing, restoration, and sharing. |
| `state_fields`, `operators` | Empty arrays until SimScale evaluates user-defined [conditions](prd.md#conditions). |

`rules` maps IDs to checks. Only unresolved asset directory facts can make a test unknown.

1. Skip the rule if any `when` test is false or needs a value that failed to resolve.
2. Otherwise, if any `when` test is unknown, report the rule ID as deferred without testing `require`.
3. Otherwise, evaluate each `require` test independently. Skip only tests that need a value that failed to resolve. Report every false test now and defer the rule ID if any test is unknown.

`{"when":[["stage","=","replay"],["resume","=",true]],"require":[["replay_mode","=","state"],["state_render_only","=",true],["batch_size",">",1]]}`

`{"when":[["stage","=","evaluation"],["record_video","=",true]],"require":[["observations","contains","rgb"]]}`

Compare a resolved input, its source (`source.NAME`), or a directory fact (`asset.FACT`) with a literal or another input (`{"ref":"NAME"}`).
Use `=`, `!=`, `<`, `<=`, `>`, or `>=`. For exact list membership, `item in list` means `list contains item`.
Omit defaults that mean unset, such as the parser's `None` for `--diagnostics_dir`. Export a meaningful null default as JSON null.
Test `present` after defaults and overrides. A resolved key counts as present even when null. A missing key has no source and matches only `present` with `false`.

Each shared setting lists its consumers. Validate used controls first. An invalid control makes its activation test fail to resolve.
Take the first matching column in each row.

| Derive | First | Second | Third | Otherwise |
| --- | --- | --- | --- | --- |
| One consumer's activation | Any false test → off | Any unresolved test due to error → failed | Any unknown test → pending | Active |
| Shared `used.NAME` | Any active → `true` | Any failed → failed | Any pending → unknown | `false` |

For [pot replay](prd.md#object-names), either material stage activates the single `per_object` check. If usage is unknown, defer even a valid mapping.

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
| W8 to W12 | Connect and compare one stage per PR in table order. Update the README in each PR. | R3, R6, R8, R9, R10 | W7, then prior stage |
| W13 | Commit compact JSON within the 500-line limit. Enable CI comparison. Document fields, rules, path, and task and robot updates in the README. | R1, R2, R9 | W12 |

## Verification

All tests are planned. Use the [CI environment](../../agents/python.md#checks) for pytest.

| Requirement | Test command | Expected result |
| --- | --- | --- |
| R1, R2, R3, R4, R7 | `uv run --no-sync pytest tests/test_capabilities.py` | Stop on unknown versions. Ignore extra fields in known versions. Match names, defaults, and conditions. Require one answer per key and reasons for exclusions. |
| R6, R8, R9 | `uv run --no-sync pytest tests/test_startup.py` | Intercept launch in every [agreement case](prd.md#agreement-with-the-commands-and-settings). Match resolved values, sources, all errors, decisions, and deferred IDs. Verify stderr, exits, and worker starts. |
| R5, R6, R10, R11 | `uv run --locked scripts/check_capabilities.py cases.json` | Verify [combinations](prd.md#evidence-for-combinations), [property observations](prd.md#evidence-for-properties), and [both compatibility baselines](prd.md#backward-compatibility). |

- In generation, reject `--num_envs abc --num_envs 4`. In replay, verify that `--asset` replaces only the matching profile path.
- Test unknown task and robot names separately with a zero count. Expect only the name and count errors.
- Test replay with `--batch_size abc --diagnostics_only` and no `--diagnostics_dir`. Expect only the parse error and the missing option error.
- With `--resume --batch_size abc --replay_mode action` and no `--state_render_only`, expect the parse error and both mode and render errors.
- With `--resume --state_render_only --batch_size abc --num_envs 1`, expect the parse error and a count limit error.
- With `--resume --state_render_only --batch_size 0`, retain the CLI zero and report both violated limits (positive and greater than one).
- Test every pair of activation states against the table. A false test and a failed input leave a consumer off. Still report the input error.

Derive required scenarios from changed entries and affected paths, including unchanged properties. For Isaac Sim or Isaac Lab lock changes, cover every entry.
In the `cases.json` array, give each scenario a unique ID. Record revision, combination, command mode, output format, and applicable property or condition ID.
Distinguish fixed, variable, and disabled settings, reset options, and sampling times. List expected observations per target and event, including no draw.
Fail on missing scenarios, results, or observations and on missing or extra draws or updates. Test each fault separately against valid evidence.
For teleoperation, use each controller's own client with simulated inputs. Attach commands, inputs, seeds, results, restrictions, and locked versions including Git revisions to each PR.
