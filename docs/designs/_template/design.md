# Feature name design

[Product requirements](prd.md)

## Design

Describe the chosen approach, module boundaries, and tradeoffs.

## Data types

List the types, their fields, and the units of physical quantities.

## Risks

List what could block the work or break the feature. If you find no risks, write "None" and explain why.

| Risk | Impact | Mitigation |
| --- | --- | --- |
| State what could go wrong. | Name the affected requirements or users. | State how to prevent the problem or limit its impact. |

## Work items

Split the implementation into items in the order you will submit them. Plan one PR per item, within the [PR size limit](../../agents/workflow.md). Cover every requirement.

| Item | Change | Requirements | Depends on |
| --- | --- | --- | --- |
| W1 | State what this PR adds or changes. | R1 | None |

## Verification

Map each requirement ID to a test command and its expected result. Mark planned tests.

| Requirement | Test command | Expected result |
| --- | --- | --- |
| R1 | `<command>` (planned) | State the behavior the test verifies. |
