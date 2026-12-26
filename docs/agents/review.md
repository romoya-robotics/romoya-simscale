# Review a change

Include the goal, applicable rules, and full text of this guide in every review assignment.

## Request a PR review

Get one review round per PR. A round has three reviewers: Codex, Claude Fable, and Claude Opus. Start each reviewer in a new session.
This limit applies even if a report is incomplete or the PR changes later. Start another round only if the user asks for one.

1. Stage all intended changes, including new files.
2. Run `git diff --cached --merge-base origin/main` to include both committed and staged changes. Check that the diff excludes secrets and unrelated work.
3. Include the full PR diff. Identify changed binaries whose contents Git omits.
4. Send the same assignment to all three reviewers at once. Do not change the PR while a reviewer is still working.

## Instructions for every reviewer

1. Before reviewing, read this guide in full from the assignment or checkout. If you cannot, stop and report why.
2. Review the entire requested change against the goal and rules. Inspect changed binaries separately. Do not edit files or request another review.
3. Start your report with “I read `docs/agents/review.md` in full.” Identify anything you could not review.
4. List only findings with their file, line, impact, and evidence. If the review is complete and you found none, say “No findings.”

## Handle the result

1. Give each reviewer 10 minutes to report. If a reviewer fails or runs out of time, stop it and retry it once with the same limit. If the retry also fails or runs out of time, state in the PR that the reviewer was unavailable. Do not replace the reviewer.
2. If a report omits the confirmation or skips any part of the change, state in the PR that the report is incomplete.
3. Verify each finding against the files or reproduce it. Fix confirmed issues and rerun the applicable checks. Then give each finding one outcome:
   - **Fixed.** You corrected the confirmed issue, and the applicable checks pass.
   - **Rejected.** You have evidence that the finding is wrong.
   - **Unresolved.** Neither of the other outcomes applies. List the finding in the PR and explain why it remains.
4. The round is finished when each reviewer has reported or is unavailable, and every finding has an outcome.

Automatic GitHub reviews are not part of the round. Handle their findings with step 3.
