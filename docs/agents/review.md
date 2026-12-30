# Review a change

Include the goal, the full text of `AGENTS.md` and this guide, and any other applicable rules in every review assignment.

## Request a PR review

Run one review round per PR with Codex and Claude Opus. Start each reviewer in a new session.
This limit applies even if a report is incomplete or the PR changes later. Start another round only if the user asks for one.

1. Stage all intended changes, including new files.
2. Run `git diff --cached --merge-base origin/main` to include both committed and staged changes. Check that the diff excludes secrets and unrelated work.
3. Include the full PR diff. Identify changed binaries whose contents Git omits.
4. Send the same assignment to both reviewers at once. Do not change the PR while a reviewer is still working.

## Instructions for every reviewer

1. Before reviewing, read `AGENTS.md` and this guide in full. If you cannot, stop and report why.
2. Review the entire requested change against the goal and rules. Inspect changed binaries separately. Do not edit files or request another review.
3. Start your report with “I read `AGENTS.md` and `docs/agents/review.md` in full.” Identify anything you could not review.
4. List only findings with their file, line, impact, and evidence. If the review is complete and you found none, say “No findings.”

## Handle the result

1. Give each reviewer 10 minutes to report. If a reviewer fails or runs out of time, stop it and retry it once with the same limit. If the retry also fails or runs out of time, state in the PR that the reviewer was unavailable. Do not replace the reviewer.
2. If a report omits the confirmation or skips any part of the change, state in the PR that the report is incomplete.
3. Verify each finding against the files or reproduce it. For each confirmed issue, identify the root cause.
   Before each fix, including retries, check the design and proposed approach against the requirements.
   If either falls short, revise it before implementation. Choose the simplest correct design that handles the expected workload efficiently.
   Fix the root cause. Never add or extend a workaround that only masks the symptoms.
   Rerun the applicable checks after each fix. Give each finding one outcome:
   - **Fixed.** You corrected the confirmed issue, and the applicable checks pass.
   - **Rejected.** You have evidence that the finding is wrong.
   - **Unresolved.** Neither of the other outcomes applies. List the finding in the PR and explain why it remains.
4. The round is finished when each reviewer has reported or is unavailable, and every finding has an outcome.

Apply step 3 to every review comment, including human feedback and automated findings. Automatic GitHub reviews do not count toward the round.
