# Change workflow

- Keep each PR to one change.
- Limit each PR to 500 lines of code. Count additions and deletions together. Exclude docs and lockfiles.
- If a PR would exceed the limit, split it into smaller PRs or get the user's approval for an exception before proceeding.
- Only the user merges PRs. Never push to `main`.
- This repo is a fork of `ARISE-Initiative/simscale`. Pass `--repo romoya-robotics/romoya-simscale` to every `gh pr` command. Never push or open PRs upstream.

## New user-visible behavior

For new user-visible behavior, submit separate PRs in this order. For all other changes, go directly to **Prepare each PR**.

1. Use the [product requirements document (PRD) template](../designs/_template/prd.md) to write `docs/designs/<name>/prd.md`. Submit only the PRD.
2. After the user merges the PRD, use the [design template](../designs/_template/design.md) to write `design.md` in the same folder. Submit a design-only PR.
3. After the user merges the design, write the tests and implementation. Link both documents in each implementation PR.
4. In the final implementation PR, run every test in the design's **Verification** table unless an applicable guide requires skipping it. Explain each skip. For each requirement ID, report **met**, **unmet**, or **unverified**.

## Prepare each PR

1. For a new branch, run `git fetch origin main` and branch from `origin/main`. For an existing PR, use its branch.
2. Before adding behavior or fixing a bug, write a test and verify it fails for the expected reason. For a refactor, verify that tests cover the behavior and pass before and after. If only a simulator run can test the change, follow the [Isaac Sim guide](isaac-sim.md).
3. Run the checks in every applicable guide. For documentation, verify links, examples, and any commands you can run.
4. Before committing, check for symlinks from the repo root. Stop if `find . -type l -print` lists any path or `git ls-files --stage` shows mode `120000`.
5. Follow the [review process](review.md) before opening the PR.
6. Open or update the PR using the [PR template](../../.github/pull_request_template.md). Replace all prompts. If CI fails, fix the cause. Report the PR as ready only after CI passes.
