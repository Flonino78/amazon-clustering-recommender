# AI output audit — Pierre-Louis LACORDE (working notes, DRAFT)

Tool: Claude Code. Only incidents that really happened. "Caught by" says who noticed.

## 1. The model did not fit the team's runner (2026-12-07, found 2026-12-09)

- **AI output:** `CustomerClusterRecommender.fit` expected the product table as a DataFrame.
- **Flaw:** the common runner passes an `ItemFeatures` object, so `scripts/evaluate_model.py`
  crashed with this model. The code had been written before the runner was merged and was
  not re-checked against it when it arrived.
- **Evidence:** `_product_attributes` read `.columns` on the object; item 1 of Raphaël's
  repository review of 2026-12-09.
- **Caught by:** an integration check by the assistant, and Raphaël's review.
- **Correction:** read `.products` when present, refuse clearly when there is no table.
- **Verification:** new tests passing an `ItemFeatures`; 38 tests passed; commit `9ff3b52`.

## 2. The experiment script bypassed the common evaluation (2026-12-07, found 2026-12-09)

- **AI output:** `scripts/run_experiment.py` reloaded the data, recomputed popularity and
  called `evaluate_model` by hand.
- **Flaw:** no `config.json`, no recorded commit, nothing in the shared results table, so
  the results could not be compared or traced like the others.
- **Evidence:** item 2 and problem 4 of Raphaël's review.
- **Caught by:** Raphaël.
- **Correction:** the script now calls `load_protocol_data` and `run_evaluation`.
- **Verification:** same scores as before (4.066 %), rows present in
  `results/validation_results.csv`.

## 3. Wrong expected value in a unit test (2026-12-07)

- **AI output:** a test with a hand-computed expected recommendation list.
- **Flaw:** two products were tied and the tie is broken alphabetically; the expected list
  was wrong.
- **Evidence:** the test failed when first run.
- **Caught by:** running the tests.
- **Correction:** expected list changed to `["p1", "p2"]`; the code was right.
- **Verification:** tests passed.

## 4. A temporary copy left by the assistant blocked git (2026-12-09)

- **AI output:** to test the merge without touching my branch, the assistant created a
  temporary git worktree, then tried to remove it.
- **Flaw:** the removal failed (permission denied, probably OneDrive locking the folder) and
  the leftover was not reported at once. Later my `git commit` looped on "Deletion of
  directory '.git/worktrees/amazon-eval/logs' failed. Should I try again? (y/n)".
- **Evidence:** screenshot of my terminal.
- **Caught by:** me.
- **Correction:** answer `n`; the commit itself had succeeded. Delete the folder by hand with
  OneDrive paused.
- **Verification:** the commit was present in `git log`; on 2026-12-10 the leftover folder
  was no longer in `.git/worktrees`.

## 5. Git instructions based on an outdated state (2026-12-09)

- **AI output:** "run `git pull origin main --no-edit`", saying the working tree was clean
  when last checked.
- **Flaw:** an earlier merge, started on the assistant's own instructions, was still
  unfinished, so the command failed.
- **Evidence:** terminal output "You have not concluded your merge (MERGE_HEAD exists)".
- **Caught by:** me.
- **Correction:** checked the real state, then concluded or aborted the merge.
- **Verification:** the new branch was created from an up-to-date `main`.
