# Prompt log — Pierre-Louis LACORDE (working notes, DRAFT)

Tool: Claude Code. Prompts are copied as typed (in French, with typos); an English gloss
follows. Several are short approvals: the substance is in the proposal that preceded them,
which is summarised under "Context". The "My own check" lines are for me to fill in.

## 1. Customer profiles: platform families first (2026-12-07)

**Prompts**
> on peut faiure le persona piru cghaque categorie d'acht ? on fazit pzr fzmille pis detzille si on le temps ou le deux combiend ?

> oui code les profils, famille d'abord

("Can we build a persona for each purchase category? By platform family first, then
detailed if we have time, or both?" — "Yes, code the profiles, families first.")

**Context, assumptions and constraints.** Profiles must be learned on `train.parquet` only.
Product attributes come from Florentin's product table. Reviews are implicit interactions,
not proven purchases.

**Output used.** `src/models/customer_clusters.py` (profiler, platform normalisation,
families, later the detailed and combined modes) and hand-checked tests.

**Checks performed by the assistant.** Unit tests on a tiny synthetic fixture; scaling and
imputation fitted on train only; with one cluster the ranking equals popularity.

**Resulting changes.** Merged in pull request #4. Detailed platforms later beat families on
validation (HitRate@10 4.07 % against 3.30 % with 50 clusters).

**My own check:** _to complete_

## 2. Making the model run with the team's common runner (2026-12-09)

**Prompts**
> je dois fair ele kmeans sur les costumers pour la step 3 as tu en connaissnace et la set 2 est bien merge fini ?

> Oui, fais-les

("I have to do the customer K-Means for step 3, do you know about it, and is step 2
merged?" with Raphaël's repository review attached — "Yes, do them.")

**Context, assumptions and constraints.** Raphaël's review listed what to fix: accept the
runner's `ItemFeatures` object, route `run_experiment.py` through `run_evaluation`, remove
the duplicate product loader, generate the real profiles. Validation only.

**Output used.** Changes to `customer_clusters.py`, a rewritten `scripts/run_experiment.py`,
two new tests.

**Checks performed by the assistant.** 38 tests passed; scores through the common runner were
identical to the earlier ones (4.066 % HitRate@10); the two runs were redone from committed
code so that `uncommitted_changes` is false.

**Resulting changes.** Commit `9ff3b52`; two rows in `results/validation_results.csv`.

**My own check:** _to complete_

## 3. Error analysis (2026-12-09)

**Prompt**
> Oui, analyse

("Yes, analyse" — answering the proposal to inspect about 100 missed cases, my Week 3 task.)

**Context, assumptions and constraints.** Compare popularity, the product K-Means and the
customer K-Means on the validation users. No user ID in anything committed.

**Output used.** `scripts/error_analysis.py` and the "Where the misses are" section of
`results/customer_clusters/README.md`.

**Checks performed by the assistant.** The overall hit rates match the official runs for
popularity and the customer model. The causes are assigned by fixed rules: **the 100 sampled
misses have not been read one by one.**

**Resulting changes.** Finding that the customer model loses to popularity when the target
is on a new platform family (0.83 % against 2.88 %), which led to the hybrid experiment.

**My own check:** _to complete_

## 4. Hybrid model (2026-12-09)

**Prompt**
> Oui, prépare l'hybride

("Yes, prepare the hybrid.")

**Context, assumptions and constraints.** Combine the two models through the common
interface; tune the weight on validation only; do not touch the test split.

**Output used.** `src/models/hybrid.py` (weighted fusion of ranks), `tests/test_hybrid.py`,
two configuration files.

**Checks performed by the assistant.** Weight 1 reproduces the customer model exactly
(4.066 %); unit tests for both end weights and the output format; the two selected weights
re-run with `scripts/evaluate_model.py` on committed code.

**Resulting changes.** Small gain (4.14 % against 4.07 % at weight 0.75). The initial idea
that mixing would exploit the complementarity of the models was only weakly confirmed: an
equal mix is worse than the customer model alone.

**My own check:** _to complete_
