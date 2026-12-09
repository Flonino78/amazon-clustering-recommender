# Can Simple Clustering Beat Popularity?

An Amazon product recommender using K-Means on product features and customer profiles.

**Team:** Florentin LEON, Raphaël LEROY-TURMEL, Pierre-Louis LACORDE.

## Current status

Week 1 specification has been submitted.

Implemented and pending review:

- `raph/splits`: interaction loading and quality checks, leave-last-out split, shared candidate catalogue, random and popularity baselines, shared evaluator (HitRate@10, NDCG@10, coverage, runtime), user bootstrap and unit tests.
- `flo/product-features`: product table built from raw metadata and train-fitted product encoding.

Not implemented yet: product clustering, customer profiles and clustering, hybrid model and experiment runner. Only baseline results on the **validation** split are reported below. The test split has not been used.

## Research question

Can product and customer clustering outperform a most-popular baseline for predicting the next product a customer reviews, without neural networks?

Reviews are implicit interactions and a proxy for interest. They do not establish that a purchase occurred. All ratings are treated as interactions in the initial experiment.

The primary experiment uses **Video_Games** from Amazon Reviews 2023. **Musical_Instruments** is a secondary robustness experiment after the primary pipeline works. Extending to all categories is outside the initial implementation scope.

## Data

Source: [Amazon Reviews 2023, McAuley Lab](https://amazon-reviews-2023.github.io/). Background paper: [Bridging Language and Items for Retrieval and Recommendation](https://arxiv.org/abs/2403.03952). 5-core files: [5-core data processing page](https://amazon-reviews-2023.github.io/data_processing/5core.html).

Place the files locally at:

```text
data/raw/Video_Games/
  Video_Games.csv              5-core interactions (pre-split, rating only)
  meta_Video_Games.jsonl.gz    product metadata
```

Download using the source's published links and applicable terms. Do not commit raw datasets, user histories, credentials, generated feature matrices or fitted models.

### Provenance

| File | Source | Local path | Size (bytes) | SHA-256 | Retrieved |
|---|---|---|---|---|---|
| Interactions | `https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/benchmark/5core/rating_only/Video_Games.csv.gz` | `data/raw/Video_Games/Video_Games.csv` | 47,244,051 | `2FB8FD6FB8B93A1A555E1AA4D46E3327E2BF345E9FB02A3BEA184A9BCE2BA4FA` | 30/11/2026 |
| Metadata | `https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw/meta_categories/meta_Video_Games.jsonl.gz` | `data/raw/Video_Games/meta_Video_Games.jsonl.gz` | 103,609,585 |  `D873F4E2F30D235E6975E4A6A1D05BCD6CA5556953618225ACEB550943557460` | 30/11/2026 |

The official interaction download is `Video_Games.csv.gz`. The local file is the decompressed CSV , so the checksum above is that of the local decompressed file. Columns: `user_id, parent_asin, rating, timestamp`.

Verified counts (interactions): 814,586 interactions, 94,762 users and 25,612 products. They match the submitted specification. The metadata count (137,269 records in the specification) has not been verified yet.

### Official splits

The 5-core page also provides leave-last-out files (`last_out_w_his`) and absolute-timestamp files (`timestamp_w_his`), which add a `history` column. The published leave-last-out counts are 625.1K / 94.8K / 94.8K ratings. Our local split gives 625,062 / 94,762 / 94,762, which is consistent at the published precision. A row-by-row comparison with the official files is still pending. The published absolute-timestamp counts (736.8K / 34.5K / 43.2K) will be the reference for the robustness experiment.

## Setup and exploration

Use a shared **Python 3.11** environment (team decision). The dependency list is an initial unpinned bootstrap list. Before submission, Flo must produce and verify a pinned `requirements.txt` in the environment used for the final run. `pytest` is included to run the tests.

With conda:

```bash
conda create -n ML_FinalProject_Amazon_Recommender python=3.11
conda activate ML_FinalProject_Amazon_Recommender
python -m pip install -r requirements.txt
```

Or with a virtual environment:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Exploration:

```bash
python scripts/explore_amazon.py --meta data/raw/Video_Games/meta_Video_Games.jsonl.gz --reviews data/raw/Video_Games/Video_Games.csv --out results/eda --export-items
```

For a smoke run, add `--max-lines 10000`. This reads the first rows and is not a random or representative sample. The script produces `rapport.md`, CSV summaries and plots. Run commands from the repository root.

The current exploration export is exploratory. It includes `average_rating`, `rating_number` and Best Sellers Rank, which must be excluded from model inputs. It also omits some planned fields, including deeper category levels needed for Legacy Systems and age rating. Flo will create the production feature table explicitly from raw metadata.

## Data preparation and baselines

Run from the repository root, in this order:

```bash
python -m pytest tests
python -m src.data.splits --reviews data/raw/Video_Games/Video_Games.csv --out data/processed/Video_Games
python -m src.data.candidates --splits data/processed/Video_Games
python -m scripts.run_baselines --splits data/processed/Video_Games --out results/baselines --bootstrap
```

Outputs (ignored by Git): `train.parquet`, `validation.parquet`, `test.parquet`, `split_report.json`, `candidates.csv` and `candidates_policy.json` in `data/processed/Video_Games/`; baseline summaries, per-user metrics and configuration in `results/baselines/`. The split is deterministic, so every member regenerates identical files from the same source file.

### Decisions

| Topic | Decision | Effect on Video_Games |
|---|---|---|
| Split | Leave-last-out per user: last event → test, second-to-last → validation, earlier events → train | 625,062 / 94,762 / 94,762 rows; every user has at least 3 training events |
| Chronological order and ties | Sort by `user_id`, `timestamp`, then `parent_asin` | 12 users have a timestamp tie on their last two events; the tie-break decides their holdout order |
| Data quality | Loading stops on missing IDs, ratings outside [1, 5], implausible timestamps, duplicate user–product pairs or users with fewer than 3 events | none found; timestamps are milliseconds, UTC, 1999-10-22 to 2023-09-02 |
| Candidate catalogue | Products with at least one training interaction, sorted by `parent_asin`, identical for all models | 25,527 products |
| Targets outside the catalogue | Kept in the evaluation as misses and counted | validation: 163 (0.17 %); test: 345 (0.36 %) |
| Already seen products | Excluded from every model's recommendations; the evaluator rejects any violation | — |
| Popularity count | One count per training interaction (same rule as the product encoding) | — |
| Validation history | `seen_interactions` = train; models fitted on train | — |

**Pending team decisions** (to freeze before the final test, same policy for every method):

1. Whether validation events enter the test-time user history (proposal: yes, train + validation).
2. Whether models are refitted on train + validation before the test. If so, the candidate catalogue and the product encoding must be rebuilt from train + validation.

### Baseline results (validation, 94,762 users, k = 10)

| Model | HitRate@10 | 95 % CI | NDCG@10 | 95 % CI | Catalogue coverage |
|---|---|---|---|---|---|
| Random (seed 42) | 0.038 % | [0.026, 0.050] % | 0.016 % | [0.011, 0.022] % | 100 % |
| Most popular | 2.68 % | [2.57, 2.78] % | 1.36 % | [1.30, 1.41] % | 0.08 % (≈ 20 products) |

Paired bootstrap (1,000 user resamples, seed 42), popularity minus random: HitRate +2.64 points [2.53, 2.74], NDCG +1.34 points [1.28, 1.40]. Both intervals exclude zero. The random HitRate matches its expected value (10 / 25,527 ≈ 0.039 %).

**Reference to beat on validation: HitRate@10 = 2.68 % and NDCG@10 = 1.36 %**, with a paired difference whose 95 % interval excludes zero.

## Repository layout and file owners

```text
src/data/                       Raph — loading, cleaning interactions, splits, candidates
src/features/                   Flo — product parsing, encoding, feature selection
src/evaluation/                 Raph — metrics, comparisons, bootstrap
src/models/baselines.py          Raph — random and most-popular
src/models/product_clusters.py   Flo — product clustering
src/models/customer_clusters.py  Pierre-Louis — profiles and customer clustering
src/models/hybrid.py             Pierre-Louis — score combination
scripts/explore_amazon.py        Raph — existing exploration
scripts/run_baselines.py         Raph — baseline evaluation
scripts/run_experiment.py        Pierre-Louis — future experiment entry point
tests/                          Raph — hand-checked split and metric tests
notebooks/                      One notebook per owner
configs/                        Shared settings, coordinated with the owner
data/raw/, data/processed/       Local data, ignored by Git
results/                        Separate output directory per experiment family
report/                         Pierre-Louis assembles individual contributions
ai_governance/                  Individual prompt and audit notes
```

Named implementation files above are planned unless already present. Avoid empty placeholder model implementations that could be mistaken for working code. Notebooks are optional presentation and exploration surfaces. Put reusable functions in `src/`.

## Data and model contracts

Agree on these contracts before independent implementation. Changes require notifying the affected owners.

| Artifact | Required contract | Owner |
|---|---|---|
| Interactions | `user_id`, `parent_asin` as strings; numeric rating; timestamp in milliseconds converted to UTC datetime | Raph |
| Splits | `train.parquet`, `validation.parquet`, `test.parquet` with the four interaction columns; deterministic ties (see Decisions) | Raph |
| Product table | One unique row per `parent_asin`; documented feature columns and missing-value policy | Flo |
| Candidate catalogue | `candidates.csv`: stable ordered product IDs, identical for all models; policy in `candidates_policy.json` | Raph |
| Recommendations | `user_id`, `parent_asin`, integer `rank` starting at 1, numeric `score`; unique items and up to 10 per user | Each model owner |
| Metrics | Same users, candidates, history exclusions and tie rules for all models, through `src.evaluation.metrics.evaluate_model` | Raph |

Common model interface:

```python
model.fit(train_interactions, item_features)
recommendations = model.recommend(
    user_ids, candidate_items, seen_interactions, k=10
)
```

`seen_interactions` contains only history available at the prediction time. Models return a pandas DataFrame following the recommendation schema. `evaluate_model` validates this schema before computing metrics and keeps users without recommendations as misses. Models must align product features by `parent_asin`, not by row position. Before integration, document handling of cold-start users/items, missing metadata and insufficient candidates. Count excluded cases. Do not silently remove difficult targets from evaluation.

## Features and preprocessing

Planned product features include platform, product type, brand, price band, age rating and `log1p` of interaction count computed from training interactions. User profiles include proportions by platform/product type, median known price and history length.

Fit top-brand selection, imputation, price-band boundaries, scaling, encoding and feature selection using training data only. Define unknown-category behavior. Keep product IDs aligned with matrix rows. Distinguish brand from store rather than treating them as interchangeable.

Exclude metadata `average_rating`, `rating_number` and Best Sellers Rank from model inputs. Historical metadata is unavailable: price and other attributes in the 2023 snapshot may differ from their value at interaction time. Report this limitation and consider an experiment excluding snapshot-sensitive fields. Five-core filtering also selects users/items using the observed dataset and limits generalization to a real shop.

## Models

| Model | Approach | Owner |
|---|---|---|
| Random baseline | Sample unseen eligible products with a fixed seed | Raph |
| Most-popular baseline | Rank by training interaction count and exclude seen items | Raph |
| Product clusters | K-Means on encoded products; rank products using the user's cluster preferences and training popularity | Flo |
| Customer clusters | K-Means on training-history profiles; rank by cluster interaction counts | Pierre-Louis |
| Hybrid | Normalize and combine the two model scores; tune weights on validation | Pierre-Louis |

Beating popularity is a hypothesis. Report a negative result with error analysis if it occurs. A targeted improvement such as item-based neighbours or title TF-IDF is optional and must follow the error analysis. A keyword demo is optional after the experimental pipeline is complete.

## Evaluation protocol

1. Reproduce the specified official leave-last-out protocol: all but the final two events per user for training, penultimate for validation, last for test. Timestamps and tied events have been checked (see Decisions); the row-by-row comparison with the official split files is pending.
2. Tune cluster counts, feature choices and hybrid weights on validation only. Rank the complete agreed eligible catalogue rather than an independently sampled set of negatives for each model.
3. Record the treatment of products absent from training and products already seen by the user. A candidate restriction changes the evaluated task and must be explicit.
4. Freeze configuration before the final test. Specify whether validation events enter test-time user history and whether the final model is refitted on train plus validation. Apply the same policy to every method.
5. Report HitRate@10, NDCG@10, catalogue coverage and runtime. With one relevant held-out item, Recall@10 equals HitRate@10 and NDCG is `1 / log2(rank + 1)` for a hit, otherwise zero.
6. Use 1,000 user bootstrap resamples for 95% intervals. Compare models using paired per-user metric differences on the same bootstrap samples. Non-overlap of separate model intervals is not required to establish an improvement.
7. As robustness checks, reproduce the official absolute-timestamp split described in the specification and then the secondary category if feasible. Verify published cutoffs and their units before use. Leave-last-out is chronological within users but can still mix calendar periods between users.

The evaluator has been checked on small hand-computed rankings in `tests/`: hit at rank 1, hit at rank 10, missing target, user without recommendations, repeated recommendation, already-seen item, item outside the catalogue and coverage. The split checks reject train/validation/test overlap and duplicate user–product pairs.

## Florentin's roadmap

| Phase | Tasks | Deliverable / dependency |
|---|---|---|
| Start | Initialize repository and ignore rules; agree file contracts with team | Shared structure and ownership |
| Week 2, first delivery | Parse raw metadata into product IDs, platform, type, brand, age rating and cleaned price; document missingness and parsing errors | Minimal product table lets Pierre-Louis start profiles |
| Week 2, completion | Implement train-fitted transformations and deterministic matrix alignment; save preprocessing configuration | Reproducible product features, quality report and feature dictionary |
| Week 3 | Fit product K-Means, implement ranking, evaluate through Raph's code; compare cluster counts and feature groups on validation | Product recommender and validation experiment table |
| Week 4 | Freeze best configuration; provide plots, feature discussion, results and report section | Product model contribution to final run and report |

Owned paths: `src/features/`, `src/models/product_clusters.py`, `notebooks/02_product_features.ipynb`, `results/product_clusters/`. Flo coordinates root dependency changes. Product metadata parsing can start immediately; train-derived transforms wait for Raph's train split.

## Raphaël's roadmap

| Phase | Tasks | Deliverable / dependency |
|---|---|---|
| Start | Add existing exploration; document dataset retrieval and actual file schemas | Reproducible EDA and source manifest |
| Week 2, first delivery | Validate identifiers, duplicates, timestamps; obtain or reconstruct benchmark splits; define candidates and eligibility | Splits unblock both modelling paths |
| Week 2, completion | Implement random/popularity, common ranking metrics and hand-checked examples | Baseline scores and reliable evaluation entry point |
| Week 3 | Evaluate submitted predictions consistently; maintain results table and investigate metric discrepancies | Comparable validation results |
| Week 4 | Run final evaluation with paired bootstrap; implement temporal robustness split; write methodology/results contributions | Final metrics, uncertainty and baseline comparisons |

Owned paths: `src/data/`, `src/evaluation/`, `src/models/baselines.py`, `scripts/explore_amazon.py`, `scripts/run_baselines.py`, `tests/`, `notebooks/01_eda.ipynb`, `results/baselines/`. Raph coordinates evaluation settings and metric corrections.

## Pierre-Louis's roadmap

| Phase | Tasks | Deliverable / dependency |
|---|---|---|
| Start | Define experiment runner inputs/outputs with the other owners; develop profile builder against a labelled tiny fixture | Integration contract without waiting for full data |
| Week 2 | Build user profiles from training history and Flo's minimal product table; handle unknown features | User profile table and preprocessing |
| Week 3 | Implement customer K-Means and cluster-popularity ranking; inspect roughly 100 missed cases across models | Customer model, error categories and examples |
| End of Week 3 | If both models are available, normalize/combine scores and tune hybrid weight on validation | Hybrid comparison |
| Week 4 | Integrate the experiment run, assemble report/slides and submission archive; optional search demo only if time permits | Reproducible final delivery |

Owned paths: `src/models/customer_clusters.py`, `src/models/hybrid.py`, `scripts/run_experiment.py`, `notebooks/03_customer_analysis.ipynb`, `results/customer_clusters/`, `results/hybrid/`. Pierre-Louis assembles the report and governance documents. Tiny synthetic fixtures are development checks, not evidence of real performance.

## Parallel delivery milestones

| Milestone | Flo | Raph | Pierre-Louis |
|---|---|---|---|
| Shared kickoff | Structure, product schema | Split/candidate contract | Runner contract |
| First usable artifacts | Minimal product table | Splits and candidate catalogue | Profile builder on tiny fixture |
| Week 2 complete | Feature pipeline | Baselines and metrics | Real user profiles |
| Week 3 complete | Validated product model | Shared validation comparison | Customer model, error analysis, possible hybrid |
| Week 4 complete | Product contribution | Final metrics and uncertainty | Integrated report and archive |

No calendar deadlines are assumed. Adjust dates together based on the course schedule. Integration/runner ownership assigned to Pierre-Louis and interaction preparation assigned to Raph are organizational proposals extending the submitted specification.

## Git collaboration

Keep `main` runnable. Use a short branch per task, such as `flo/product-features`, `raph/baselines` or `pl/customer-profiles`. Each owner changes their own modules. Coordinate contract changes before implementing them. Open small pull requests, request another student's review and merge before dependent work continues. Fetch the latest `main` before creating a new task branch.

```bash
git switch main
git pull --ff-only
git switch -c flo/product-features
# Edit files owned by the task, then inspect changes.
git status
git add src/features
git commit -m "Build clean product feature table"
git push -u origin flo/product-features
```

Replace the branch and paths for your task. Do not share edited notebooks. Generate plots/results in the owner's folder and commit only small reviewed figures/tables needed for reporting. Never commit API tokens, raw histories or local environments. Flo coordinates `requirements.txt`; Raph coordinates evaluation settings; Pierre-Louis coordinates the assembled report and governance files.

## Course governance and submission

All deliverables and the presentation are in English. Each student must understand and justify their own code and methodological choices.

- `CONTRIBUTIONS.md` maps module ownership and concrete work.
- Each student keeps their own prompt/audit notes in `ai_governance/<name>/` to avoid concurrent edits.
- Pierre-Louis consolidates 4–6 substantial interactions into `PROMPT_LOG.md`, including at least one per student, with actual assumptions, constraints and verification.
- Consolidate at least four real AI errors and their corrections in `AI_AUDIT.md`, including at least one per student. Do not invent incidents or claim that unverified issues have been fixed.
- The handout asks for four modules with one owner per student but allows groups of 2–4. Our three-person proposal assigns four modules to three owners in `CONTRIBUTIONS.md`; confirm the intended interpretation with the instructor.
- Prepare `Group_XX_DS_Project.zip` with pinned `requirements.txt`, `notebooks/` or `src/` using relative paths, `report/Report_Group_XX.pdf`, `ai_governance/`, `CONTRIBUTIONS.md`, `PROMPT_LOG.md`, and `AI_AUDIT.md`. Replace `XX` with the actual group number.

Course weighting: definition/data 15%, preparation/baseline 25%, model experiments 30%, final report/presentation 30%. The final report must describe data limitations, errors and failed experiments as well as successful results.