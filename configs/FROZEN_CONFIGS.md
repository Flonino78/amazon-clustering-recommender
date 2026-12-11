# Frozen configurations for the final test run

Status: proposed by Raphaël on 2026-12-10, to be confirmed by the whole group.

Rule: every configuration below is selected on **validation only** and must not change any more.
The final test run evaluates **all of them once**, with the same code and the same protocol.
A configuration whose test score has already been seen is never re-tuned.

The machine-readable version of this table is the `frozen` column of `configs/registry.csv`
(`tests/test_registry.py` checks that both agree).

## Test protocol (to confirm)

- Models are fitted on **train only** (no refit on train + validation).
- At test time, the history available to each model (`seen_interactions`) is **train + validation**.
- Candidates: the shared catalogue of 25,527 training products. Top 10, same evaluator, 1,000 paired bootstrap resamples, reference = popularity.
- One person runs every model from the same commit of `main`, in the project environment (Python 3.11), with `scripts/run_all.py` (below).

This is the policy already used by `scripts/evaluate_model.py --split test` and by the first test run of 2026-12-10.

## Frozen models

| Family | Run name | Config | Owner | Validation HitRate@10 | Configs tried on validation |
|---|---|---|---|---:|---:|
| Baseline | `popularity` | `configs/baselines/popularity.json` | Raphaël | 2.68 % | 1 |
| Baseline | `random` | `configs/baselines/random.json` (seed 42) | Raphaël | 0.04 % | 1 |
| Product clusters | `product_kmeans_k20` | `configs/product_clusters/product_kmeans_k20.json` | Florentin | 2.73 % | 4 |
| Customer clusters | `customer_kmeans_detailed_k50` | `configs/customer_clusters/customer_kmeans_detailed_k50.json` | Pierre-Louis | 4.07 % | 2 in the shared table (more in local exploratory runs, see `results/customer_clusters/README.md`) |
| Hybrid | `hybrid_grid_best` | `configs/hybrid/hybrid_grid_best.json` | Pierre-Louis | 4.26 % | to document (grid search) |
| Item-kNN on transitions | `item_knn_w5_a10_r05_undirected` | `configs/item_knn/item_knn_w5_a10_r05_undirected.json` | Raphaël | 10.32 % | 16 |
| Title TF-IDF | `title_tfidf_ngram2` | `configs/text_similarity/title_tfidf_ngram2.json` | Florentin | 2.64 % | 2 |
| Title BLaIR (extension) | `blair_title` | `configs/text_similarity/blair_title.json` | Raphaël | 1.94 % | 1 |
| Review TF-IDF (extension control) | `tfidf_reviews` | `configs/text_similarity/tfidf_reviews.json` | Raphaël, reproduced by Florentin | 1.01 % | 1 |
| Review BLaIR (extension) | `blair_reviews` | `configs/text_similarity/blair_reviews.json` | Raphaël | 0.54 % | 1 |

Item-kNN selection rule, fixed before its last grid round: keep the simpler configuration unless
another one improves validation HitRate@10 by more than 0.2 point.
`item_knn_w10_a10_r05_undirected` (10.41 %, +0.09 point) was therefore not selected.

The random validation score comes from `scripts/run_baselines.py`; popularity was run as
`popularity_check`. Both get a regular `popularity` / `random` row with the final run.

## Already run on test (2026-12-10, Pierre-Louis, commit 7333976)

`popularity`, `product_kmeans_k20`, `customer_kmeans_detailed_k50`, `hybrid_grid_best`.
Their configurations are frozen as of that run. The final run re-evaluates all models together so
that every reported test score comes from the same commit and protocol; the first scores stay
visible in `results/test_rerun_check.csv`.

## Final run

From the repository root, on an up-to-date `main` with **no uncommitted change**
(`scripts/run_all.py` refuses otherwise), after the data preparation of the README and with the
local BLaIR embeddings and `review_texts.parquet` in `data/processed/Video_Games/`:

```bash
D=data/processed/Video_Games
ARGS="--splits $D --encoding $D/encoding --products $D/product_features.csv"

# 1. Plan only: checks configs, inputs and local files, loads nothing
python -m scripts.run_all $ARGS --split validation --dry-run

# 2. Regenerate every validation row from this commit (32 runs)
python -m scripts.run_all $ARGS --split validation --drop-orphans

# 3. Read results/validation_rerun_check.csv. If a frozen run changed, discuss it before step 4.

# 4. Test, frozen runs only, once
python -m scripts.run_all $ARGS --split test --confirm-frozen
```

Then commit `results/validation_results.csv`, `results/test_results.csv` and the two
`*_rerun_check.csv` files.

## Open points before the final run

- [ ] Pierre-Louis: list the configurations tried in the hybrid grid search (number and values) in `results/hybrid/README.md`.
- [x] Pierre-Louis: add `configs/customer_kmeans_detailed_k50.json` → added as `configs/customer_clusters/customer_kmeans_detailed_k50.json` (parameters of `scripts/run_experiment.py` defaults: 50 clusters, `detailed`, numeric weight 1.0, 15 platforms, seed 42). Pierre-Louis: confirm.
- [ ] Group: confirm the test protocol above (fit on train only; test history = train + validation).
- [ ] Group: decide whether the text models get the "similarity + popularity" experiment. If yes, run it on validation **before** the final test run and update this table; if no, they stay frozen as above.
