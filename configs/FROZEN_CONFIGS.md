# Frozen configurations for the final test run

Status: proposed by Raphaël on 2026-12-10, to be confirmed by the whole group.

Rule: every configuration below is selected on **validation only** and must not change any more.
The final test run evaluates **all of them once**, with the same code and the same protocol.
A configuration whose test score has already been seen is never re-tuned.

## Test protocol (to confirm)

- Models are fitted on **train only** (no refit on train + validation).
- At test time, the history available to each model (`seen_interactions`) is **train + validation**.
- Candidates: the shared catalogue of 25,527 training products. Top 10, same evaluator, 1,000 paired bootstrap resamples, reference = popularity.
- One person runs every model from the same commit of `main`, in the project environment (Python 3.11).

This is the policy already used by `scripts/evaluate_model.py --split test` and by the first test run of 2026-12-10.

## Frozen models

| Family | Run name | Config | Owner | Validation HitRate@10 | Configs tried on validation |
|---|---|---|---|---:|---:|
| Baseline | `popularity` | none | Raphaël | 2.68 % | 1 |
| Baseline | `random` | seed 42 | Raphaël | 0.04 % | 1 |
| Product clusters | `product_kmeans_k20` | `configs/product_kmeans_k20.json` | Florentin | 2.73 % | 4 |
| Customer clusters | `customer_kmeans_detailed_k50` | to add as a config file | Pierre-Louis | 4.07 % | to document |
| Hybrid | `hybrid_grid_best` | `configs/hybrid_grid_best.json` | Pierre-Louis | 4.26 % | to document |
| Item-kNN on transitions | `item_knn_w5_a10_r05_undirected` | `configs/item_knn_w5_a10_r05_undirected.json` | Raphaël | 10.32 % | 16 |
| Title TF-IDF | `title_tfidf_ngram2` | `configs/title_tfidf_ngram2.json` | Florentin | 2.64 % | 2 |
| Title BLaIR (extension) | `blair_title` | `configs/blair_title.json` | Raphaël | 1.94 % | 1 |
| Review TF-IDF (extension control) | `tfidf_reviews` | `configs/tfidf_reviews.json` | Raphaël, reproduced by Florentin | 1.01 % | 1 |
| Review BLaIR (extension) | `blair_reviews` | `configs/blair_reviews.json` | Raphaël | 0.54 % | 1 |

Item-kNN selection rule, fixed before its last grid round: keep the simpler configuration unless
another one improves validation HitRate@10 by more than 0.2 point. `item_knn_w10_a10_r05_undirected`
(10.41 %, +0.09 point) was therefore not selected.

## Already run on test (2026-12-10, Pierre-Louis, commit 7333976)

`popularity`, `product_kmeans_k20`, `customer_kmeans_detailed_k50`, `hybrid_grid_best`.
Their configurations are frozen as of that run. The final run re-evaluates all models together so
that every reported test score comes from the same commit and protocol.

## Open points before the final run

- [ ] Pierre-Louis: list the configurations tried in the hybrid grid search (number and values).
- [ ] Pierre-Louis: add `configs/customer_kmeans_detailed_k50.json`.
- [ ] Group: confirm the test protocol above (fit on train only; test history = train + validation).
- [ ] Group: decide whether the text models get the "similarity + popularity" experiment. If yes, run it on validation **before** the final test run and update this table; if no, they stay frozen as above.
