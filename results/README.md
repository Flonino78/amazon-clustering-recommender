# Experiment outputs

Same layout for every model family, so that one model can be read like another.

```text
results/
  validation_results.csv        shared table, one row per run name (committed)
  test_results.csv              same columns, frozen runs only (committed)
  validation_rerun_check.csv    previous vs regenerated score of every run (committed, scripts/run_all.py)
  test_rerun_check.csv          same for test (committed)
  <family>/README.md            results note of the family (committed)
  <family>/<split>/<run_name>/  summary.json, config.json, paired_vs_popularity.json,
                                per_user.parquet (ignored by Git: user IDs)
```

## Families

| Family | Run names | Owner | Configs | Notes | Frozen run |
|---|---|---|---|---|---|
| `baselines` | `popularity`, `random` | Raphaël | `configs/baselines/` | `baselines/README.md` | both |
| `product_clusters` | `product_kmeans_*` | Florentin | `configs/product_clusters/` | `product_clusters/README.md` | `product_kmeans_k20` |
| `customer_clusters` | `customer_kmeans_*` | Pierre-Louis | `configs/customer_clusters/` | `customer_clusters/README.md` | `customer_kmeans_detailed_k50` |
| `hybrid` | `hybrid_*` | Pierre-Louis | `configs/hybrid/` | `hybrid/README.md` | `hybrid_grid_best` |
| `item_knn` | `item_knn_*` | Raphaël | `configs/item_knn/` | `item_knn/README.md` | `item_knn_w5_a10_r05_undirected` |
| `text_similarity` | `title_tfidf_*`, `blair_title`, `tfidf_reviews`, `blair_reviews` | Florentin, Raphaël | `configs/text_similarity/` | `text_similarity/README.md` | `title_tfidf_ngram2`, `blair_title`, `tfidf_reviews`, `blair_reviews` |

The list of runs is `configs/registry.csv`; the frozen choice is explained in
`configs/FROZEN_CONFIGS.md`. To get the family of a row of the results tables, join on `name`
with the registry.

## Family note template

Each `<family>/README.md` uses the same sections, in this order:

1. **Question and method**: what the model tests and how it ranks products.
2. **Configurations tried**: every run name of the family and which one is frozen.
3. **Validation results**: table read from `validation_results.csv` (HitRate@10, NDCG@10,
   coverage, paired difference with popularity).
4. **Test results**: frozen run only, from `test_results.csv`.
5. **Reading**: what the numbers show, nothing more.
6. **Limits**.
7. **Reproduce**: the exact command.

Longer analyses (error analysis, diagnostics) go in extra `.md` files of the same folder,
linked from the family README.

## Rules

- Every reported score comes from `scripts/evaluate_model.py` or `scripts/run_all.py`, which
  record the commit and whether the working tree had uncommitted changes.
- Commit only aggregate tables and notes. Never commit `per_user.parquet` or any file with
  user IDs or review text.
- Final numbers come from one `scripts/run_all.py` run on a clean commit of `main`, in the team
  environment (Python 3.11).
