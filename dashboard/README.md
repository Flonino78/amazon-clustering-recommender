# C'lazon: interactive recommendation dashboard

`Clazon.html` is a single self-contained page. The user enters **4 to 10 products** they have
already reviewed (order of addition = chronological order) and the **selected model returns
10 recommendations**, computed in the browser from the model fitted on train. A second panel
ranks all frozen models by validation HitRate@10, with 95 % intervals, NDCG@10, the test score
when it exists, and whether the model beats popularity.

## Build

Run from the repository root, in the project environment, after the splits, candidates,
product table and encoding exist (same inputs as `scripts/evaluate_model.py`):

```bash
python dashboard/build_dashboard.py \
  --splits data/processed/Video_Games \
  --encoding data/processed/Video_Games/encoding \
  --products data/processed/Video_Games/product_features.csv
python dashboard/preparer_photos.py   # optional: embeds the first photos for offline use
```

The script fits the frozen configurations of `configs/FROZEN_CONFIGS.md` with the repository
classes (train only), exports the fitted state the page needs, reads metrics from
`results/validation_results.csv`, `results/test_results.csv` and `results/baselines/*_summary.csv`,
and fills `clazon_template.html`. Titles and photo URLs are reused from the previous
`Clazon.html` (`--catalog-from`). Large arrays are stored as base64 binary. Useful options:
`--knn-neighbors N` (keep only the N strongest item-kNN links per product: lighter but
approximate; default 0 = all links, exact), `--without-tfidf` (lighter page), `--selfcheck`
(number of synthetic histories, default 20).

## Check the page against Python

The build calls the real `model.recommend()` on synthetic histories (random products, never
real users) and stores the expected top 10. The **"Vérifier contre Python"** button at the bottom
of the page replays them in JavaScript and reports, per model, how many top 10 are identical.

## What is simulated

| Model | In the page |
|---|---|
| Item-kNN on transitions (`item_knn_w5_a10_r05_undirected`) | yes, every link of the fitted model (exact) |
| Hybrid (`hybrid_grid_best`) | yes |
| Customer K-Means (`customer_kmeans_detailed_k50`) | yes |
| Product K-Means (`product_kmeans_k20`) | yes |
| Title TF-IDF (`title_tfidf_ngram2`) | yes, unless `--without-tfidf` |
| Popularity, random | yes (random draw differs from Python) |
| BLaIR titles, TF-IDF reviews, BLaIR reviews | metrics only: they need 768-d vectors or the user's own review text |

Only aggregates are written in the page (counts, clusters, centroids, co-occurrences, title
vectors), no user history. The interface text is in French; translate it before showing it in
an English-only deliverable.

To add a model: add an entry in `frozen_models()`, an export function in `build_dashboard.py`
and a function with the same `kind` in the `RECO` object of `clazon_template.html`.
