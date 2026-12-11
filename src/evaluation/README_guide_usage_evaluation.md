# Evaluating a model: integration guide

Owner: Raphaël. Read this before evaluating a model. The aim is that every result in the report is computed in exactly the same way, so that comparisons with popularity are valid.

## 1. Prerequisites (once per machine)

Run from the repository root:

```bash
python -m src.data.splits --reviews data/raw/Video_Games.csv --out data/processed/Video_Games
python -m src.data.candidates --splits data/processed/Video_Games
python -m scripts.run_baselines --splits data/processed/Video_Games --out results/baselines --bootstrap
python -m src.features.product_table --meta data/raw/meta_Video_Games.jsonl.gz --out data/processed/Video_Games
python -m src.features.product_encoding --products data/processed/Video_Games/product_features.csv --train data/processed/Video_Games/train.parquet --out data/processed/Video_Games/encoding
```

The split is deterministic, so everyone regenerates identical files. The popularity per-user file written by `run_baselines` is the reference for the paired comparison.

Sanity check: this run must reproduce HitRate@10 = 2.68 % and NDCG@10 = 1.36 %.

```bash
python -m scripts.evaluate_model --model src.models.baselines:PopularityRecommender --params-file configs/baselines/popularity.json --name popularity --family baselines --splits data/processed/Video_Games
```

## 2. What your model must implement

```python
class MyRecommender:
    def __init__(self, n_clusters: int = 20, seed: int = 42):
        self.n_clusters = n_clusters
        self.seed = seed

    def fit(self, train_interactions, item_features=None):
        # Learn only from train_interactions (and item_features). Return self.
        return self

    def recommend(self, user_ids, candidate_items, seen_interactions, k=10):
        # Return a pandas DataFrame with the recommendation schema below.
        ...
```

- **Constructor**: every setting you tune (number of clusters, feature groups, weights, seed) is a keyword argument with a default value. The script passes them from `--params`, and they are saved in `config.json`.
- **`fit`** receives only the training interactions. Validation and test targets are never passed to a model. Do not read the parquet files yourself inside the model.
- **`recommend`** receives:
  - `user_ids`: the users to score (every target user);
  - `candidate_items`: the shared catalogue (25,527 products with at least one training interaction). Recommend only these;
  - `seen_interactions`: the history available at prediction time. Exclude every product the user has already seen. Use `src.data.interactions.group_seen_items(seen_interactions)` to get `{user_id: set of parent_asin}`.

`PopularityRecommender` in `src/models/baselines.py` is a short complete example to copy from.

### Recommendation schema

| Column | Type | Rule |
|---|---|---|
| `user_id` | string | only requested users |
| `parent_asin` | string | only candidate products, never already seen, no duplicate per user |
| `rank` | int | 1, 2, 3, … with no gap, per user |
| `score` | float | higher = more recommended |

At most `k` rows per user. Fewer is allowed (counted as `users_with_fewer_than_k`). A user without any row counts as a miss. Never drop a user to look better.

## 3. Item features

With `--encoding` and/or `--products`, `fit` receives an `ItemFeatures` object (`src/evaluation/runner.py`):

| Attribute | Content |
|---|---|
| `matrix` | Florentin's encoded sparse matrix (CSR) |
| `item_ids` | `parent_asin` of each matrix row |
| `feature_names` | column names of the matrix |
| `products` | unencoded product table indexed by `parent_asin` (platform, product_type, brand, age_rating, price) |
| `rows_for(items)` | matrix row positions for a list of `parent_asin` |

**Always align by `parent_asin`**:

```python
rows = item_features.rows_for(candidate_ids)   # raises KeyError if a product has no row
X = item_features.matrix[rows]                  # rows in the same order as candidate_ids
```

The matrix order is not the candidate order. Using row positions directly silently attaches the wrong features to products. Without `--encoding`/`--products`, `item_features` is `None`.

## 4. Running an evaluation

```bash
python -m scripts.evaluate_model --model src.models.product_clusters:ProductClusterRecommender --params-file configs/product_clusters/product_kmeans_k20.json --name product_kmeans_k20 --family product_clusters --splits data/processed/Video_Games --encoding data/processed/Video_Games/encoding --products data/processed/Video_Games/product_features.csv
```

- `--params-file` takes a JSON file such as `{"n_clusters": 20, "seed": 42}`. On Windows PowerShell it is easier than quoting JSON in `--params`. Every configuration lives in `configs/<family>/<name>.json` and is listed in `configs/registry.csv` (see `configs/README.md`).
- `--name` is the file name of the config without `.json` (`product_kmeans_k10`, …). Rerunning the same name replaces its row.
- `--family` is the config folder: `baselines`, `product_clusters`, `customer_clusters`, `hybrid`, `item_knn` or `text_similarity`.
- To evaluate every registered configuration from one clean commit, use `python -m scripts.run_all` (docstring of `scripts/run_all.py`).
- `--no-bootstrap` makes runs faster while debugging. Use the bootstrap for every result you report.
- Pierre-Louis's `scripts/run_experiment.py` can import `load_protocol_data`, `load_item_features`, `import_model` and `run_evaluation` instead of the command line.

## 5. Outputs

| File | Content | Commit? |
|---|---|---|
| `results/<family>/validation/<name>/summary.json` | metrics, intervals, comparison | optional, after review |
| `results/<family>/validation/<name>/config.json` | parameters, policies, git commit | optional, after review |
| `results/<family>/validation/<name>/per_user.parquet` | rank, hit, ndcg per user | **never** (user IDs) |
| `results/<family>/validation/<name>/paired_vs_popularity.json` | paired bootstrap vs popularity | optional, after review |
| `results/validation_results.csv` | shared table, one row per run | yes, with `git add -f` (aggregates only) |

`results/` is ignored by Git, so committing a reviewed aggregate file needs `git add -f <file>`.

## 6. How to read the result

- `hit_minus_popularity` and its interval come from a **paired** bootstrap: the same 1,000 user resamples for both models.
- `hit_beats_popularity = True` only if the lower bound of the 95 % interval is above zero. A higher mean with an interval crossing zero is not an improvement.
- Check `catalogue_coverage`. Popularity recommends about 20 products in total. Higher coverage is a useful finding even without a HitRate gain.
- Report negative results too (README, Models).

## 7. What the evaluator refuses

`evaluate_model` raises an error, rather than computing a score, when:

- a required column is missing, or a value is missing;
- ranks are not 1, 2, 3, … per user, or `rank` is not an integer;
- a product is recommended twice to the same user, or a user gets more than `k` products;
- a product is outside the candidate catalogue;
- a product was already seen by the user;
- a user who was not requested appears.

Fix the model. Never filter the targets or the users to make the error disappear.

## 8. Rules that protect the comparison

1. Tune only on **validation**. `--split test` is refused unless `--confirm-frozen` is given, and that flag is used once, for the final run decided by the whole group.
2. Fit every train-dependent transformation (scaling, K-Means, profiles) on training data only.
3. Use fixed seeds (K-Means `random_state`, sampling) and put them in the parameters.
4. Run from a committed version when you report a result: `config.json` records the git commit and whether there were uncommitted changes.
5. If a result looks wrong (below random, 100 % coverage, a runtime far from the others), tell Raphaël before reporting it.
