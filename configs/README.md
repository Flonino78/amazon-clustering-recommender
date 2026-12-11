# Model configurations

One rule for every model: **one run = one name = one JSON file = one row in the results tables**.

```text
configs/
  registry.csv              every run of the project, one row each (read by scripts/run_all.py)
  FROZEN_CONFIGS.md         the configurations selected on validation for the final test run
  <family>/<run_name>.json  constructor parameters of the model, nothing else
```

| Family folder | Model class | Owner | Item features passed to `fit` |
|---|---|---|---|
| `baselines/` | `src.models.baselines:PopularityRecommender`, `RandomRecommender` | Raphaël | none |
| `product_clusters/` | `src.models.product_clusters:ProductClusterRecommender` | Florentin | encoding |
| `customer_clusters/` | `src.models.customer_clusters:CustomerClusterRecommender` | Pierre-Louis | product table |
| `hybrid/` | `src.models.hybrid:HybridRecommender` | Pierre-Louis | encoding + product table |
| `item_knn/` | `src.models.item_knn:ItemTransitionRecommender` | Raphaël | none |
| `text_similarity/` | `TitleTfidfRecommender`, `BlairTitleRecommender`, `TfidfReviewRecommender`, `BlairReviewRecommender` | Florentin, Raphaël | product table for TF-IDF models, none for BLaIR (precomputed embeddings) |

## Conventions

- The file name (without `.json`) is the run name. It is used unchanged as `--name`, as the row
  name in `results/<split>_results.csv` and as the output folder
  `results/<family>/<split>/<run_name>/`.
- The folder is the family. It is used unchanged as `--family`.
- A JSON file holds only the keyword arguments of the model constructor, indented with 2 spaces.
  `{}` means the defaults (popularity has no parameter).
- Every JSON file has exactly one row in `registry.csv` (columns: `name`, `family`, `model`,
  `config`, `inputs`, `owner`, `frozen`, `label`). `inputs` is `none`, `encoding`, `products` or
  `encoding+products`. `frozen = true` marks the configuration kept for the test run (one per
  model, see `FROZEN_CONFIGS.md`). `label` is the short name used in plots.
- A new configuration = a new JSON file + a new registry row, in the same commit. Never edit a
  configuration that already has a score: create a new name.

## Run

```bash
# one run
python -m scripts.evaluate_model --model src.models.item_knn:ItemTransitionRecommender \
  --params-file configs/item_knn/item_knn_w5_a10_r05_undirected.json \
  --name item_knn_w5_a10_r05_undirected --family item_knn --splits data/processed/Video_Games

# every run of the registry, from a clean commit (see scripts/run_all.py)
python -m scripts.run_all --splits data/processed/Video_Games \
  --encoding data/processed/Video_Games/encoding \
  --products data/processed/Video_Games/product_features.csv --split validation
```
