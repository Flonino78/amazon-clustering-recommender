# Item-kNN on transitions | validation

Owner: Raphaël. Configs: `configs/item_knn/`. Code: `src/models/item_knn.py`.

## Question and method

The error analysis of the clustering models showed that what other customers did next matters
more than product descriptions. Item-kNN on transitions asks: "customers who reviewed X then
reviewed Y". It uses no product description and no neural network. It is also the non-neural
control for a sequential model (both use the order of interactions).

Fit on training interactions only:

1. sort each user's history by `(timestamp, parent_asin)`, the split order;
2. for each pair (X at position p, Y at position p + d) with 1 ≤ d ≤ `window`, add
   `1 / d ** distance_decay` to C[X, Y]; `directed = false` also adds C[Y, X];
3. normalise: S[X, Y] = C[X, Y] / (n_X ** `alpha` × n_Y ** (1 − `alpha`)), n = training count.
   `alpha = 0.5` damps popular products, `alpha = 1` is close to P(Y | X).

Recommend: score(Y) = Σ over seen products H, from the most recent, `recency_decay` ** r × S[H, Y].
Seen products are excluded; ties (including no link) keep the popularity order, then product ID,
so a user without any link gets the popularity ranking.

## Configurations tried

16 configurations on validation, in three rounds (window, `alpha`, `recency_decay`, `directed`;
`distance_decay` = 1 everywhere). Selection rule, fixed before the last round: keep the simpler
configuration unless another one improves validation HitRate@10 by more than 0.2 point.
Frozen: `item_knn_w5_a10_r05_undirected`.

## Validation results

94,762 users, k = 10. Percentages; difference with popularity in points, paired 95 % interval
(1,000 user resamples). Source: `results/validation_results.csv`.

| Run | window | alpha | recency | directed | HitRate@10 | NDCG@10 | Coverage | HitRate − popularity |
|---|---:|---:|---:|---|---:|---:|---:|---|
| `item_knn_w1_a05_r07` | 1 | 0.5 | 0.7 | yes | 4.50 | 2.62 | 99.7 % | +1.82 [+1.66, +2.00] |
| `item_knn_w3_a05_r07` | 3 | 0.5 | 0.7 | yes | 5.59 | 3.26 | 99.8 % | +2.91 [+2.74, +3.10] |
| `item_knn_w3_a05_r10` | 3 | 0.5 | 1.0 | yes | 4.99 | 2.79 | 99.7 % | +2.31 [+2.13, +2.49] |
| `item_knn_w3_a05_r07_undirected` | 3 | 0.5 | 0.7 | no | 7.17 | 4.21 | 99.9 % | +4.49 [+4.30, +4.68] |
| `item_knn_w3_a075_r07` | 3 | 0.75 | 0.7 | yes | 8.08 | 4.74 | 99.3 % | +5.41 [+5.22, +5.60] |
| `item_knn_w3_a10_r07` | 3 | 1.0 | 0.7 | yes | 8.95 | 5.26 | 90.4 % | +6.27 [+6.08, +6.46] |
| `item_knn_w3_a10_r05` | 3 | 1.0 | 0.5 | yes | 9.29 | 5.49 | 89.7 % | +6.61 [+6.42, +6.80] |
| `item_knn_w3_a10_r07_undirected` | 3 | 1.0 | 0.7 | no | 10.01 | 5.90 | 89.1 % | +7.33 [+7.14, +7.54] |
| `item_knn_w5_a05_r07` | 5 | 0.5 | 0.7 | yes | 5.84 | 3.39 | 99.7 % | +3.16 [+2.98, +3.33] |
| `item_knn_w5_a10_r07` | 5 | 1.0 | 0.7 | yes | 9.11 | 5.35 | 90.4 % | +6.43 [+6.23, +6.62] |
| `item_knn_w5_a10_r05` | 5 | 1.0 | 0.5 | yes | 9.40 | 5.57 | 89.9 % | +6.73 [+6.53, +6.92] |
| `item_knn_w5_a10_r07_undirected` | 5 | 1.0 | 0.7 | no | 10.16 | 5.98 | 89.1 % | +7.48 [+7.30, +7.69] |
| `item_knn_w5_a10_r03_undirected` | 5 | 1.0 | 0.3 | no | 10.17 | 6.06 | 86.4 % | +7.49 [+7.30, +7.70] |
| **`item_knn_w5_a10_r05_undirected`** | 5 | 1.0 | 0.5 | no | **10.32** | **6.13** | 88.1 % | **+7.64 [+7.45, +7.85]** |
| `item_knn_w10_a10_r03_undirected` | 10 | 1.0 | 0.3 | no | 10.25 | 6.10 | 86.6 % | +7.57 [+7.38, +7.78] |
| `item_knn_w10_a10_r05_undirected` | 10 | 1.0 | 0.5 | no | 10.41 | 6.17 | 88.2 % | +7.73 [+7.54, +7.94] |

`item_knn_w10_a10_r05_undirected` is +0.09 point above the frozen run, below the 0.2 point
threshold: the simpler window 5 is kept.

## Test results

Not evaluated on test yet. Part of the final run (`configs/FROZEN_CONFIGS.md`).

## Reading

- Every configuration beats popularity by a wide margin: it is the best model of the project.
- Settings that matter: favouring popular successors (`alpha = 1`), counting products reviewed
  close together in both directions (`directed = false`), weighting recent products more
  (`recency_decay = 0.5`). The gain plateaus beyond a window of 5.
- `alpha = 1` lowers coverage (≈ 88 % against ≈ 99.7 % at `alpha = 0.5`): more hits, a less
  diverse catalogue.

## Limits

- 16 configurations compared on the same validation split: the selected score is optimistic.
  The test run measures it once.
- C mixes calendar periods between users (leave-last-out split), like popularity.
- Fitted on train only (no refit on train + validation, team decision).
- These rows were produced before the code was committed (`uncommitted_changes = True`) and six
  of them in a second conda environment. They are regenerated from one clean commit by
  `scripts/run_all.py`; differences are listed in `results/validation_rerun_check.csv`.

## Reproduce

```bash
D=data/processed/Video_Games
python -m scripts.run_all --splits "$D" --split validation --families item_knn
```
