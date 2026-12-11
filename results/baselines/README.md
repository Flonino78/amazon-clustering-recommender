# Baselines | random and popularity

Owner: Raphaël. Configs: `configs/baselines/`. Code: `src/models/baselines.py`.

## Question and method

What does a recommender score without any personalisation? Two references for every other model:

- `random`: ten unseen eligible products drawn uniformly, seed 42 (lower bound);
- `popularity`: the most reviewed training products the user has not seen, ties by product ID.
  It is the **reference of every paired comparison** (`hit_minus_popularity` columns).

## Configurations tried

| Run | Config | Frozen |
|---|---|---|
| `popularity` | `configs/baselines/popularity.json` (no parameter) | yes |
| `random` | `configs/baselines/random.json` (seed 42) | yes |

The first validation runs were made with `scripts/run_baselines.py` (random and popularity,
summary in `results/baselines/validation_summary.csv`, not committed) and with
`scripts/evaluate_model.py` under the name `popularity_check` (row of
`results/validation_results.csv`). Both are now run as `popularity` and `random` by
`scripts/run_all.py`, so they have one row each in the shared tables, like every model.

## Validation results

94,762 users, k = 10, 1,000 user bootstrap resamples (seed 42).

| Run | HitRate@10 | 95 % CI | NDCG@10 | 95 % CI | Coverage |
|---|---:|---|---:|---|---:|
| `random` | 0.038 % | [0.026, 0.050] % | 0.016 % | [0.011, 0.022] % | 100 % |
| `popularity` | 2.68 % | [2.57, 2.78] % | 1.36 % | [1.30, 1.41] % | 0.08 % (≈ 20 products) |

Source: `scripts/run_baselines.py --bootstrap` for random, row `popularity_check` for popularity.
Popularity minus random, paired: HitRate +2.64 points [2.53, 2.74], NDCG +1.34 points [1.28, 1.40].
The random HitRate matches its expected value (10 / 25,527 ≈ 0.039 %).

## Test results

`popularity` was evaluated on test on 2026-12-10 (commit `7333976`): HitRate@10 2.49 %, NDCG@10
1.26 %. `random` has not been evaluated on test yet. Both are part of the final run
(`configs/FROZEN_CONFIGS.md`).

## Reading

Popularity is a strong reference here: 5-core data concentrates interactions on a few products.
Every other model is reported as its paired difference with popularity on the same users.

## Limits

Popularity counts mix calendar periods between users (leave-last-out split), and the popularity
of 2023 products is computed on the whole training period.

## Reproduce

```bash
D=data/processed/Video_Games
python -m scripts.run_all --splits "$D" --split validation --families baselines
```
