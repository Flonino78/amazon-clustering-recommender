# Hybrid | customer K-Means + product K-Means, validation

## Question and method

The customer K-Means beats popularity when the target is on a platform family the user
already knows, and loses to it on a new family
(`results/customer_clusters/README.md`). The product K-Means ranks like popularity. Can
mixing the two do better than the customer model alone?

`src/models/hybrid.py`: each model returns its top 100 for every user. A product at
position r of a list gets 1 − (r − 1) / 100 points, 0 if it is absent. Final score =
w × customer points + (1 − w) × product points; ties by training popularity, then product
ID. Components: customer K-Means (`detailed`, 50 clusters) and product K-Means (20
clusters), seed 42, both fitted on train. `w = 1` is the customer model, `w = 0` the
product model (checked by unit tests).

## Weight sweep (exploratory)

Team validation split, 94,762 users. Percentages; differences in percentage points against
the customer model alone, paired user bootstrap (95 % interval).

| w | HitRate@10 | NDCG@10 | HitRate − customer | NDCG − customer |
|---:|---:|---:|---|---|
| 1.00 | 4.066 | 2.129 | reference | reference |
| 0.90 | 4.124 | 2.173 | +0.058 (+0.009, +0.104) | +0.044 (+0.019, +0.068) |
| 0.75 | 4.144 | 2.169 | +0.078 (+0.005, +0.153) | +0.040 (+0.001, +0.081) |
| 0.50 | 3.839 | 1.976 | −0.227 (−0.339, −0.120) | −0.154 (−0.207, −0.099) |
| 0.25 | 3.159 | 1.659 | −0.906 (−1.031, −0.781) | −0.470 (−0.536, −0.404) |
| 0.00 | 2.684 | 1.356 | −1.382 (−1.521, −1.245) | −0.773 (−0.846, −0.700) |

## Runs in the shared table

`scripts/evaluate_model.py` on committed code (commit `e7674fb`), rows `hybrid_w90` and
`hybrid_w75` of `results/validation_results.csv`. Differences against popularity.

| Run | HitRate@10 | NDCG@10 | HitRate − popularity (95 %) | NDCG − popularity (95 %) | Coverage |
|---|---:|---:|---|---|---:|
| `hybrid_w90` | 4.124 | 2.173 | +1.446 (+1.314, +1.588) | +0.816 (+0.745, +0.888) | 1.84 % |
| `hybrid_w75` | 4.144 | 2.169 | +1.466 (+1.343, +1.596) | +0.813 (+0.742, +0.877) | 1.99 % |

## Reading

- With w = 0.90 or 0.75 the hybrid is above the customer model on both metrics, and the
  intervals exclude zero. The gain is small: about 0.06 to 0.08 points of HitRate on 4.07.
- An equal mix is worse than the customer model alone. A fixed weight does not exploit the
  fact that the two models miss different users; that would need to know, per user, when
  the habits will change, which we have not tried to predict.
- The weight was chosen among four values on the same validation split, so the gain is
  probably optimistic. The team should freeze the choice before the single test run.
- In our Python 3.11 environment the product model alone (w = 0) gives 2.684 % HitRate,
  against 2.726 % for `product_kmeans_k20` in the shared table, which was run with
  Python 3.14.6. The cause has not been checked.

## Reproduce

From the repository root, after the splits, candidates, baselines, product table and
encoding of the evaluation guide:

```bash
D=data/processed/Video_Games
python -m scripts.evaluate_model --model src.models.hybrid:HybridRecommender \
  --params-file configs/hybrid/hybrid_w90.json --name hybrid_w90 --family hybrid \
  --splits "$D" --encoding "$D/encoding" --products "$D/product_features.csv"
```

Aggregates only: no user ID in this file. The test split was not used.
