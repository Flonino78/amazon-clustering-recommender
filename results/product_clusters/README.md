# Product K-Means | Week 3 validation

## Question and method

Global popularity gives the same order to every user before seen items are filtered.
Can a user's history of product clusters improve that order? Fit K-Means with ten
initializations and seed 42 on one row for each of the 25,527 training products.
Select their rows by parent ASIN from the Week 2 matrix. The full representation
includes platform, type, brand, age rating, price band and standardized log training
popularity. Compare 10, 20 and 40 clusters, then remove the popularity column at 20.

For cluster c, let H_c count distinct seen products in the user's available history,
M_c count training interactions in c, N count all training interactions and n_i
count those for product i. Rank unseen eligible items by
`n_i * (H_c / M_c + 5 / N)`. This combines a cluster preference smoothed with
five prior interactions and item popularity within the cluster. With empty history
it recovers the popularity order. Ties use ascending product ID. The ablation
removes popularity from the clustering distance only; ranking still uses counts.

## Results

Team validation split, 94,762 target users; all received ten eligible unseen products.
Figures are percentages, except distinct products and the paired differences in
percentage points. Intervals use the team's paired user bootstrap (1,000 draws).

| Configuration | HitRate@10 | NDCG@10 | Distinct recommended | Coverage |
|---|---:|---:|---:|---:|
| Popularity | 2.6783 | 1.3568 | 20 | 0.078% |
| 10 clusters | 2.6762 | 1.3552 | 87 | 0.341% |
| 20 clusters | 2.7258 | 1.3508 | 188 | 0.736% |
| 40 clusters | 2.6593 | 1.3417 | 427 | 1.673% |
| 20 clusters, omit popularity feature | 2.1137 | 1.0778 | 255 | 0.999% |

At 20 clusters the model hits 45 extra targets in aggregate. The HitRate
difference is +0.0475 points (95% interval +0.0116 to +0.0844), while the NDCG
difference is -0.0060 points (-0.0267 to +0.0136). This is a small validation
gain on hits, with no demonstrated gain in ranked quality. More clusters increase
coverage here without improving hit rate. Removing the popularity feature at fixed
cluster count lowers both metrics. Results are exploratory after comparing several
configurations on the same validation split. The team should freeze its choice
before a final test run.

## Reproduce

From the repository root, generate the Week 2 encoding, splits, candidates and
baseline reference as described in the evaluation guide. Use the actual raw-data
paths on your machine. Run:

```bash
D=data/processed/Video_Games
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m scripts.evaluate_model --model src.models.baselines:PopularityRecommender \
  --name popularity --family baselines --splits "$D"
for config in configs/product_clusters/product_kmeans*.json; do
  python -m scripts.evaluate_model \
    --model src.models.product_clusters:ProductClusterRecommender \
    --params-file "$config" --name "$(basename "$config" .json)" \
    --family product_clusters --splits "$D" --encoding "$D/encoding" || break
done
```

The evaluator records clean local commit 662e6a3. Its complete source tree is
05342e4d84abed17e2ef46abea939fcc04bfcb16, identical to published commit
17f652ccf5b5287add44db99180b1f6dc41557b2. The full evaluation ran with Python
3.14.6 and scikit-learn 1.9.1. The model's alignment, filtering and cold-start
regression also passed in Python 3.11. The full 3.11 evaluation remains unverified.
Only aggregates are published.
