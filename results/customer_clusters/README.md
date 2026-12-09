# Customer K-Means | Week 3 validation

## Question and method

Do customers with similar histories buy similar products? Describe each of the 94,762
validation users by their **training** history only, cluster them with K-Means, and
recommend what the cluster reviewed most, without the products the user has already seen.

Profile of a customer (one row per user, learned on `train.parquet` only):

- share of the history per platform: 5 families (PlayStation, Xbox, Nintendo, PC, other)
  in `family` mode, or the 15 most frequent platforms in `detailed` mode (`both` uses both);
- share of the history per product type (6 types);
- median known price (log, scaled to [0, 1]; unknown prices filled with the training
  median, 33.75, plus a missing-price flag) and history length (log, scaled);
- platform spellings are normalised first (e.g. "Nintendo Wii" and "Wii" are one platform).

Real profiles: 94,762 users, 1,505 of them with no known price. 15 columns in `family`
mode, 26 in `detailed` mode. Every scaling bound comes from training data.

Ranking: K-Means (ten initialisations, seed 42) on the profile matrix. A user is sent to the
nearest cluster; products are ranked by their share of the cluster's training
interactions, ties by global popularity then product ID. Seen products are removed. With one
cluster the model is the popularity baseline, which the tests check.

## Results

Team validation split, 94,762 target users, all with ten eligible unseen products. Runs go
through the common runner (`scripts/run_experiment.py`): paired user bootstrap with 1,000
draws against popularity, code committed (`config.json` records the commit). Percentages;
differences in percentage points.

| Configuration | HitRate@10 | NDCG@10 | HitRate − popularity (95 %) | NDCG − popularity (95 %) | Coverage |
|---|---:|---:|---|---|---:|
| Popularity | 2.678 | 1.357 | | | 0.078 % |
| `family`, 50 clusters | 3.300 | 1.746 | +0.622 (+0.497, +0.746) | +0.389 (+0.324, +0.448) | 1.18 % |
| `detailed`, 50 clusters | **4.066** | **2.129** | **+1.388 (+1.252, +1.528)** | **+0.772 (+0.700, +0.845)** | 1.87 % |

Both configurations beat popularity on HitRate and on NDCG (interval above zero).
Platform detail matters: `detailed` is about 0.8 points of HitRate above `family`.

Earlier local runs, not in the shared table (same split, same code logic, exploratory):
`family` with 5, 20 and 50 clusters gives 3.25 to 3.33 %; `detailed` with 50 clusters gives
3.99 to 4.15 % over seeds 42, 1 and 7; `both` gives 4.01 to 4.17 %, and its difference with
`detailed` changes sign with the seed, so it is not shown to help.

Results are exploratory after comparing several configurations on the same validation
split. The team should freeze its choice before a final test run.

## Where the misses are

Models recommend their top 100 to each validation user (`scripts/error_analysis.py`).
Observed, HitRate@10 of popularity / customer model:

| Segment | Users | Popularity | Customer (`detailed`, 50) |
|---|---:|---:|---:|
| Target with at most 30 training interactions | 33,921 | 0.00 % | 0.00 % |
| Target with 31 to 200 training interactions | 38,019 | 0.00 % | 1.10 % |
| Target with more than 200 training interactions | 22,822 | 11.12 % | 15.04 % |
| Target platform family seen in the history | 70,625 | 1.96 % | 4.71 % |
| Target on a new platform family | 16,856 | 2.88 % | 0.83 % |
| Target platform unknown or "other" | 7,281 | 9.22 % | 5.33 % |
| History of 3 interactions or fewer | 30,451 | 2.88 % | 4.64 % |
| History of more than 30 interactions | 1,378 | 1.23 % | 1.31 % |

- The customer model hits 2,908 users that popularity misses and misses 1,593 that popularity
  hits: the two models fail on different users.
- The product K-Means (20 clusters) behaves like popularity in every segment.
- Hit rate by cluster (50 clusters, each with at least 539 users): from 0.99 % to 9.52 %.

Causes of the 90,909 customer-model misses, one per miss, by fixed rules (first that applies):

| Cause | Share |
|---|---:|
| Target with at most 5 training interactions | 8.6 % |
| Target on a platform family absent from the history | 17.1 % |
| Near miss (target ranked 11 to 100) | 11.8 % |
| History of 3 interactions or fewer | 17.7 % |
| Other (taste not captured) | 44.9 % |

These are rule-based labels, not hand-read cases. A random sample of 100 misses is saved
locally (`results/customer_clusters/error_analysis/sample_100_misses.csv`, no user ID) for
reading by hand. Reading it is still to do.

Not tested: why heavy users score lower. A possible reason is that popular products are
already in their history and are removed from their list.

## Limits

- Reviews are implicit interactions: a review does not prove a purchase.
- One validation split, one target per user. The test split was not used.
- Whether the validation target enters the test-time history, and whether models are refitted
  on train + validation, are pending team decisions.

## Reproduce

From the repository root, after the splits, candidates, baselines and product table of the
evaluation guide (Python 3.11):

```bash
D=data/processed/Video_Games
python -m src.models.customer_clusters --splits "$D" --products "$D/product_features.csv" --platform-mode detailed
python -m scripts.run_experiment --splits "$D" --products "$D/product_features.csv" --platform-mode detailed --clusters 50
python -m scripts.run_experiment --splits "$D" --products "$D/product_features.csv" --platform-mode family --clusters 50
python -m scripts.error_analysis --splits "$D" --products "$D/product_features.csv" --encoding "$D/encoding"
```

Aggregates only: no user ID in this file. Per-user files stay ignored by Git.
