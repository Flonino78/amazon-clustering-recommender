# Title TF-IDF | Validation experiment

## Why examine titles?

Of the 92,179 misses from the 20-cluster model, 22,723 (24.65%) had a validation target
sharing a rare title token with a product in that user's training history. This
diagnostic defines rare as present in at most 1% of candidate titles, using the
unigram analyzer below. Validation targets were used for this retrospective
diagnostic only. Lexical matches can identify a franchise or an accessory; a
shared term alone does not establish that the products are interchangeable.

## Model

Fit the vocabulary and inverse document frequencies on titles of the 25,527
training products. One title yields no usable tokens. Lowercase and strip accents,
use sublinear term frequencies and L2-normalize each product vector. Average
distinct seen-item vectors and normalize to form a user profile. Rank unseen
eligible items by cosine similarity, breaking ties by training popularity and
then product ID. An empty profile therefore falls back to training popularity.
Use the team's validation split and evaluator (94,762 users, top 10).

## Results

| Model | HitRate@10 | NDCG@10 | Catalogue coverage | Distinct recommended |
|---|---:|---:|---:|---:|
| Popularity | 2.6783% | 1.3568% | 0.08% | 20 |
| K-Means (20) | 2.7258% | 1.3508% | 0.74% | 188 |
| TF-IDF words | 2.6287% | 1.3551% | 84.42% | 21,551 |
| TF-IDF words + adjacent word pairs | 2.6424% | 1.3630% | 83.16% | 21,228 |

**title_tfidf_ngram1.** Paired differences versus popularity, in percentage points (95% bootstrap intervals over 1,000 user resamples): HIT -0.0496 [-0.1763, +0.1097]. NDCG -0.0017 [-0.0737, +0.0781]. 

**title_tfidf_ngram2.** Paired differences versus popularity, in percentage points (95% bootstrap intervals over 1,000 user resamples): HIT -0.0359 [-0.1688, +0.1235]. NDCG +0.0062 [-0.0660, +0.0856]. 

The unigram model hit 2,436 targets missed by K-Means and missed 2,528 targets
K-Means retrieved. The two models shared only 55 hits. This explains why similar
aggregate scores can hide different recommendations. A hybrid would require a
separate validation experiment. Popularity breaks ties and supplies a fallback;
star ratings and word meaning are not modeled. Coverage is the share of the
catalogue appearing in at least one user's top ten.

## Reproduce

From the repository root, with the shared splits, candidate catalogue and per-user
popularity reference already generated:

```bash
D=data/processed/Video_Games
python -m src.features.product_table --meta data/raw/Video_Games/meta_Video_Games.jsonl.gz --out "$D"
for n in 1 2; do
  python -m scripts.evaluate_model --model src.models.title_tfidf:TitleTfidfRecommender \
    --name "title_tfidf_ngram$n" --family text_similarity \
    --params-file "configs/text_similarity/title_tfidf_ngram$n.json" --splits "$D" \
    --products "$D/product_features.csv" || break
done
```

Validation used Python 3.14.6 and scikit-learn 1.9.1. The TF-IDF regression was
also exercised under Python 3.11. The evaluator's clean local commit d530498
has the same source tree (61586b96) as published commit 54a2310. Only aggregate
results are versioned.
