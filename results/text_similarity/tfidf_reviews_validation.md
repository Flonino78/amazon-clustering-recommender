# TF-IDF review profiles: independent validation
TF-IDF control owner: Florentin Léon. Shared ranker and extraction: Raphaël Leroy-Turmel.

The unmodified config and review model from `99114fbba12bf9331e0d0b2ae6828f146a18c89c` reproduced the team's aggregate HitRate@10, NDCG@10 and coverage exactly. Evaluated with the team's scripts.evaluate_model on Python 3.14.6, scikit-learn 1.9.1, pandas 3.0.3. No test split was evaluated.

## Inputs and audit

The supplied parquet had exactly 625,062 train and 94,762 validation rows. The pair sets matched the corresponding local splits exactly, with no duplicate user–item keys and no blank review text. The 25,527 candidates matched the train product IDs. All 94,762 validation users received ten unseen candidates. The supplied parquet lacks timestamps; timestamp matching was performed upstream and cannot be reverified from this file alone.

The vectorizer uses unigrams, Unicode accent stripping and sublinear term frequency. Fit uses training product titles plus training reviews. The model transforms both review splits, then selects the rows for the pairs in the supplied history. For validation the history is train only. The new regression changes held-out text and verifies an identical vocabulary, IDF, recommendations and scores. The five existing review tests and the added regression passed. No tuning was performed.

## Validation metrics (%)

| User representation | TF-IDF HitRate@10 | TF-IDF NDCG@10 | BLaIR HitRate@10 | BLaIR NDCG@10 |
|---|---:|---:|---:|---:|
| Titles of seen items | 2.6287 | 1.3551 | 1.9385 | 0.9768 |
| User's training reviews | 1.0057 | 0.5259 | 0.5371 | 0.2565 |

Items are always represented by title. BLaIR scores are the team's published validation runs. TF-IDF review coverage was 89.87%, versus 84.42% for the title-based unigram model. The review-minus-title TF-IDF differences were -1.6230 percentage points on HitRate@10 (paired 95% interval -1.7296 to -1.5195) and -0.8292 points on NDCG@10 (-0.8931 to -0.7697). The paired comparison used the project's bootstrap on the same 94,762 users, with 1,000 draws and seed 42. The review configuration also changes the IDF corpus, so this measures the change in the complete user-representation pipeline.

## Reproduction

Keep review_texts.parquet private under data/processed/Video_Games/. Use the product table with titles and the shared popularity reference. Run from the repository root:

```bash
D=data/processed/Video_Games
python -m scripts.evaluate_model --model src.models.review_profiles:TfidfReviewRecommender --params-file configs/text_similarity/tfidf_reviews.json --name tfidf_reviews --family text_similarity --splits "$D" --products "$D/product_features.csv"
```
