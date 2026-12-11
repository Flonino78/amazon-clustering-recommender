# Text similarity | titles and reviews, TF-IDF and BLaIR

Owners: Florentin (title TF-IDF, review TF-IDF reproduction), Raphaël (BLaIR extension, review
models). Configs: `configs/text_similarity/`. Code: `src/models/title_tfidf.py`,
`src/models/blair_title.py`, `src/models/review_profiles.py`.

Detailed notes in this folder:

- `title_tfidf.md`: why titles, title TF-IDF model and results (Florentin);
- `tfidf_reviews_validation.md`: independent reproduction of the review TF-IDF control (Florentin).

## Question and method

Can the text describing products or written by users replace collaborative signals? Four models
share one ranking procedure and differ in **one factor at a time**:

| | Text encoder: TF-IDF | Text encoder: frozen BLaIR (`hyp1231/blair-roberta-base`) |
|---|---|---|
| User = titles of seen products | `title_tfidf_ngram2` | `blair_title` |
| User = their own training reviews | `tfidf_reviews` | `blair_reviews` |

Products are always represented by their title. User profile = normalised sum (or mean) of the
vectors, cosine ranking, seen products excluded, ties and empty profiles fall back to popularity.
BLaIR is used as a fixed feature extractor: no network is trained (extension outside the
no-neural-network scope). Only reviews of pairs in `seen_interactions` build a profile, so no
validation text enters validation results.

## Configurations tried

| Run | Config | Frozen |
|---|---|---|
| `title_tfidf_ngram1` | words | no |
| `title_tfidf_ngram2` | words + adjacent pairs | yes |
| `blair_title` | precomputed title embeddings | yes |
| `tfidf_reviews` | words, vocabulary on training titles + reviews | yes |
| `blair_reviews` | precomputed title and review embeddings (Kaggle GPU) | yes |

## Validation results

94,762 users, k = 10. Percentages; difference with popularity in points, paired 95 % interval.
Source: `results/validation_results.csv`.

| Run | HitRate@10 | NDCG@10 | Coverage | HitRate − popularity |
|---|---:|---:|---:|---|
| `title_tfidf_ngram1` | 2.63 | 1.36 | 84.4 % | −0.05 [−0.18, +0.11] |
| `title_tfidf_ngram2` | 2.64 | 1.36 | 83.2 % | −0.04 [−0.17, +0.12] |
| `blair_title` | 1.94 | 0.98 | 85.3 % | −0.74 [−0.87, −0.60] |
| `tfidf_reviews` | 1.01 | 0.53 | 89.9 % | −1.67 [−1.79, −1.55] |
| `blair_reviews` | 0.54 | 0.26 | 68.1 % | −2.14 [−2.25, −2.03] |

## Test results

Not evaluated on test yet. Part of the final run (`configs/FROZEN_CONFIGS.md`).

## Reading

- No text model beats popularity: text similarity alone does not predict the next review.
- At equal text, frozen BLaIR does worse than TF-IDF; user reviews do worse than titles.
- BLaIR is used zero-shot here; in its paper it feeds a trained sequential recommender.
- Text models cover most of the catalogue (68 to 90 %), unlike the clustering models (< 3 %).

## Limits

- `blair_title`, `blair_reviews` and `tfidf_reviews` rows were produced before their code was
  committed (`uncommitted_changes = True`). They are regenerated from one clean commit by
  `scripts/run_all.py`; differences are listed in `results/validation_rerun_check.csv`.
- The title TF-IDF rows were computed with Python 3.14.6; the final run uses the team
  environment (Python 3.11).
- BLaIR needs local embeddings (`data/processed/Video_Games/blair_titles`, `blair_reviews`) and
  `review_texts.parquet`; they are not in Git.

## Reproduce

```bash
D=data/processed/Video_Games
python -m scripts.run_all --splits "$D" --products "$D/product_features.csv" \
  --split validation --families text_similarity
```
