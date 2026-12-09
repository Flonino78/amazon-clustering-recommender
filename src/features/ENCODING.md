# Train-fitted product encoding

Run from the repository root after the official training split is available.

```bash
python -m src.features.product_encoding \
  --products data/processed/Video_Games/product_features.csv \
  --train data/processed/Video_Games/train.parquet \
  --out data/processed/Video_Games/encoding
```

Use the actual path to the training split if it is stored elsewhere.
Platform, type, age rating and the 50 most common brands are learned from
distinct training products. Brand ties are resolved alphabetically.
Missing values and unseen or infrequent categories each have dedicated columns.
Price bands use the unique quartile cutpoints of known training-product prices.
A price equal to a cutpoint goes into the higher band. With no known training
prices, all known prices fall in a single band. Missing prices get their own
column. For popularity, the script applies log1p to training interaction counts
and standardizes the result across distinct training products. Products with
no training interactions have a raw count of zero before standardization.

The outputs are a sparse matrix, a CSV of product IDs in matrix row order and
a JSON containing preprocessing parameters and feature names in column order.
The matrix covers the metadata catalogue plus training IDs absent from metadata.
The downstream experiment determines candidate eligibility and fits K-Means on
its agreed training catalogue. Validation and test interactions are never
passed to this module. Snapshot prices and the weight of popularity remain
methodological choices to evaluate.
