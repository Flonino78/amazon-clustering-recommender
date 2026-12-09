"""Fit product features on training interactions and encode the metadata catalogue."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from .product_table import COLUMNS


CATEGORICAL = ("platform", "product_type", "age_rating", "brand")
PRICE_QUANTILES = (0.25, 0.50, 0.75)


def fit_products(catalogue, train_counts, max_brands):
    """Learn feature parameters from one row per distinct training product."""
    train_products = catalogue.reindex(train_counts.index)
    categories = {}
    for column in CATEGORICAL:
        frequencies = train_products[column].dropna().value_counts()
        ranked = sorted(frequencies.index, key=lambda value: (-frequencies[value], value))
        categories[column] = sorted(ranked[:max_brands] if column == "brand" else ranked)

    known_prices = train_products["price"].dropna()
    cuts = sorted(set(known_prices.quantile(PRICE_QUANTILES))) if len(known_prices) else []
    popularity = np.log1p(train_counts.to_numpy())
    return {
        "categories": categories,
        "max_brands": max_brands,
        "price_cutpoints": cuts,
        "log_count_mean": float(popularity.mean()),
        "log_count_scale": float(popularity.std()) or 1.0,
    }


def encode_products(catalogue, train_counts, config):
    """Return a CSR matrix and names in matching column order."""
    blocks = []
    names = []
    row_ids = np.arange(len(catalogue))
    for column in CATEGORICAL:
        values = catalogue[column]
        levels = config["categories"][column]
        indices = pd.Index(levels).get_indexer(values)
        indices = np.where(values.isna(), len(levels), indices)
        indices = np.where(indices == -1, len(levels) + 1, indices)
        columns = [f"{column}:value:{level}" for level in levels]
        columns.extend([f"{column}:missing", f"{column}:other"])
        blocks.append(sparse.csr_matrix(
            (np.ones(len(catalogue)), (row_ids, indices)),
            shape=(len(catalogue), len(columns)),
        ))
        names.extend(columns)

    cuts = config["price_cutpoints"]
    prices = catalogue["price"].to_numpy(dtype=float, na_value=np.nan)
    price_indices = np.searchsorted(cuts, prices, side="right")
    price_indices[np.isnan(prices)] = len(cuts) + 1
    blocks.append(sparse.csr_matrix(
        (np.ones(len(catalogue)), (row_ids, price_indices)),
        shape=(len(catalogue), len(cuts) + 2),
    ))
    names.extend([f"price:band:{index}" for index in range(len(cuts) + 1)])
    names.append("price:missing")

    counts = train_counts.reindex(catalogue.index, fill_value=0).to_numpy()
    popularity = (np.log1p(counts) - config["log_count_mean"]) / config["log_count_scale"]
    blocks.append(sparse.csr_matrix(popularity[:, None]))
    names.append("log_train_interaction_count:standardized")
    return sparse.hstack(blocks, format="csr", dtype=np.float32), names


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--products", required=True, type=Path)
    parser.add_argument("--train", required=True, type=Path, help="Training interactions parquet")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--max-brands", type=int, default=50)
    args = parser.parse_args()
    if args.max_brands < 1:
        parser.error("--max-brands must be positive")

    catalogue = pd.read_csv(
        args.products, usecols=COLUMNS, dtype="string", keep_default_na=False, na_values=[""]
    ).set_index("parent_asin")
    if catalogue.index.hasnans or (catalogue.index.str.strip() == "").any():
        raise ValueError("Product catalogue contains a missing parent_asin")
    if not catalogue.index.is_unique:
        raise ValueError("Product catalogue contains duplicate parent_asin values")
    catalogue["price"] = pd.to_numeric(catalogue["price"], errors="raise").astype(float)
    if ((catalogue["price"] <= 0) | np.isinf(catalogue["price"])).any():
        raise ValueError("Known product prices must be positive and finite")
    train_asins = pd.read_parquet(args.train, columns=["parent_asin"])["parent_asin"].astype("string")
    if train_asins.empty or train_asins.isna().any() or train_asins.str.strip().eq("").any():
        raise ValueError("Training data must contain valid product IDs")
    counts = train_asins.value_counts()
    config = fit_products(catalogue, counts, args.max_brands)

    asins = catalogue.index.union(counts.index).sort_values().rename("parent_asin")
    matrix, feature_names = encode_products(catalogue.reindex(asins), counts, config)
    config.update(
        feature_names=feature_names,
        training_products=len(counts),
        training_products_without_metadata=len(counts.index.difference(catalogue.index)),
        matrix_shape=list(matrix.shape),
    )
    args.out.mkdir(parents=True, exist_ok=True)
    sparse.save_npz(args.out / "product_features_matrix.npz", matrix)
    asins.to_series(index=range(len(asins))).to_csv(args.out / "product_feature_rows.csv", index=False)
    (args.out / "product_encoding.json").write_text(
        json.dumps(config, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(f"Encoded {matrix.shape[0]} products into {matrix.shape[1]} features.")


if __name__ == "__main__":
    main()
