"""Compare numbers of customer clusters against popularity, on validation only.

Owner: Pierre-Louis.

Run from the repository root, after src.data.splits, src.data.candidates and the
product table:
    python -m scripts.run_experiment --splits data/processed/Video_Games \
        --products data/processed/Video_Games/product_features.csv

The test split is deliberately not an option: it is used once, after the group
has frozen the configuration.

Outputs in --out (ignored by Git):
    <mode>_summary.csv                one row per number of clusters
    <mode>_best_cluster_profiles.csv  average profile of each cluster (for personas)
"""

import argparse
from pathlib import Path

import pandas as pd
from sklearn.metrics import silhouette_score

from src.data.candidates import load_candidates
from src.evaluation.bootstrap import paired_bootstrap_difference
from src.evaluation.metrics import evaluate_model
from src.models.baselines import PopularityRecommender
from src.models.customer_clusters import (
    PLATFORM_MODES,
    CustomerClusterRecommender,
    load_product_table,
)


def describe_clusters(model: CustomerClusterRecommender) -> pd.DataFrame:
    """Size and average profile of each cluster, largest first."""
    grouped = model.profiles_.groupby(model.labels_)
    shares = grouped.mean().drop(columns=["median_price", "n_reviews"])
    table = pd.DataFrame({
        "users": grouped.size(),
        "median_price": grouped["median_price"].median(),
        "median_reviews": grouped["n_reviews"].median(),
    }).join(shares)
    table.index.name = "cluster"
    return table.sort_values("users", ascending=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Customer clustering on validation.")
    parser.add_argument("--splits", required=True, type=Path)
    parser.add_argument("--products", required=True, type=Path, help="product_features.csv")
    parser.add_argument("--out", type=Path, default=Path("results/customer_clusters"))
    parser.add_argument("--platform-mode", choices=PLATFORM_MODES, default="family")
    parser.add_argument("--clusters", type=int, nargs="+",
                        default=[2, 5, 10, 20, 50, 100, 200])
    parser.add_argument("--numeric-weight", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    train = pd.read_parquet(args.splits / "train.parquet")
    validation = pd.read_parquet(args.splits / "validation.parquet")
    candidates = load_candidates(args.splits / "candidates.csv")
    products = load_product_table(args.products)

    reference, reference_users = evaluate_model(
        PopularityRecommender(), train, validation, train, candidates
    )
    print(f"popularity      HitRate@10 = {reference['hit_rate@10']:.4%} | "
          f"NDCG@10 = {reference['ndcg@10']:.4%}")

    args.out.mkdir(parents=True, exist_ok=True)
    rows, best = [], None
    for n_clusters in args.clusters:
        model = CustomerClusterRecommender(
            n_clusters, args.platform_mode, args.numeric_weight, seed=args.seed
        )
        summary, per_user = evaluate_model(
            model, train, validation, train, candidates, item_features=products
        )
        row = {
            "n_clusters": n_clusters,
            "platform_mode": args.platform_mode,
            "numeric_weight": args.numeric_weight,
            "seed": args.seed,
            **summary,
            "inertia": float(model.kmeans_.inertia_),
            "silhouette": float(silhouette_score(
                model.matrix_.to_numpy(), model.labels_.to_numpy(),
                sample_size=5000, random_state=args.seed,
            )) if n_clusters > 1 else float("nan"),
        }
        for metric in ("hit", "ndcg"):
            difference = paired_bootstrap_difference(
                per_user, reference_users, metric=metric, seed=args.seed
            )
            row[f"{metric}_minus_popularity"] = difference["mean_difference"]
            row[f"{metric}_diff_lower"] = difference["lower"]
            row[f"{metric}_diff_upper"] = difference["upper"]
        rows.append(row)
        print(f"{n_clusters:>4} clusters   HitRate@10 = {row['hit_rate@10']:.4%} "
              f"({row['hit_minus_popularity']:+.4%} "
              f"[{row['hit_diff_lower']:+.4%}, {row['hit_diff_upper']:+.4%}]) | "
              f"NDCG@10 = {row['ndcg@10']:.4%} ({row['ndcg_minus_popularity']:+.4%}) | "
              f"coverage = {row['catalogue_coverage']:.2%} | "
              f"silhouette = {row['silhouette']:.3f}")
        if best is None or row["ndcg@10"] > best[0]:
            best = (row["ndcg@10"], n_clusters, describe_clusters(model))

    mode = args.platform_mode
    pd.DataFrame(rows).to_csv(args.out / f"{mode}_summary.csv", index=False)
    best[2].to_csv(args.out / f"{mode}_best_cluster_profiles.csv")
    print(f"\nBest NDCG@10: {best[1]} clusters. Results written to {args.out}")


if __name__ == "__main__":
    main()
