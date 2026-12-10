"""Compare numbers of customer clusters against popularity, on validation only.

Owner: Pierre-Louis.

Every configuration goes through the common runner (src.evaluation.runner), like
scripts.evaluate_model: same protocol, bootstrap intervals, paired comparison with
popularity, config.json with the git commit, and one row in the shared table
results/validation_results.csv.

Run from the repository root, after src.data.splits, src.data.candidates,
scripts.run_baselines and the product table:
    python -m scripts.run_experiment --splits data/processed/Video_Games \
        --products data/processed/Video_Games/product_features.csv \
        --platform-mode detailed --clusters 20 50

The test split is deliberately not an option: it is used once, after the group
has frozen the configuration.

Outputs (ignored by Git, except the aggregate table decided by the group):
    results/customer_clusters/validation/<name>/   summary.json, config.json, per_user.parquet,
                                                   paired_vs_popularity.json (runner)
    results/validation_results.csv                 shared table, one row per run name
    --out/<mode>_summary.csv                       the rows of this run plus inertia, silhouette
    --out/<mode>_best_cluster_profiles.csv         average profile of each cluster (for personas)
"""

import argparse
from pathlib import Path

import pandas as pd
from sklearn.metrics import silhouette_score

from src.evaluation.runner import load_item_features, load_protocol_data, run_evaluation
from src.models.customer_clusters import PLATFORM_MODES, CustomerClusterRecommender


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
    parser.add_argument("--table", type=Path, default=Path("results/validation_results.csv"),
                        help="Shared results table, updated with one row per run")
    parser.add_argument("--reference", type=Path,
                        default=Path("results/baselines/validation_per_user_popularity.parquet"),
                        help="Per-user popularity metrics written by scripts.run_baselines")
    parser.add_argument("--platform-mode", choices=PLATFORM_MODES, default="family")
    parser.add_argument("--clusters", type=int, nargs="+",
                        default=[2, 5, 10, 20, 50, 100, 200])
    parser.add_argument("--numeric-weight", type=float, default=1.0)
    parser.add_argument("--top-platforms", type=int, default=15)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    data = load_protocol_data(args.splits, "validation")
    features = load_item_features(products_csv=args.products)
    reference = pd.read_parquet(args.reference)

    mode = args.platform_mode
    args.out.mkdir(parents=True, exist_ok=True)
    rows, best = [], None
    for n_clusters in args.clusters:
        model = CustomerClusterRecommender(
            n_clusters=n_clusters, platform_mode=mode, numeric_weight=args.numeric_weight,
            top_platforms=args.top_platforms, seed=args.seed,
        )
        row = run_evaluation(
            model, f"customer_kmeans_{mode}_k{n_clusters}", data,
            out_dir=args.out, item_features=features, seed=args.seed,
            reference=reference, table_path=args.table,
            extra_config={
                "n_clusters": n_clusters, "platform_mode": mode,
                "numeric_weight": args.numeric_weight,
                "top_platforms": args.top_platforms,
            },
        )
        # The model is fitted by run_evaluation: its clusters are available here.
        row["inertia"] = float(model.kmeans_.inertia_)
        row["silhouette"] = float(silhouette_score(
            model.matrix_.to_numpy(), model.labels_.to_numpy(),
            sample_size=5000, random_state=args.seed,
        )) if n_clusters > 1 else float("nan")
        rows.append(row)
        print(f"{n_clusters:>4} clusters   HitRate@10 = {row['hit_rate@10']:.4%} "
              f"({row['hit_minus_popularity']:+.4%} "
              f"[{row['hit_minus_popularity_lower']:+.4%}, "
              f"{row['hit_minus_popularity_upper']:+.4%}]) | "
              f"NDCG@10 = {row['ndcg@10']:.4%} ({row['ndcg_minus_popularity']:+.4%}) | "
              f"coverage = {row['catalogue_coverage']:.2%} | "
              f"silhouette = {row['silhouette']:.3f}")
        if best is None or row["ndcg@10"] > best[0]:
            best = (row["ndcg@10"], n_clusters, describe_clusters(model))

    pd.DataFrame(rows).to_csv(args.out / f"{mode}_summary.csv", index=False)
    best[2].to_csv(args.out / f"{mode}_best_cluster_profiles.csv")
    print(f"\nBest NDCG@10: {best[1]} clusters. Results written to {args.out} and {args.table}")


if __name__ == "__main__":
    main()
