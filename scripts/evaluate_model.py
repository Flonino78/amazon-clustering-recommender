"""Evaluate any model with the shared protocol (one model per run).

Owner: Raphaël.

Run from the repository root, after src.data.splits, src.data.candidates and
scripts.run_baselines (the popularity per-user file is the reference):

    python -m scripts.evaluate_model \
        --model src.models.product_clusters:ProductClusterRecommender \
        --params-file configs/product_clusters/product_kmeans_k20.json \
        --name product_kmeans_k20 \
        --family product_clusters \
        --splits data/processed/Video_Games \
        --encoding data/processed/Video_Games/encoding \
        --products data/processed/Video_Games/product_features.csv

Sanity check (must reproduce the README baseline, HitRate@10 = 2.68 %):
    python -m scripts.evaluate_model --model src.models.baselines:PopularityRecommender \
        --params-file configs/baselines/popularity.json --name popularity --family baselines \
        --splits data/processed/Video_Games

Configurations: configs/<family>/<name>.json, listed in configs/registry.csv.
To evaluate every registered configuration at once: scripts/run_all.py.

Outputs (ignored by Git):
    results/<family>/<split>/<name>/summary.json, config.json, per_user.parquet,
    paired_vs_popularity.json
    results/<split>_results.csv   shared table, one row per run name

The default split is validation. The test split is refused unless
--confirm-frozen is given (README, evaluation protocol, step 4).
"""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from src.evaluation.runner import (
    import_model,
    load_item_features,
    load_protocol_data,
    run_evaluation,
)


def parse_params(args) -> dict:
    if args.params and args.params_file:
        sys.exit("Use --params or --params-file, not both.")
    if args.params_file:
        return json.loads(Path(args.params_file).read_text(encoding="utf-8"))
    return json.loads(args.params) if args.params else {}


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate one model with the shared protocol.")
    parser.add_argument("--model", required=True, help='"package.module:ClassName"')
    parser.add_argument("--params", help="Model parameters as a JSON object")
    parser.add_argument("--params-file", type=Path, help="Model parameters in a JSON file")
    parser.add_argument("--name", required=True, help="Unique run name, e.g. product_kmeans_k20")
    parser.add_argument("--family", required=True,
                        help="Results subfolder: baselines, product_clusters, customer_clusters, hybrid, ...")
    parser.add_argument("--splits", required=True, type=Path,
                        help="Directory with train/validation/test parquet and candidates.csv")
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--confirm-frozen", action="store_true",
                        help="Required for --split test: the configuration is frozen by the group")
    parser.add_argument("--encoding", type=Path, help="Folder with Florentin's encoded product matrix")
    parser.add_argument("--products", type=Path, help="Unencoded product table (product_features.csv)")
    parser.add_argument("--reference", type=Path,
                        help="Per-user metrics of the reference model "
                             "(default: results/baselines/<split>_per_user_popularity.parquet)")
    parser.add_argument("--results-root", type=Path, default=Path("results"))
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42, help="Bootstrap seed")
    parser.add_argument("--no-bootstrap", action="store_true", help="Skip intervals (faster, for debugging)")
    args = parser.parse_args()

    if args.split == "test" and not args.confirm_frozen:
        sys.exit("Refused: evaluate on test only after the group has frozen the configuration "
                 "(add --confirm-frozen).")

    params = parse_params(args)
    model = import_model(args.model, params)
    data = load_protocol_data(args.splits, args.split)
    item_features = load_item_features(args.encoding, args.products)

    reference_path = args.reference or (
        args.results_root / "baselines" / f"{args.split}_per_user_popularity.parquet")
    reference = None
    if reference_path.exists():
        reference = pd.read_parquet(reference_path)
    else:
        print(f"Warning: no reference file at {reference_path}; "
              "run scripts.run_baselines first. Paired comparison skipped.")

    row = run_evaluation(
        model, args.name, data,
        out_dir=args.results_root / args.family,
        item_features=item_features,
        k=args.k, seed=args.seed, bootstrap=not args.no_bootstrap,
        reference=reference,
        table_path=args.results_root / f"{args.split}_results.csv",
        extra_config={"model_spec": args.model, "params": params,
                      "encoding": str(args.encoding) if args.encoding else None,
                      "products": str(args.products) if args.products else None},
    )

    k = args.k
    print(f"{args.name}: HitRate@{k} = {row[f'hit_rate@{k}']:.4%} | NDCG@{k} = {row[f'ndcg@{k}']:.4%} | "
          f"coverage = {row['catalogue_coverage']:.2%} | "
          f"fit {row['fit_seconds']} s, recommend {row['recommend_seconds']} s")
    if "hit_minus_popularity" in row:
        print(f"vs popularity: HitRate {row['hit_minus_popularity']:+.4%} "
              f"[{row['hit_minus_popularity_lower']:+.4%}, {row['hit_minus_popularity_upper']:+.4%}] | "
              f"NDCG {row['ndcg_minus_popularity']:+.4%} "
              f"[{row['ndcg_minus_popularity_lower']:+.4%}, {row['ndcg_minus_popularity_upper']:+.4%}]")
        verdict = "beats" if row["hit_beats_popularity"] else "does not beat"
        print(f"=> {verdict} popularity on HitRate@{k} (95 % paired interval).")
    print(f"Results: {args.results_root / args.family / args.split / args.name}")
    print(f"Shared table: {args.results_root / f'{args.split}_results.csv'}")


if __name__ == "__main__":
    main()
