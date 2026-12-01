"""Evaluate the random and popularity baselines with the shared protocol.

Owner: Raphaël.

Run from the repository root, after src.data.splits and src.data.candidates:
    python -m scripts.run_baselines --splits data/processed/Video_Games --out results/baselines

The default split is validation. Do not evaluate on test before the group has
frozen the configuration (README, evaluation protocol, step 4).

Outputs in --out (ignored by Git; commit only a reviewed aggregate table):
    <split>_summary.csv               one row per model
    <split>_per_user_<model>.parquet  per-user rank / hit / ndcg (contains user IDs, never commit)
    <split>_paired_comparison.json    popularity minus random (with --bootstrap)
    <split>_config.json               settings and provenance of the run
"""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from src.data.candidates import load_candidates
from src.evaluation.bootstrap import bootstrap_mean_ci, paired_bootstrap_difference
from src.evaluation.metrics import evaluate_model
from src.models.baselines import PopularityRecommender, RandomRecommender


def load_split(splits_dir: Path, name: str) -> pd.DataFrame:
    return pd.read_parquet(splits_dir / f"{name}.parquet")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the baselines.")
    parser.add_argument("--splits", required=True, type=Path,
                        help="Directory with train/validation/test parquet and candidates.csv")
    parser.add_argument("--out", type=Path, default=Path("results/baselines"))
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--bootstrap", action="store_true",
                        help="Add 95 %% bootstrap intervals and a paired comparison")
    args = parser.parse_args()

    train = load_split(args.splits, "train")
    validation = load_split(args.splits, "validation")
    candidates = load_candidates(args.splits / "candidates.csv")
    if args.split == "validation":
        targets, seen = validation, train
    else:
        targets = load_split(args.splits, "test")
        seen = pd.concat([train, validation], ignore_index=True)

    models = {
        "random": RandomRecommender(seed=args.seed),
        "popularity": PopularityRecommender(),
    }
    args.out.mkdir(parents=True, exist_ok=True)
    k = args.k
    rows, per_user_tables = [], {}

    for name, model in models.items():
        summary, per_user = evaluate_model(model, train, targets, seen, candidates, k=k)
        summary["name"] = name
        if args.bootstrap:
            for metric in ("hit", "ndcg"):
                interval = bootstrap_mean_ci(per_user[metric], seed=args.seed)
                summary[f"{metric}_ci95_lower"] = interval["lower"]
                summary[f"{metric}_ci95_upper"] = interval["upper"]
        per_user.to_parquet(args.out / f"{args.split}_per_user_{name}.parquet", index=False)
        per_user_tables[name] = per_user
        rows.append(summary)
        print(f"{name:<11} HitRate@{k} = {summary[f'hit_rate@{k}']:.4f} | "
              f"NDCG@{k} = {summary[f'ndcg@{k}']:.4f} | "
              f"coverage = {summary['catalogue_coverage']:.4f} | "
              f"fit {summary['fit_seconds']} s, recommend {summary['recommend_seconds']} s")

    pd.DataFrame(rows).to_csv(args.out / f"{args.split}_summary.csv", index=False)

    if args.bootstrap:
        comparison = {
            metric: paired_bootstrap_difference(per_user_tables["popularity"],
                                                per_user_tables["random"],
                                                metric=metric, seed=args.seed)
            for metric in ("hit", "ndcg")
        }
        (args.out / f"{args.split}_paired_comparison.json").write_text(
            json.dumps(comparison, indent=2) + "\n", encoding="utf-8"
        )

    config = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "split": args.split,
        "splits_dir": str(args.splits),
        "k": k,
        "seed": args.seed,
        "candidates": int(len(candidates)),
        "target_users": int(targets["user_id"].nunique()),
        "fitted_on": "train",
        "seen_interactions": "train" if args.split == "validation" else "train + validation",
        "bootstrap": args.bootstrap,
    }
    (args.out / f"{args.split}_config.json").write_text(
        json.dumps(config, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Results written to {args.out}")


if __name__ == "__main__":
    main()