"""Evaluate every run of configs/registry.csv with the shared protocol, in one go.

Owner: Raphaël.

Why:
    Until now each model was launched by hand by its owner, sometimes before its
    code was committed and in different environments. For the final results every
    reported score must come from the same commit, the same environment and the
    same reference. This script reads the registry, refuses an uncommitted working
    tree, runs popularity first (reference of the paired comparisons), then every
    selected run through src.evaluation.runner.run_evaluation (the same function as
    scripts/evaluate_model.py), and compares each new score with the score already
    in the shared table.

Run from the repository root, after the data preparation of the README
(splits, candidates, product table, encoding, BLaIR embeddings, review texts):

    D=data/processed/Video_Games
    # 1. check the plan without loading anything
    python -m scripts.run_all --splits "$D" --encoding "$D/encoding" \
        --products "$D/product_features.csv" --split validation --dry-run
    # 2. every run on validation (regenerates the whole validation table)
    python -m scripts.run_all --splits "$D" --encoding "$D/encoding" \
        --products "$D/product_features.csv" --split validation --drop-orphans
    # 3. final test run: frozen configurations only, once, after the group agreed
    python -m scripts.run_all --splits "$D" --encoding "$D/encoding" \
        --products "$D/product_features.csv" --split test --confirm-frozen

Options: --names / --families to run a subset, --frozen-only on validation.

Outputs (same as scripts/evaluate_model.py, plus a check table):
    results/<family>/<split>/<name>/   summary.json, config.json, per_user.parquet (never commit),
                                       paired_vs_popularity.json
    results/<split>_results.csv        shared table, one row per run name (committed)
    results/<split>_rerun_check.csv    previous score vs new score for every run (committed)
    results/baselines/<split>_per_user_popularity.parquet
                                       copy of the popularity reference, read by
                                       scripts/evaluate_model.py and scripts/run_experiment.py
"""

import argparse
import json
import shutil
import sys
import time
import traceback
from pathlib import Path

import pandas as pd

from src.evaluation.runner import (
    git_revision,
    import_model,
    load_item_features,
    load_protocol_data,
    run_evaluation,
)

REGISTRY = Path("configs/registry.csv")
REFERENCE = "popularity"
INPUTS = ("none", "encoding", "products", "encoding+products")
REGISTRY_COLUMNS = ("name", "family", "model", "config", "inputs", "owner", "frozen", "label")


def load_registry(path: Path) -> pd.DataFrame:
    """Read and check the registry: unique names, existing files, file name = run name."""
    registry = pd.read_csv(path, dtype="string", keep_default_na=False)
    missing_columns = set(REGISTRY_COLUMNS) - set(registry.columns)
    if missing_columns:
        sys.exit(f"{path}: missing columns {sorted(missing_columns)}")
    registry["frozen"] = registry["frozen"].str.lower().map({"true": True, "false": False})
    problems = []
    if registry["frozen"].isna().any():
        problems.append("column 'frozen' must be true or false")
    duplicates = registry.loc[registry["name"].duplicated(), "name"].tolist()
    if duplicates:
        problems.append(f"duplicate names: {duplicates}")
    for row in registry.itertuples():
        config = Path(row.config)
        if not config.exists():
            problems.append(f"{row.name}: missing config file {config}")
        if config.stem != row.name or config.parent.name != row.family:
            problems.append(f"{row.name}: config must be configs/{row.family}/{row.name}.json")
        if row.inputs not in INPUTS:
            problems.append(f"{row.name}: inputs must be one of {INPUTS}")
    if REFERENCE not in set(registry["name"]):
        problems.append(f"the reference run '{REFERENCE}' is missing")
    if problems:
        sys.exit("Registry errors:\n  " + "\n  ".join(problems))
    return registry


def data_paths(params: dict) -> list[Path]:
    """Local data files or folders named in the parameters (BLaIR embeddings, review texts)."""
    return [Path(value) for value in params.values()
            if isinstance(value, str) and value.startswith("data/")]


def previous_rows(table_path: Path) -> pd.DataFrame:
    if not table_path.exists():
        return pd.DataFrame(columns=["name"]).set_index("name")
    return pd.read_csv(table_path).set_index("name")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate every registered run with the shared protocol.")
    parser.add_argument("--splits", required=True, type=Path,
                        help="Directory with train/validation/test parquet and candidates.csv")
    parser.add_argument("--encoding", type=Path, help="Folder with the encoded product matrix")
    parser.add_argument("--products", type=Path, help="product_features.csv (with titles)")
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--confirm-frozen", action="store_true",
                        help="Required for --split test: the group has frozen the configurations")
    parser.add_argument("--registry", type=Path, default=REGISTRY)
    parser.add_argument("--names", nargs="+", help="Run only these names (popularity is always added)")
    parser.add_argument("--families", nargs="+", help="Run only these families (popularity is always added)")
    parser.add_argument("--frozen-only", action="store_true", help="Run only frozen configurations")
    parser.add_argument("--results-root", type=Path, default=Path("results"))
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42, help="Bootstrap seed")
    parser.add_argument("--allow-dirty", action="store_true",
                        help="Accept uncommitted changes (debugging only: the rows will say so)")
    parser.add_argument("--drop-orphans", action="store_true",
                        help="Remove table rows whose name is not in the registry (e.g. popularity_check)")
    parser.add_argument("--dry-run", action="store_true", help="Print the plan and stop")
    args = parser.parse_args()

    registry = load_registry(args.registry)

    # ---- selection -----------------------------------------------------------
    selected = registry
    if args.split == "test":
        if not args.confirm_frozen:
            sys.exit("Refused: the test split is evaluated once, after the group has frozen the "
                     "configurations (add --confirm-frozen).")
        selected = selected[selected["frozen"]]
    elif args.frozen_only:
        selected = selected[selected["frozen"]]
    if args.names:
        unknown = sorted(set(args.names) - set(registry["name"]))
        if unknown:
            sys.exit(f"Unknown names: {unknown}")
        selected = selected[selected["name"].isin(args.names)]
    if args.families:
        unknown = sorted(set(args.families) - set(registry["family"]))
        if unknown:
            sys.exit(f"Unknown families: {unknown}")
        selected = selected[selected["family"].isin(args.families)]
    if args.split == "test" and args.names:
        not_frozen = sorted(set(args.names) - set(selected["name"]))
        if not_frozen:
            sys.exit(f"Not frozen, refused on test: {not_frozen}")
    # The reference always runs first, so that every paired comparison uses the
    # popularity of this very run.
    reference_row = registry[registry["name"] == REFERENCE]
    selected = pd.concat([reference_row, selected[selected["name"] != REFERENCE]], ignore_index=True)

    # ---- checks before loading anything ---------------------------------------
    problems = []
    plan = []
    for row in selected.itertuples():
        params = json.loads(Path(row.config).read_text(encoding="utf-8"))
        needs_encoding = "encoding" in row.inputs
        needs_products = "products" in row.inputs
        if needs_encoding and args.encoding is None:
            problems.append(f"{row.name}: needs --encoding")
        if needs_products and args.products is None:
            problems.append(f"{row.name}: needs --products")
        for path in data_paths(params):
            if not path.exists():
                problems.append(f"{row.name}: missing local data {path}")
        plan.append((row, params))
    for path in (args.encoding, args.products):
        if path is not None and not path.exists():
            problems.append(f"missing {path}")

    revision = git_revision()
    if revision["uncommitted_changes"] and not args.allow_dirty:
        problems.append("the working tree has uncommitted changes: commit or stash them first, "
                        "so that every row records the code that produced it")

    table_path = args.results_root / f"{args.split}_results.csv"
    print(f"Split: {args.split} | commit {revision['commit']} | "
          f"uncommitted changes: {revision['uncommitted_changes']}")
    print(f"{len(plan)} runs -> {table_path}")
    for row, params in plan:
        print(f"  {row.family:<17} {row.name:<34} inputs={row.inputs:<18} {params}")
    if problems:
        sys.exit("Cannot start:\n  " + "\n  ".join(problems))
    if args.dry_run:
        print("Dry run: nothing was evaluated.")
        return

    # ---- evaluation ------------------------------------------------------------
    before = previous_rows(table_path)
    data = load_protocol_data(args.splits, args.split)
    features_cache = {}
    reference = None
    hit = f"hit_rate@{args.k}"
    ndcg = f"ndcg@{args.k}"
    checks, failures = [], []

    for position, (row, params) in enumerate(plan, start=1):
        if row.inputs not in features_cache:
            features_cache[row.inputs] = load_item_features(
                args.encoding if "encoding" in row.inputs else None,
                args.products if "products" in row.inputs else None,
            )
        print(f"\n[{position}/{len(plan)}] {row.name}")
        start = time.perf_counter()
        try:
            model = import_model(row.model, params)
            result = run_evaluation(
                model, row.name, data,
                out_dir=args.results_root / row.family,
                item_features=features_cache[row.inputs],
                k=args.k, seed=args.seed, bootstrap=True,
                reference=reference, reference_name=REFERENCE,
                table_path=table_path,
                extra_config={"model_spec": row.model, "params": params,
                              "config_file": row.config, "family": row.family,
                              "inputs": row.inputs, "frozen": bool(row.frozen),
                              "encoding": str(args.encoding) if "encoding" in row.inputs else None,
                              "products": str(args.products) if "products" in row.inputs else None},
            )
        except Exception:  # keep going: one broken model must not stop the others
            traceback.print_exc()
            failures.append(row.name)
            if row.name == REFERENCE:
                sys.exit("The reference failed: nothing else can be compared.")
            continue

        if row.name == REFERENCE:
            per_user = args.results_root / row.family / args.split / REFERENCE / "per_user.parquet"
            reference = pd.read_parquet(per_user)
            legacy = args.results_root / "baselines" / f"{args.split}_per_user_{REFERENCE}.parquet"
            shutil.copyfile(per_user, legacy)

        old = before.loc[row.name] if row.name in before.index else None
        check = {
            "name": row.name, "family": row.family, "frozen": bool(row.frozen),
            f"new_{hit}": result[hit], f"new_{ndcg}": result[ndcg],
            "new_commit": result["git_commit"],
        }
        if old is not None:
            check.update({
                f"old_{hit}": old[hit], f"old_{ndcg}": old[ndcg],
                f"diff_{hit}": result[hit] - old[hit], f"diff_{ndcg}": result[ndcg] - old[ndcg],
                "old_commit": old.get("git_commit"), "old_uncommitted_changes": old.get("uncommitted_changes"),
                "identical": bool(abs(result[hit] - old[hit]) < 1e-12 and abs(result[ndcg] - old[ndcg]) < 1e-12),
            })
        checks.append(check)
        status = "new run" if old is None else ("identical" if check["identical"] else
                                                f"CHANGED {check[f'diff_{hit}']:+.4%}")
        print(f"  {hit} = {result[hit]:.4%} | {ndcg} = {result[ndcg]:.4%} | "
              f"{time.perf_counter() - start:.0f} s | vs previous table: {status}")

    # ---- reports ---------------------------------------------------------------
    check_path = args.results_root / f"{args.split}_rerun_check.csv"
    pd.DataFrame(checks).to_csv(check_path, index=False)

    if args.drop_orphans and table_path.exists():
        table = pd.read_csv(table_path)
        orphans = sorted(set(table["name"]) - set(registry["name"]))
        if orphans:
            table[~table["name"].isin(orphans)].to_csv(table_path, index=False)
            print(f"\nRemoved rows not in the registry: {orphans}")

    changed = [c["name"] for c in checks if c.get("identical") is False]
    print(f"\nDone: {len(checks)} runs evaluated, {len(failures)} failed, "
          f"{len(changed)} changed compared with the previous table.")
    if changed:
        print(f"Changed (explain them in the results README before using the scores): {changed}")
    print(f"Check table: {check_path}")
    if failures:
        sys.exit(f"Failed: {failures}")


if __name__ == "__main__":
    main()
