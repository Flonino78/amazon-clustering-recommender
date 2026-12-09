"""Compare the local leave-last-out split with the official McAuley Lab files.

Owner: Raphaël.

Why:
    The README claims that our split reproduces the official leave-last-out
    protocol. Equal row counts are not enough: this module checks, pair by
    pair, that every (user_id, parent_asin) lands in the same split as in the
    official files, with the same rating and timestamp.

Official files (5-core page, "last_out_w_his"), one per split:
    <category>.train.csv.gz   <category>.valid.csv.gz   <category>.test.csv.gz
    Columns: user_id, parent_asin, rating, timestamp, history.
    The "history" column is ignored (load_interactions reads the contract
    columns only).

Output:
    <out>  JSON report (default: <local>/official_split_comparison.json).
    It contains user IDs in its examples, so it stays in data/processed/,
    which is ignored by Git. Copy only the aggregate counts into the README.

Run from the repository root:
    python -m src.data.official_split \
        --local data/processed/Video_Games \
        --official-dir data/raw/last_out_w_his \
        --category Video_Games
"""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from .interactions import REQUIRED_COLUMNS, load_interactions
from .splits import SPLIT_NAMES


OFFICIAL_SUFFIXES = {"train": "train", "validation": "valid", "test": "test"}
KEY = ["user_id", "parent_asin"]
MAX_EXAMPLES = 20


def official_paths(directory: Path, category: str) -> dict:
    """Map our split names to the official file names."""
    return {
        name: Path(directory) / f"{category}.{suffix}.csv.gz"
        for name, suffix in OFFICIAL_SUFFIXES.items()
    }


def stack_splits(frames: dict) -> pd.DataFrame:
    """Concatenate the three splits with a 'split' column."""
    parts = [
        frames[name][list(REQUIRED_COLUMNS)].assign(split=name)
        for name in SPLIT_NAMES
    ]
    return pd.concat(parts, ignore_index=True)


def tie_swap_users(differing: pd.DataFrame) -> set:
    """Users whose split differences are only swaps between events with the same timestamp.

    A user is explained when at least two of their pairs are in a different
    split and all these pairs share one timestamp. The tie can be at any
    boundary (train/validation or validation/test): our rule breaks it with
    parent_asin, the official files with another rule, so the disagreement is
    expected and is not a bug in the split.

    Args:
        differing: pairs present on both sides but assigned to a different split.
    """
    per_user = differing.groupby("user_id")["timestamp_local"].agg(["size", "nunique"])
    explained = (per_user["size"] >= 2) & (per_user["nunique"] == 1)
    return set(per_user.index[explained])


def compare_splits(local: dict, official: dict) -> dict:
    """Compare two sets of splits pair by pair and return a JSON-ready report.

    Args:
        local, official: {"train": df, "validation": df, "test": df} in the
            interaction contract format.

    Returns:
        Dictionary with row counts, duplicate pairs, pairs present on one side
        only, a local-vs-official split assignment table, rating/timestamp
        mismatches, the users concerned and whether they are timestamp-tie
        users.
    """
    local_all = stack_splits(local)
    official_all = stack_splits(official)

    duplicates = {
        "local": int(local_all.duplicated(KEY).sum()),
        "official": int(official_all.duplicated(KEY).sum()),
    }
    # Duplicates are counted above, then dropped so that the merge stays one-to-one.
    local_all = local_all.drop_duplicates(KEY)
    official_all = official_all.drop_duplicates(KEY)

    merged = local_all.merge(
        official_all, on=KEY, how="outer",
        suffixes=("_local", "_official"), indicator=True,
    )
    only_local = merged["_merge"] == "left_only"
    only_official = merged["_merge"] == "right_only"
    both = merged[merged["_merge"] == "both"]

    assignment = pd.crosstab(both["split_local"], both["split_official"])
    assignment_table = {
        str(row): {str(col): int(assignment.loc[row, col]) for col in assignment.columns}
        for row in assignment.index
    }
    different_split = both["split_local"] != both["split_official"]
    rating_mismatch = both["rating_local"] != both["rating_official"]
    timestamp_mismatch = both["timestamp_local"] != both["timestamp_official"]

    problem_rows = merged[
        only_local | only_official
        | merged.index.isin(both.index[different_split | rating_mismatch | timestamp_mismatch])
    ]
    problem_users = set(problem_rows["user_id"])
    # Users with a missing pair or a value mismatch are never "explained by a tie".
    other_issue_users = (
        set(merged.loc[only_local | only_official, "user_id"])
        | set(both.loc[rating_mismatch | timestamp_mismatch, "user_id"])
    )
    tie_users = tie_swap_users(both[different_split]) - other_issue_users

    examples = problem_rows.head(MAX_EXAMPLES)[
        KEY + ["split_local", "split_official", "timestamp_local", "timestamp_official"]
    ].astype("string").fillna("absent").to_dict(orient="records")

    return {
        "identical": bool(len(problem_rows) == 0 and duplicates == {"local": 0, "official": 0}),
        "rows": {
            name: {"local": int(len(local[name])), "official": int(len(official[name]))}
            for name in SPLIT_NAMES
        },
        "users": {
            "local": int(local_all["user_id"].nunique()),
            "official": int(official_all["user_id"].nunique()),
        },
        "duplicate_pairs": duplicates,
        "pairs_only_in_local": int(only_local.sum()),
        "pairs_only_in_official": int(only_official.sum()),
        "pairs_in_both": int(len(both)),
        "split_assignment_local_vs_official": assignment_table,
        "pairs_in_different_split": int(different_split.sum()),
        "rating_mismatches": int(rating_mismatch.sum()),
        "timestamp_mismatches": int(timestamp_mismatch.sum()),
        "users_with_any_difference": int(len(problem_users)),
        "users_with_difference_explained_by_tie": int(len(problem_users & tie_users)),
        "users_with_unexplained_difference": int(len(problem_users - tie_users)),
        "examples": examples,
    }


def load_local(splits_dir: Path) -> dict:
    """Read train/validation/test parquet files produced by src.data.splits."""
    frames = {}
    for name in SPLIT_NAMES:
        path = Path(splits_dir) / f"{name}.parquet"
        if not path.exists():
            raise FileNotFoundError(f"Missing local split: {path}. Run src.data.splits first.")
        frames[name] = pd.read_parquet(path)
    return frames


def load_official(directory: Path, category: str) -> dict:
    """Read the three official files into the interaction contract format."""
    frames = {}
    for name, path in official_paths(directory, category).items():
        if not path.exists():
            raise FileNotFoundError(
                f"Missing official file: {path}. Download it from the 5-core page "
                "(last_out_w_his) and keep the original file name."
            )
        frames[name] = load_interactions(path)
    return frames


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare local and official leave-last-out splits.")
    parser.add_argument("--local", required=True, type=Path, help="Directory with the local parquet splits")
    parser.add_argument("--official-dir", required=True, type=Path, help="Directory with the official .csv.gz files")
    parser.add_argument("--category", default="Video_Games")
    parser.add_argument("--out", type=Path, help="JSON report path")
    args = parser.parse_args()

    report = compare_splits(load_local(args.local), load_official(args.official_dir, args.category))
    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "category": args.category,
        "official_files": [p.name for p in official_paths(args.official_dir, args.category).values()],
        **report,
    }
    out = args.out or args.local / "official_split_comparison.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    for name, counts in report["rows"].items():
        print(f"{name:<10} local {counts['local']:,} | official {counts['official']:,}")
    print(f"Identical: {report['identical']}")
    print(f"Pairs only local / only official: {report['pairs_only_in_local']:,} / "
          f"{report['pairs_only_in_official']:,}")
    print(f"Pairs in a different split: {report['pairs_in_different_split']:,}")
    for local_split, row in report["split_assignment_local_vs_official"].items():
        moved = {official: n for official, n in row.items() if official != local_split and n}
        if moved:
            print(f"  local {local_split} -> official {moved}")
    print(f"Rating / timestamp mismatches: {report['rating_mismatches']:,} / "
          f"{report['timestamp_mismatches']:,}")
    print(f"Users with a difference: {report['users_with_any_difference']:,} "
          f"(explained by a timestamp tie: {report['users_with_difference_explained_by_tie']:,})")
    print(f"Report: {out}")


if __name__ == "__main__":
    main()