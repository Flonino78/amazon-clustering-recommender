"""Leave-last-out chronological split of the interactions.

Owner: Raphaël.

For each user, sorted chronologically:
    last event          -> test
    second-to-last      -> validation
    all earlier events  -> train

Outputs (read by Florentin's product_encoding.py and Pierre-Louis's profiles):
    <out>/train.parquet
    <out>/validation.parquet
    <out>/test.parquet
    <out>/split_report.json

Run from the repository root:
    python -m src.data.splits --reviews <interactions.csv.gz> --out <directory>
"""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from .interactions import (
    MIN_INTERACTIONS_PER_USER,
    REQUIRED_COLUMNS,
    TIE_BREAK_COLUMN,
    load_interactions,
    sort_interactions,
    validate_interactions,
)


SPLIT_NAMES = ("train", "validation", "test")


def leave_last_out_split(interactions: pd.DataFrame) -> tuple:
    """Split interactions into (train, validation, test), one holdout row per user."""
    ordered = sort_interactions(interactions)
    per_user = ordered.groupby("user_id", sort=False).size()
    if per_user.lt(MIN_INTERACTIONS_PER_USER).any():
        raise ValueError(
            f"{int(per_user.lt(MIN_INTERACTIONS_PER_USER).sum())} users have fewer than "
            f"{MIN_INTERACTIONS_PER_USER} interactions"
        )

    position_from_end = ordered.groupby("user_id", sort=False).cumcount(ascending=False)
    columns = list(REQUIRED_COLUMNS)
    test = ordered.loc[position_from_end.eq(0), columns].reset_index(drop=True)
    validation = ordered.loc[position_from_end.eq(1), columns].reset_index(drop=True)
    train = ordered.loc[position_from_end.ge(2), columns].reset_index(drop=True)
    return train, validation, test


def check_split(original: pd.DataFrame, train: pd.DataFrame,
                validation: pd.DataFrame, test: pd.DataFrame) -> dict:
    """Verify the protocol and return a JSON-serialisable report.

    Raises ValueError if a check fails.
    """
    n_users = original["user_id"].nunique()
    problems = []
    for name, frame in (("validation", validation), ("test", test)):
        rows_per_user = frame.groupby("user_id").size()
        if len(rows_per_user) != n_users or not rows_per_user.eq(1).all():
            problems.append(f"{name} must contain exactly one row per user")
    if train["user_id"].nunique() != n_users:
        problems.append("every user must have at least one training row")
    if problems:
        raise ValueError("Invalid split: " + "; ".join(problems))

    chronology = pd.DataFrame({
        "train": train.groupby("user_id")["timestamp"].max(),
        "validation": validation.set_index("user_id")["timestamp"],
        "test": test.set_index("user_id")["timestamp"],
    })
    if (chronology["train"] > chronology["validation"]).any():
        problems.append("a training event is later than the validation event")
    if (chronology["validation"] > chronology["test"]).any():
        problems.append("a validation event is later than the test event")

    combined = pd.concat([train, validation, test], ignore_index=True)
    if combined.duplicated(["user_id", "parent_asin"]).any():
        problems.append("a user-product pair appears in more than one split")
    if len(combined) != len(original):
        problems.append("the splits do not contain the same number of rows as the input")
    elif not sort_interactions(combined).equals(
        sort_interactions(original[list(REQUIRED_COLUMNS)])
    ):
        problems.append("the splits do not contain exactly the input rows")
    if problems:
        raise ValueError("Invalid split: " + "; ".join(problems))

    train_products = train["parent_asin"].unique()
    seen_before_test = pd.concat([train, validation])["parent_asin"].unique()
    history = train.groupby("user_id").size()
    return {
        "rows": {"train": int(len(train)), "validation": int(len(validation)),
                 "test": int(len(test))},
        "users": int(n_users),
        "products": {name: int(frame["parent_asin"].nunique())
                     for name, frame in zip(SPLIT_NAMES, (train, validation, test))},
        "train_history_length": {
            "min": int(history.min()),
            "median": float(history.median()),
            "max": int(history.max()),
            "users_with_at_most_4": int(history.le(4).sum()),
        },
        "targets_not_in_train": {
            "validation": int((~validation["parent_asin"].isin(train_products)).sum()),
            "test": int((~test["parent_asin"].isin(train_products)).sum()),
        },
        "test_targets_not_in_train_or_validation": int(
            (~test["parent_asin"].isin(seen_before_test)).sum()
        ),
    }


def save_splits(train: pd.DataFrame, validation: pd.DataFrame,
                test: pd.DataFrame, report: dict, out_dir: Path) -> None:
    """Write the three parquet files and split_report.json. Never commit them."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, frame in zip(SPLIT_NAMES, (train, validation, test)):
        frame.to_parquet(out_dir / f"{name}.parquet", index=False)
    (out_dir / "split_report.json").write_text(
        json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Leave-last-out split of interactions.")
    parser.add_argument("--reviews", required=True, type=Path, help="5-core interaction CSV")
    parser.add_argument("--out", required=True, type=Path, help="Output directory")
    args = parser.parse_args()

    interactions = load_interactions(args.reviews)
    quality = validate_interactions(interactions)
    train, validation, test = leave_last_out_split(interactions)
    split_report = check_split(interactions, train, validation, test)

    report = {
        "source_file": args.reviews.name,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "protocol": "leave-last-out: last event -> test, "
                    "second-to-last -> validation, earlier events -> train",
        "sort_order": f"user_id, timestamp, {TIE_BREAK_COLUMN}",
        "quality": quality,
        "split": split_report,
    }
    save_splits(train, validation, test, report, args.out)

    rows = split_report["rows"]
    print(f"Users: {split_report['users']:,}")
    print(f"Rows  train {rows['train']:,} | validation {rows['validation']:,} | "
          f"test {rows['test']:,}")
    print(f"Users with a tie on their last two events: "
          f"{quality['same_user_ties']['users_with_holdout_tie']:,}")
    print(f"Report: {args.out / 'split_report.json'}")


if __name__ == "__main__":
    main()