"""Load and validate Amazon Reviews 2023 interactions (Video_Games 5-core).

Owner: Raphaël.

This module is the single entry point for reading the raw interaction file.
Every other module (splits, baselines, evaluation, product encoding,
customer profiles) works on the DataFrame returned here, so the column names,
dtypes and the deterministic order defined in this file are a team contract.

Contract (README, "Data and model contracts"):
    user_id      string
    parent_asin  string
    rating       float in [1, 5]
    timestamp    UTC datetime, converted from milliseconds since 1970
"""

from pathlib import Path

import pandas as pd


REQUIRED_COLUMNS = ("user_id", "parent_asin", "rating", "timestamp")
TIMESTAMP_UNIT = "ms"
EXPECTED_COUNTS = {"interactions": 814_586, "users": 94_762, "products": 25_612}
MIN_INTERACTIONS_PER_USER = 3
TIE_BREAK_COLUMN = "parent_asin"
PLAUSIBLE_START = pd.Timestamp("1995-01-01", tz="UTC")


def load_interactions(path: Path, nrows: int | None = None) -> pd.DataFrame:
    """Read the 5-core interaction CSV (.csv or .csv.gz) into the contract format.

    Only the contract columns are read: the optional "history" column of the
    official files is ignored because it repeats past interactions.
    nrows reads only the first rows (exploration only, not a random sample).
    """
    frame = pd.read_csv(
        Path(path),
        usecols=list(REQUIRED_COLUMNS),
        dtype={"user_id": "string", "parent_asin": "string", "rating": "float64"},
        nrows=nrows,
    )
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], unit=TIMESTAMP_UNIT, utc=True)
    return frame[list(REQUIRED_COLUMNS)]


def validate_interactions(interactions: pd.DataFrame) -> dict:
    """Check data quality and return a JSON-serialisable report.

    Raises ValueError for problems that would make the split or the metrics
    unreliable. Everything else is only reported.
    """
    timestamps = interactions["timestamp"]
    now = pd.Timestamp.now(tz="UTC")
    per_user = interactions.groupby("user_id").size()

    report = {
        "rows": int(len(interactions)),
        "users": int(interactions["user_id"].nunique()),
        "products": int(interactions["parent_asin"].nunique()),
        "missing": {column: int(interactions[column].isna().sum()) for column in REQUIRED_COLUMNS},
        "blank_ids": {
            column: int(interactions[column].str.strip().eq("").fillna(False).sum())
            for column in ("user_id", "parent_asin")
        },
        "ratings_outside_1_5": int(
            (interactions["rating"].notna() & ~interactions["rating"].between(1, 5)).sum()
        ),
        "timestamps_out_of_range": int(
            (timestamps.notna() & ((timestamps < PLAUSIBLE_START) | (timestamps > now))).sum()
        ),
        "first_timestamp": str(timestamps.min()),
        "last_timestamp": str(timestamps.max()),
        "exact_duplicate_rows": int(interactions.duplicated().sum()),
        "duplicate_user_product_pairs": int(
            interactions.duplicated(["user_id", "parent_asin"]).sum()
        ),
        "interactions_per_user": {
            "min": int(per_user.min()),
            "median": float(per_user.median()),
            "max": int(per_user.max()),
        },
        "users_below_minimum": int(per_user.lt(MIN_INTERACTIONS_PER_USER).sum()),
    }
    report["difference_from_specification"] = {
        "interactions": report["rows"] - EXPECTED_COUNTS["interactions"],
        "users": report["users"] - EXPECTED_COUNTS["users"],
        "products": report["products"] - EXPECTED_COUNTS["products"],
    }

    problems = []
    if any(report["missing"].values()):
        problems.append(f"missing values: {report['missing']}")
    if any(report["blank_ids"].values()):
        problems.append(f"blank identifiers: {report['blank_ids']}")
    if report["ratings_outside_1_5"]:
        problems.append(f"{report['ratings_outside_1_5']} ratings outside [1, 5]")
    if report["timestamps_out_of_range"]:
        problems.append(
            f"{report['timestamps_out_of_range']} implausible timestamps (check the unit)"
        )
    if report["duplicate_user_product_pairs"]:
        problems.append(
            f"{report['duplicate_user_product_pairs']} duplicate user-product pairs"
        )
    if report["users_below_minimum"]:
        problems.append(
            f"{report['users_below_minimum']} users with fewer than "
            f"{MIN_INTERACTIONS_PER_USER} interactions"
        )
    if problems:
        raise ValueError("Invalid interactions: " + "; ".join(problems))

    ties = find_same_user_ties(interactions)
    report["same_user_ties"] = {
        "rows": int(len(ties)),
        "users": int(ties["user_id"].nunique()),
        "users_with_holdout_tie": int(ties.loc[ties["affects_holdout"], "user_id"].nunique()),
        "tie_break": f"user_id, timestamp, {TIE_BREAK_COLUMN}",
    }
    return report


def find_same_user_ties(interactions: pd.DataFrame) -> pd.DataFrame:
    """Return the rows where one user has several interactions at the same timestamp.

    affects_holdout is True when the tied group touches one of the user's last
    two positions, i.e. when the tie-break rule decides the validation or the
    test target.
    """
    ordered = sort_interactions(interactions)
    position_from_end = ordered.groupby("user_id", sort=False).cumcount(ascending=False)
    tied = ordered.duplicated(["user_id", "timestamp"], keep=False)
    touches_holdout = position_from_end.lt(2).groupby(
        [ordered["user_id"], ordered["timestamp"]]
    ).transform("any")

    result = ordered.loc[tied].copy()
    result["affects_holdout"] = touches_holdout.loc[tied].to_numpy(dtype=bool)
    return result.reset_index(drop=True)


def sort_interactions(interactions: pd.DataFrame) -> pd.DataFrame:
    """Sort by user, timestamp, then TIE_BREAK_COLUMN, in a deterministic way.

    Duplicate user-product pairs are rejected by validate_interactions, so this
    order is unique.
    """
    return interactions.sort_values(
        ["user_id", "timestamp", TIE_BREAK_COLUMN], kind="mergesort"
    ).reset_index(drop=True)


def group_seen_items(interactions: pd.DataFrame) -> dict:
    """Map each user to the set of products seen in the given interactions.

    Validation: pass the training interactions.
    Test: pass train + validation (group decision, same for every model).
    """
    return {
        user: set(items)
        for user, items in interactions.groupby("user_id", sort=False)["parent_asin"]
    }