"""Hand-checked cases for the comparison with the official split files.

Run from the repository root:  python -m pytest tests
"""

import pandas as pd

from src.data import official_split


def events(rows: list) -> pd.DataFrame:
    """rows = [(user, item, timestamp_ms), ...]"""
    return pd.DataFrame({
        "user_id": pd.array([u for u, _, _ in rows], dtype="string"),
        "parent_asin": pd.array([i for _, i, _ in rows], dtype="string"),
        "rating": [5.0] * len(rows),
        "timestamp": pd.to_datetime([t for _, _, t in rows], unit="ms", utc=True),
    })


def splits(train, validation, test) -> dict:
    return {"train": events(train), "validation": events(validation), "test": events(test)}


TRAIN = [("u1", "P1", 1000), ("u1", "P2", 2000), ("u1", "P3", 3000)]


def test_identical_splits():
    local = splits(TRAIN, [("u1", "P4", 4000)], [("u1", "P5", 5000)])
    official = splits(TRAIN, [("u1", "P4", 4000)], [("u1", "P5", 5000)])
    report = official_split.compare_splits(local, official)
    assert report["identical"] is True
    assert report["pairs_in_both"] == 5
    assert report["users_with_any_difference"] == 0


def test_swapped_holdout_explained_by_tie():
    # Same timestamp for the last two events: the tie-break decides the order.
    local = splits(TRAIN, [("u1", "P4", 4000)], [("u1", "P5", 4000)])
    official = splits(TRAIN, [("u1", "P5", 4000)], [("u1", "P4", 4000)])
    report = official_split.compare_splits(local, official)
    assert report["identical"] is False
    assert report["pairs_in_different_split"] == 2
    assert report["split_assignment_local_vs_official"]["validation"]["test"] == 1
    assert report["users_with_difference_explained_by_tie"] == 1
    assert report["users_with_unexplained_difference"] == 0


def test_train_validation_swap_explained_by_tie():
    # Last training event and validation event share a timestamp.
    local = splits(TRAIN, [("u1", "P4", 3000)], [("u1", "P5", 5000)])
    official = splits(TRAIN[:2] + [("u1", "P4", 3000)], [("u1", "P3", 3000)], [("u1", "P5", 5000)])
    report = official_split.compare_splits(local, official)
    assert report["pairs_in_different_split"] == 2
    assert report["split_assignment_local_vs_official"]["train"]["validation"] == 1
    assert report["users_with_difference_explained_by_tie"] == 1
    assert report["users_with_unexplained_difference"] == 0


def test_swapped_holdout_without_tie_is_unexplained():
    local = splits(TRAIN, [("u1", "P4", 4000)], [("u1", "P5", 5000)])
    official = splits(TRAIN, [("u1", "P5", 5000)], [("u1", "P4", 4000)])
    report = official_split.compare_splits(local, official)
    assert report["users_with_unexplained_difference"] == 1


def test_missing_pair_and_timestamp_mismatch():
    local = splits(TRAIN, [("u1", "P4", 4000)], [("u1", "P5", 5000)])
    official = splits(TRAIN[:2], [("u1", "P4", 4500)], [("u1", "P5", 5000)])
    report = official_split.compare_splits(local, official)
    assert report["pairs_only_in_local"] == 1
    assert report["pairs_only_in_official"] == 0
    assert report["timestamp_mismatches"] == 1


def test_duplicates_are_counted():
    local = splits(TRAIN, [("u1", "P4", 4000)], [("u1", "P5", 5000)])
    official = splits(TRAIN + [("u1", "P1", 1000)], [("u1", "P4", 4000)], [("u1", "P5", 5000)])
    report = official_split.compare_splits(local, official)
    assert report["duplicate_pairs"] == {"local": 0, "official": 1}
    assert report["identical"] is False