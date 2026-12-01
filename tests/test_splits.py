"""Hand-checked cases for the leave-last-out split.

Run from the repository root:  python -m pytest tests
"""

import pandas as pd
import pytest

from src.data import interactions, splits


def events(rows: list) -> pd.DataFrame:
    """rows = [(user, item, timestamp_ms), ...]"""
    return pd.DataFrame({
        "user_id": pd.array([u for u, _, _ in rows], dtype="string"),
        "parent_asin": pd.array([i for _, i, _ in rows], dtype="string"),
        "rating": [5.0] * len(rows),
        "timestamp": pd.to_datetime([t for _, _, t in rows], unit="ms", utc=True),
    })


FIVE_EVENTS = [("u1", f"P{i}", i * 1000) for i in range(1, 6)]


def test_last_event_goes_to_test():
    train, validation, test = splits.leave_last_out_split(events(FIVE_EVENTS))
    assert test["parent_asin"].tolist() == ["P5"]
    assert validation["parent_asin"].tolist() == ["P4"]
    assert sorted(train["parent_asin"].tolist()) == ["P1", "P2", "P3"]


def test_split_does_not_depend_on_file_order():
    original = splits.leave_last_out_split(events(FIVE_EVENTS))
    shuffled = splits.leave_last_out_split(events(FIVE_EVENTS).sample(frac=1, random_state=0))
    for a, b in zip(original, shuffled):
        assert a.equals(b)


def test_tie_on_last_two_events_is_deterministic():
    rows = [("u1", "P1", 1000), ("u1", "P2", 2000), ("u1", "P3", 3000),
            ("u1", "PB", 5000), ("u1", "PA", 5000)]
    frame = events(rows)
    _, validation, test = splits.leave_last_out_split(frame)
    # Tie-break on parent_asin: PA sorts before PB, so PB is the last event.
    assert test["parent_asin"].tolist() == ["PB"]
    assert validation["parent_asin"].tolist() == ["PA"]

    _, _, test_shuffled = splits.leave_last_out_split(frame.sample(frac=1, random_state=1))
    assert test_shuffled["parent_asin"].tolist() == ["PB"]

    ties = interactions.find_same_user_ties(frame)
    assert len(ties) == 2
    assert ties["affects_holdout"].all()


def test_splits_cover_original_rows_exactly():
    rows = FIVE_EVENTS + [("u2", f"Q{i}", i * 1000) for i in range(1, 4)]
    frame = events(rows)
    train, validation, test = splits.leave_last_out_split(frame)
    report = splits.check_split(frame, train, validation, test)
    assert report["rows"] == {"train": 4, "validation": 2, "test": 2}


def test_user_with_two_events_is_rejected():
    with pytest.raises(ValueError):
        splits.leave_last_out_split(events([("u1", "P1", 1000), ("u1", "P2", 2000)]))