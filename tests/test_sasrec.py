"""Checks for the SASRec wrapper on a tiny hand-made dataset (skipped without torch).

Run from the repository root:  python -m pytest tests
"""

import pandas as pd
import pytest

pytest.importorskip("torch")

from src.models.sasrec import SASRecRecommender, left_pad


def events(rows):
    """rows = [(user, item, timestamp_ms), ...]"""
    return pd.DataFrame({
        "user_id": pd.array([u for u, _, _ in rows], dtype="string"),
        "parent_asin": pd.array([i for _, i, _ in rows], dtype="string"),
        "rating": 5.0,
        "timestamp": pd.to_datetime([t for _, _, t in rows], unit="ms", utc=True),
    })


# Every user follows A -> B -> C -> D; A is the most popular product.
TRAIN = events([(f"u{n}", item, t) for n in range(30) for t, item in enumerate("ABCD", start=1)]
               + [("v", "A", 1), ("v", "E", 2), ("v", "B", 3)])
CANDIDATES = ["A", "B", "C", "D", "E"]
SMALL = dict(hidden=16, n_blocks=1, max_len=5, batch_size=8, max_epochs=3, patience=3,
             monitor_users=50, device="cpu")


def test_left_pad():
    assert left_pad([1, 2, 3], 5) == [0, 0, 1, 2, 3]
    assert left_pad([1, 2, 3, 4, 5, 6], 4) == [3, 4, 5, 6]


def test_output_schema_and_seen_exclusion():
    model = SASRecRecommender(**SMALL).fit(TRAIN)
    seen = events([("x", "A", 10), ("x", "B", 20)])
    rec = model.recommend(["x"], CANDIDATES, seen, k=3)
    assert rec["rank"].tolist() == [1, 2, 3]
    assert not set(rec["parent_asin"]) & {"A", "B"}
    assert set(rec["parent_asin"]) <= set(CANDIDATES)
    assert len(model.history_) >= 1 and 1 <= model.best_epoch_ <= 3


def test_user_without_history_gets_popularity_order():
    model = SASRecRecommender(**SMALL).fit(TRAIN)
    rec = model.recommend(["cold"], CANDIDATES, TRAIN.iloc[:0], k=2)
    assert rec["parent_asin"].tolist() == ["A", "B"]


def test_no_more_than_eligible_candidates():
    model = SASRecRecommender(**SMALL).fit(TRAIN)
    seen = events([("x", i, t) for t, i in enumerate("ABCD", start=1)])
    rec = model.recommend(["x"], CANDIDATES, seen, k=10)
    assert rec["parent_asin"].tolist() == ["E"]


def test_same_seed_same_ranking_on_cpu():
    seen = events([("x", "A", 10)])
    first = SASRecRecommender(**SMALL).fit(TRAIN).recommend(["x"], CANDIDATES, seen, k=4)
    second = SASRecRecommender(**SMALL).fit(TRAIN).recommend(["x"], CANDIDATES, seen, k=4)
    assert first["parent_asin"].tolist() == second["parent_asin"].tolist()


def test_invalid_parameters():
    with pytest.raises(ValueError):
        SASRecRecommender(hidden=10, n_heads=3).fit(TRAIN)
