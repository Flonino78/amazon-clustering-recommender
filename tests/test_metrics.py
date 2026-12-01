"""Hand-checked cases for the evaluator (README: "check small rankings by hand").

Run from the repository root:  python -m pytest tests
"""

import math

import pandas as pd
import pytest

from src.evaluation import metrics


ITEMS = [f"P{i:02d}" for i in range(1, 13)]


def recs_frame(rows: dict) -> pd.DataFrame:
    """rows = {user: [items in rank order]}"""
    users, items, ranks = [], [], []
    for user, user_items in rows.items():
        for rank, item in enumerate(user_items, start=1):
            users.append(user)
            items.append(item)
            ranks.append(rank)
    return pd.DataFrame({
        "user_id": pd.array(users, dtype="string"),
        "parent_asin": pd.array(items, dtype="string"),
        "rank": pd.array(ranks, dtype="int64"),
        "score": [1.0 / r for r in ranks],
    })


def pairs_frame(pairs: list) -> pd.DataFrame:
    """pairs = [(user, item), ...]"""
    return pd.DataFrame({
        "user_id": pd.array([u for u, _ in pairs], dtype="string"),
        "parent_asin": pd.array([i for _, i in pairs], dtype="string"),
    })


def test_hit_at_rank_1():
    result = metrics.per_user_metrics(recs_frame({"u1": ITEMS[:10]}),
                                      pairs_frame([("u1", "P01")]))
    assert result.loc[0, "hit"] == 1
    assert result.loc[0, "ndcg"] == pytest.approx(1.0)


def test_hit_at_rank_10():
    result = metrics.per_user_metrics(recs_frame({"u1": ITEMS[:10]}),
                                      pairs_frame([("u1", "P10")]))
    assert result.loc[0, "hit"] == 1
    assert result.loc[0, "ndcg"] == pytest.approx(1 / math.log2(11))


def test_missing_target():
    result = metrics.per_user_metrics(recs_frame({"u1": ITEMS[:10]}),
                                      pairs_frame([("u1", "P11")]))
    assert len(result) == 1
    assert result.loc[0, "hit"] == 0
    assert result.loc[0, "ndcg"] == 0


def test_user_without_recommendations_is_a_miss():
    result = metrics.per_user_metrics(recs_frame({"u1": ITEMS[:10]}),
                                      pairs_frame([("u1", "P01"), ("u2", "P02")]))
    assert len(result) == 2
    assert result.set_index("user_id").loc["u2", "hit"] == 0


def test_valid_recommendations_pass():
    report = metrics.validate_recommendations(
        recs_frame({"u1": ITEMS[:10], "u2": ITEMS[:3]}), ["u1", "u2"], ITEMS,
        pairs_frame([("u1", "P12")]), k=10,
    )
    assert report["users_with_fewer_than_k"] == 1
    assert report["users_without_recommendations"] == 0


def test_repeated_recommendation_is_rejected():
    with pytest.raises(ValueError):
        metrics.validate_recommendations(recs_frame({"u1": ["P01", "P01"]}), ["u1"],
                                         ITEMS, pairs_frame([]), k=10)


def test_seen_item_is_rejected():
    with pytest.raises(ValueError):
        metrics.validate_recommendations(recs_frame({"u1": ITEMS[:10]}), ["u1"], ITEMS,
                                         pairs_frame([("u1", "P01")]), k=10)


def test_item_outside_catalogue_is_rejected():
    with pytest.raises(ValueError):
        metrics.validate_recommendations(recs_frame({"u1": ["P01", "P99"]}), ["u1"],
                                         ITEMS, pairs_frame([]), k=10)


def test_coverage():
    recs = recs_frame({"u1": ["P01", "P02"], "u2": ["P02", "P01"]})
    assert metrics.catalogue_coverage(recs, ITEMS[:4]) == pytest.approx(0.5)