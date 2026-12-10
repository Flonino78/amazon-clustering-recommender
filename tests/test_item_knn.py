"""Hand-checked cases for the item-kNN on transitions.

Run from the repository root:  python -m pytest tests
"""

import numpy as np
import pandas as pd
import pytest

from src.models.item_knn import ItemTransitionRecommender


def events(rows):
    """rows = [(user, item, timestamp_ms), ...]"""
    return pd.DataFrame({
        "user_id": pd.array([u for u, _, _ in rows], dtype="string"),
        "parent_asin": pd.array([i for _, i, _ in rows], dtype="string"),
        "rating": 5.0,
        "timestamp": pd.to_datetime([t for _, _, t in rows], unit="ms", utc=True),
    })


# Popularity: A 3, B 2, C 1, D 1, E 1 -> order A, B, then C, D, E by parent_asin.
# Transitions: A->B (u1, u2), A->C (u3), B->D (u2), C->E (u3).
TRAIN = events([
    ("u1", "A", 1), ("u1", "B", 2),
    ("u2", "A", 1), ("u2", "B", 2), ("u2", "D", 3),
    ("u3", "A", 1), ("u3", "C", 2), ("u3", "E", 3),
])
CANDIDATES = ["A", "B", "C", "D", "E"]


def fitted(**params):
    params = {"window": 1, "alpha": 1.0, "recency_decay": 1.0, **params}
    return ItemTransitionRecommender(**params).fit(TRAIN)


def score(model, source, target):
    return model.similarity_[model.ids_.get_loc(source), model.ids_.get_loc(target)]


def test_counts_with_alpha_one_are_shares_of_transitions():
    model = fitted()
    assert model.ids_.tolist() == ["A", "B", "C", "D", "E"]
    assert score(model, "A", "B") == pytest.approx(2 / 3)   # 2 transitions / 3 interactions of A
    assert score(model, "A", "C") == pytest.approx(1 / 3)
    assert score(model, "B", "A") == 0                        # directed: no backward link


def test_window_and_distance_decay():
    model = fitted(window=2, distance_decay=1.0)
    # u2: A ... D at distance 2 -> weight 1/2, divided by n_A = 3.
    assert score(model, "A", "D") == pytest.approx(0.5 / 3)
    assert score(fitted(window=1), "A", "D") == 0


def test_alpha_half_damps_popular_targets():
    model = fitted(alpha=0.5)
    assert score(model, "A", "B") == pytest.approx(2 / (3 ** 0.5 * 2 ** 0.5))


def test_successor_is_recommended_and_seen_items_excluded():
    seen = events([("x", "A", 10)])
    rec = fitted().recommend(["x"], CANDIDATES, seen, k=3)
    # B (2/3) before C (1/3), then D and E have no link: popularity order -> D.
    assert rec["parent_asin"].tolist() == ["B", "C", "D"]
    assert "A" not in rec["parent_asin"].tolist()


def test_most_recent_item_weighs_more():
    seen = events([("x", "C", 10), ("x", "B", 20)])       # B is the most recent
    # B->D = 1/n_B = 1/2 and C->E = 1/n_C = 1.
    # Without recency weighting: D = 0.5, E = 1 -> E first.
    no_decay = fitted(recency_decay=1.0).recommend(["x"], CANDIDATES, seen, k=1)
    assert no_decay["parent_asin"].tolist() == ["E"]
    # recency_decay = 0.4: D = 0.5 * 1 = 0.5, E = 1 * 0.4 = 0.4 -> D first.
    decayed = fitted(recency_decay=0.4).recommend(["x"], CANDIDATES, seen, k=1)
    assert decayed["parent_asin"].tolist() == ["D"]


def test_user_without_links_gets_popularity_order():
    seen = events([("x", "E", 10)])                       # E has no successor
    rec = fitted().recommend(["x", "cold"], CANDIDATES, seen, k=2)
    assert rec[rec.user_id == "x"]["parent_asin"].tolist() == ["A", "B"]
    assert rec[rec.user_id == "cold"]["parent_asin"].tolist() == ["A", "B"]


def test_undirected_adds_backward_links():
    model = fitted(directed=False)
    assert score(model, "B", "A") == pytest.approx(2 / 2)  # 2 links / n_B = 2


def test_invalid_parameters():
    with pytest.raises(ValueError):
        ItemTransitionRecommender(window=0).fit(TRAIN)
    with pytest.raises(ValueError):
        ItemTransitionRecommender(alpha=1.5).fit(TRAIN)
