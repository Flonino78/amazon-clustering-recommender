"""Hybrid ranking on a tiny synthetic fixture (a development check, not a result)."""

import pandas as pd
import pytest

from src.evaluation.metrics import validate_recommendations
from src.models.baselines import PopularityRecommender
from src.models.customer_clusters import CustomerClusterRecommender
from src.models.hybrid import HybridRecommender


class LightHybrid(HybridRecommender):
    """Customer K-Means + popularity: no encoded matrix needed for a unit test."""

    def _build_models(self):
        return CustomerClusterRecommender(n_clusters=2), PopularityRecommender()


def _data():
    products = pd.DataFrame({
        "parent_asin": ["p1", "p2", "p3", "x1", "x2", "x3"],
        "platform": ["PlayStation 4"] * 3 + ["Xbox One"] * 3,
        "product_type": ["game"] * 6,
        "price": ["10"] * 6,
    })
    history = {
        "a": ["p1", "p2"], "b": ["p1", "p2"], "c": ["p1", "p3"], "d": ["p1", "p2"],
        "e": ["x1", "x2"], "f": ["x1", "x2"], "g": ["x1", "x3"],
    }
    train = pd.DataFrame(
        [(user, item) for user, items in history.items() for item in items],
        columns=["user_id", "parent_asin"],
    )
    return train, products


def _recommend(model, train, products, users, k=3):
    model.fit(train, products)
    return model.recommend(users, products["parent_asin"], train, k=k)


def _lists(recs):
    return recs.sort_values(["user_id", "rank"]).groupby("user_id")["parent_asin"].apply(list)


def test_weight_one_is_the_customer_model_and_zero_the_second_model():
    train, products = _data()
    users = ["c", "g", "new"]
    customer = _recommend(CustomerClusterRecommender(n_clusters=2), train, products, users)
    popularity = _recommend(PopularityRecommender(), train, products, users)

    only_customer = _recommend(LightHybrid(weight=1.0, pool=6), train, products, users)
    only_second = _recommend(LightHybrid(weight=0.0, pool=6), train, products, users)
    assert _lists(only_customer).to_dict() == _lists(customer).to_dict()
    assert _lists(only_second).to_dict() == _lists(popularity).to_dict()


def test_mixed_output_respects_the_recommendation_schema():
    train, products = _data()
    users = ["a", "c", "g", "new"]
    candidates = products["parent_asin"]
    recs = _recommend(LightHybrid(weight=0.5, pool=6), train, products, users)
    validate_recommendations(recs, users, candidates, train, k=3)


def test_weight_moves_the_ranking_between_the_two_models():
    train, products = _data()
    low = _lists(_recommend(LightHybrid(weight=0.1, pool=6), train, products, ["g"]))["g"]
    high = _lists(_recommend(LightHybrid(weight=0.9, pool=6), train, products, ["g"]))["g"]
    assert low[0] == "p1"   # the most popular product, which g has not seen
    assert high[0] == "x2"  # the favourite of g's own cluster


def test_invalid_settings_are_refused():
    train, products = _data()
    with pytest.raises(ValueError):
        LightHybrid(weight=1.5).fit(train, products)
    with pytest.raises(ValueError):
        LightHybrid(pool=0).fit(train, products)
