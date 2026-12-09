"""Hand-checked customer profiles and clusters on a tiny synthetic fixture (not real results)."""

import pandas as pd
import pytest

from src.evaluation.metrics import validate_recommendations
from src.evaluation.runner import ItemFeatures
from src.models.baselines import PopularityRecommender
from src.models.customer_clusters import (
    CustomerClusterRecommender,
    CustomerProfiler,
    normalize_platform,
    platform_family,
)


PRODUCTS = pd.DataFrame({
    "parent_asin": ["ps4", "ps3", "xbox", "mystery"],
    "platform": ["PlayStation 4", "PlayStation 3", "Xbox One", None],
    "product_type": ["game", "game", "accessory", None],
    "price": ["10", "30", None, None],
})

TRAIN = pd.DataFrame({
    "user_id": ["ana", "ana", "ana", "ana", "bob", "bob"],
    "parent_asin": ["ps4", "ps4", "ps3", "xbox", "mystery", "no-metadata"],
})


def test_platform_variants_and_families():
    assert normalize_platform("Sony PlayStation 4") == "playstation 4"
    assert normalize_platform("playstation_5") == "playstation 5"
    assert normalize_platform("Nintendo Wii") == "wii"
    assert normalize_platform("not_machine_specific") is None
    assert platform_family("psp") == "playstation"
    assert platform_family("game boy color") == "nintendo"
    assert platform_family("mac") == "pc"
    assert platform_family("sega saturn") == "other"
    assert platform_family("pc, sega saturn") == "other"
    assert platform_family(None) == "unknown"


def test_family_profiles_by_hand():
    profiler = CustomerProfiler("family").fit(TRAIN, PRODUCTS)
    profiles = profiler.transform(TRAIN)

    ana = profiles.loc["ana"]
    assert ana["family:playstation"] == 0.75
    assert ana["family:xbox"] == 0.25
    assert ana["type:game"] == 0.75
    assert ana["type:accessory"] == 0.25
    assert ana["median_price"] == 10.0  # prices 10, 10, 30; the Xbox one is unknown
    assert ana["n_reviews"] == 4

    bob = profiles.loc["bob"]
    assert bob["family:unknown"] == 1.0
    assert bob["type:unknown"] == 1.0
    assert pd.isna(bob["median_price"])
    assert not any(column.startswith("platform:") for column in profiles.columns)


def test_detailed_and_both_modes():
    detailed = CustomerProfiler("detailed", top_platforms=1).fit(TRAIN, PRODUCTS)
    ana = detailed.transform(TRAIN).loc["ana"]
    assert ana["platform:playstation 4"] == 0.5
    assert ana["platform:other"] == 0.5

    both = CustomerProfiler("both").fit(TRAIN, PRODUCTS).transform(TRAIN)
    assert both.loc["ana", "family:playstation"] == 0.75
    assert both.loc["ana", "platform:playstation 3"] == 0.25


def test_matrix_is_bounded_and_fitted_on_train_only():
    profiler = CustomerProfiler("family").fit(TRAIN, PRODUCTS)
    later = pd.DataFrame({"user_id": ["cid"], "parent_asin": ["ps3"]})
    fill, bounds = profiler.price_fill_, profiler.price_bounds_

    matrix = profiler.to_matrix(profiler.transform(pd.concat([TRAIN, later])))

    assert (profiler.price_fill_, profiler.price_bounds_) == (fill, bounds)
    assert matrix.notna().all().all()
    assert matrix.min().min() >= 0.0 and matrix.max().max() <= 1.0
    assert matrix.loc["bob", "price_missing"] == 1.0


def test_invalid_inputs():
    with pytest.raises(ValueError):
        CustomerProfiler("families")
    with pytest.raises(ValueError):
        CustomerProfiler().fit(TRAIN, pd.concat([PRODUCTS, PRODUCTS]))


def test_fit_accepts_item_features_of_the_runner():
    """The common runner passes an ItemFeatures object, not a DataFrame."""
    train, products = _two_communities()
    table = products.set_index("parent_asin")
    table["price"] = table["price"].astype(float)  # as load_item_features does
    features = ItemFeatures(products=table)

    from_runner = CustomerClusterRecommender(n_clusters=2).fit(train, features)
    from_frame = CustomerClusterRecommender(n_clusters=2).fit(train, products)
    users, candidates = ["c", "g", "new"], products["parent_asin"]
    pd.testing.assert_frame_equal(
        from_runner.recommend(users, candidates, train, k=2),
        from_frame.recommend(users, candidates, train, k=2),
    )


def test_fit_without_product_table_is_refused():
    train, _ = _two_communities()
    with pytest.raises(ValueError, match="product table"):
        CustomerClusterRecommender(n_clusters=2).fit(train, ItemFeatures())
    with pytest.raises(ValueError, match="product table"):
        CustomerClusterRecommender(n_clusters=2).fit(train, None)


def _two_communities():
    """Four PlayStation users and three Xbox users, with different favourites."""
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


def test_clusters_recommend_their_own_products():
    train, products = _two_communities()
    model = CustomerClusterRecommender(n_clusters=2).fit(train, products)
    users, candidates = ["c", "g", "new"], products["parent_asin"]
    recs = model.recommend(users, candidates, train, k=2)

    validate_recommendations(recs, users, candidates, train, k=2)
    by_user = recs.groupby("user_id")["parent_asin"].apply(list)
    assert by_user["c"][0] == "p2"
    assert by_user["g"][0] == "x2"
    # no history: most popular products (p1: 4 reviews, then p2 and x1 tied at 3)
    assert by_user["new"] == ["p1", "p2"]


def test_one_cluster_equals_popularity():
    train, products = _two_communities()
    users, candidates = train["user_id"].unique(), products["parent_asin"]
    cluster = CustomerClusterRecommender(n_clusters=1).fit(train, products)
    popular = PopularityRecommender().fit(train)

    columns = ["user_id", "parent_asin", "rank"]
    pd.testing.assert_frame_equal(
        cluster.recommend(users, candidates, train, k=3)[columns],
        popular.recommend(users, candidates, train, k=3)[columns],
    )
