"""Regression for the full parquet -> TF-IDF -> ranking path."""
from types import SimpleNamespace

import numpy as np
import pandas as pd

from src.models.review_profiles import TfidfReviewRecommender


def test_changing_validation_reviews_cannot_change_training_idf_or_rankings(tmp_path):
    keys = ["user_id", "parent_asin"]
    reviews = pd.DataFrame(
        [("u", "a", "train", "racing kart"), ("v", "b", "train", "chess"),
         ("w", "c", "train", "racing"), ("u", "b", "validation", "chess")],
        columns=keys + ["split", "text"],
    )
    train = reviews.loc[reviews.split == "train", keys]
    features = SimpleNamespace(products=pd.DataFrame(
        {"title": ["board", "chess pieces", "racing kart"]}, index=["a", "b", "c"]))
    models = []
    for run, replacement in enumerate(["chess", "racing kart unseenvalidationtoken"]):
        reviews.loc[reviews.split == "validation", "text"] = replacement
        path = tmp_path / f"reviews_{run}.parquet"
        reviews.to_parquet(path, index=False)
        models.append(TfidfReviewRecommender(review_texts=path).fit(train, features))

    first, second = models
    assert first.vectorizer_.vocabulary_ == second.vectorizer_.vocabulary_
    assert "unseenvalidationtoken" not in second.vectorizer_.vocabulary_
    np.testing.assert_array_equal(first.vectorizer_.idf_, second.vectorizer_.idf_)
    args = (["u", "cold"], ["a", "b", "c"], train)
    before = first.recommend(*args, k=2)
    pd.testing.assert_frame_equal(before, second.recommend(*args, k=2))
    assert before.loc[before.user_id == "u", "parent_asin"].tolist() == ["c", "b"]
