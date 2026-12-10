"""Checks for the review-based profiles (BLaIR V2 and its TF-IDF control).

No torch needed. Run from the repository root:  python -m pytest tests
"""

import gzip
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd

from src.data.review_texts import clean_text, extract
from src.models.review_profiles import ReviewProfileRecommender, TfidfReviewRecommender
from src.models.title_tfidf import TitleTfidfRecommender


TRAIN = pd.DataFrame({
    "user_id": ["u", "u", "v", "w", "x", "y", "y"],
    "parent_asin": ["a", "b", "c", "c", "d", "e", "a"],
})
PRODUCTS = pd.DataFrame(
    {"title": ["mario kart", "mario party", "zelda breath", "", "racing blue"]},
    index=["a", "b", "c", "d", "e"],
)


class Injected(ReviewProfileRecommender):
    def __init__(self, items, item_ids, review_keys, reviews):
        self.args = (items, item_ids, review_keys, reviews)

    def fit(self, train_interactions, item_features=None):
        items, item_ids, keys, reviews = self.args
        self._set_items(train_interactions, items, item_ids)
        self._set_reviews(keys, reviews)
        return self


def test_reviews_equal_to_titles_reproduce_title_tfidf():
    # If every review vector is the title vector of its item, the profile is the
    # title profile, so the ranking must be exactly the TF-IDF title ranking.
    tfidf = TitleTfidfRecommender().fit(TRAIN, SimpleNamespace(products=PRODUCTS))
    rows = tfidf.ids_.get_indexer(TRAIN["parent_asin"])
    model = Injected(tfidf.matrix_, tfidf.ids_, TRAIN[["user_id", "parent_asin"]],
                     tfidf.matrix_[rows]).fit(TRAIN)
    users, candidates = ["u", "v", "x", "y", "cold"], ["a", "b", "c", "d", "e"]
    expected = tfidf.recommend(users, candidates, TRAIN, k=3)
    result = model.recommend(users, candidates, TRAIN, k=3)
    pd.testing.assert_frame_equal(result[["user_id", "parent_asin", "rank"]],
                                  expected[["user_id", "parent_asin", "rank"]])


def test_validation_review_is_not_used_on_validation():
    items = np.eye(3, dtype=np.float32)
    item_ids = pd.Index(["a", "b", "c"])
    train = pd.DataFrame({"user_id": ["u", "v", "v"], "parent_asin": ["a", "b", "c"]})
    keys = pd.DataFrame({"user_id": ["u", "u"], "parent_asin": ["a", "c"]})
    # u's validation review (pair u-c) points towards item c.
    with_validation = np.array([[1, 0, 0], [0, 0, 1]], dtype=np.float32)
    model = Injected(items, item_ids, keys, with_validation).fit(train)
    rec = model.recommend(["u"], ["a", "b", "c"], train[train.user_id == "u"], k=2)
    # Profile = train review only (towards a, already seen): b and c both score 0,
    # so popularity order (a, b, c) decides -> b first. If the validation review
    # leaked into the profile, c would come first with a positive score.
    assert rec["parent_asin"].tolist() == ["b", "c"]
    assert rec["score"].tolist() == [0.0, 0.0]


def test_tfidf_vocabulary_ignores_validation_text(tmp_path):
    texts = pd.DataFrame({
        "user_id": ["u", "u", "v"], "parent_asin": ["a", "b", "c"],
        "split": ["train", "validation", "train"],
        "text": ["great kart racing", "secretword", "zelda adventure"],
    })
    texts.to_parquet(tmp_path / "texts.parquet", index=False)
    train = pd.DataFrame({"user_id": ["u", "v"], "parent_asin": ["a", "c"]})
    model = TfidfReviewRecommender(str(tmp_path / "texts.parquet")).fit(
        train, SimpleNamespace(products=PRODUCTS))
    assert "secretword" not in model.vectorizer_.vocabulary_
    assert "racing" in model.vectorizer_.vocabulary_
    rec = model.recommend(["u"], ["a", "c"], train, k=1)
    assert rec["parent_asin"].tolist() == ["c"]


def test_clean_text():
    assert clean_text("Great!", "Fun<br />with  friends") == "Great!. Fun with friends"
    assert clean_text(None, "") == ""


def test_extract_matches_pairs_and_timestamps(tmp_path):
    records = [
        {"user_id": "u", "parent_asin": "a", "timestamp": 1000, "title": "t1", "text": "x"},
        {"user_id": "u", "parent_asin": "a", "timestamp": 999, "title": "dup", "text": "y"},
        {"user_id": "v", "parent_asin": "b", "timestamp": 5, "title": "", "text": "z"},
        {"user_id": "zz", "parent_asin": "q", "timestamp": 1, "title": "other", "text": "w"},
    ]
    path = tmp_path / "reviews.jsonl.gz"
    with gzip.open(path, "wt", encoding="utf-8") as file:
        file.write("\n".join(json.dumps(r) for r in records) + "\n")
    wanted = {("u", "a"): ("train", 1000), ("v", "b"): ("validation", 6), ("w", "c"): ("train", 1)}
    texts, report = extract(path, wanted)
    assert dict(zip(texts["user_id"], texts["text"])) == {"u": "t1. x", "v": "z"}
    assert report["per_split"]["train"] == {"interactions": 2, "with_text": 1, "missing": 1}
    assert report["timestamp_mismatches"] == 1          # v-b: 5 vs 6
    assert report["duplicate_source_reviews"] == 1
    assert report["timestamp_field"] == "timestamp"
