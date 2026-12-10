"""Checks that the BLaIR title model ranks exactly like the TF-IDF title model.

These tests do not need torch: they use TF-IDF vectors or hand-made vectors.
Run from the repository root:  python -m pytest tests
"""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src.features.blair_embeddings import l2_normalize, training_titles
from src.models.blair_title import BlairTitleRecommender, DenseProfileRecommender
from src.models.title_tfidf import TitleTfidfRecommender


TRAIN = pd.DataFrame({
    "user_id": ["u", "u", "v", "w", "x", "y", "y"],
    "parent_asin": ["a", "b", "c", "c", "d", "e", "a"],
})
PRODUCTS = pd.DataFrame(
    {"title": ["mario kart", "mario party", "zelda breath", "zelda tears", "", "racing blue"]},
    index=["a", "b", "c", "f", "d", "e"],
)


class InjectedVectors(DenseProfileRecommender):
    def __init__(self, vectors, ids):
        self.vectors, self.ids = vectors, ids

    def fit(self, train_interactions, item_features=None):
        self._set_vectors(train_interactions, self.vectors, self.ids)
        return self


def test_same_vectors_give_the_same_ranking_as_title_tfidf():
    tfidf = TitleTfidfRecommender().fit(TRAIN, SimpleNamespace(products=PRODUCTS))
    dense = InjectedVectors(tfidf.matrix_.toarray(), tfidf.ids_).fit(TRAIN)
    candidates = ["a", "b", "c", "d", "e"]
    users = ["u", "v", "x", "y", "cold"]
    expected = tfidf.recommend(users, candidates, TRAIN, k=3)
    result = dense.recommend(users, candidates, TRAIN, k=3)
    pd.testing.assert_frame_equal(
        result[["user_id", "parent_asin", "rank"]], expected[["user_id", "parent_asin", "rank"]])
    np.testing.assert_allclose(result["score"], expected["score"], rtol=1e-5)


def test_missing_vector_raises():
    vectors = np.eye(2, dtype=np.float32)
    with pytest.raises(KeyError):
        InjectedVectors(vectors, pd.Index(["a", "b"])).fit(TRAIN)


def test_blair_model_loads_saved_files(tmp_path):
    ids = pd.Index(["a", "b", "c", "d", "e"], dtype="string")
    vectors = l2_normalize(np.array([[1, 0], [1, 0.1], [0, 1], [0, 0], [0.5, 0.5]], dtype=np.float32))
    np.save(tmp_path / "embeddings.npy", vectors)
    pd.Series(ids, name="parent_asin").to_csv(tmp_path / "item_ids.csv", index=False)
    model = BlairTitleRecommender(embeddings_dir=str(tmp_path)).fit(TRAIN)
    rec = model.recommend(["u"], list(ids), TRAIN, k=2)
    # u has seen a and b (direction [1, 0]); e is the closest unseen item, then c.
    assert rec["parent_asin"].tolist() == ["e", "c"]


def test_zero_rows_stay_zero_after_normalization():
    vectors = l2_normalize(np.array([[3, 4], [0, 0]], dtype=np.float32))
    assert np.allclose(vectors[0], [0.6, 0.8])
    assert np.all(vectors[1] == 0)


def test_training_titles_matches_the_tfidf_input(tmp_path):
    PRODUCTS.rename_axis("parent_asin").reset_index().to_csv(tmp_path / "products.csv", index=False)
    TRAIN.to_parquet(tmp_path / "train.parquet", index=False)
    titles = training_titles(tmp_path / "products.csv", tmp_path / "train.parquet")
    assert titles.index.tolist() == ["a", "b", "c", "d", "e"]   # training products only, no "f"
    assert titles["d"] == ""                                     # missing title -> empty text
