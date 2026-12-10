"""Recommend unseen items by the cosine similarity of BLaIR title vectors to user history.

Owner: Raphaël.

This is TitleTfidfRecommender (src/models/title_tfidf.py, Florentin) with one
change only: item vectors are frozen BLaIR embeddings of the same titles
instead of TF-IDF vectors. Everything else is copied on purpose so that the
comparison isolates the text encoder:
    - item order: training popularity, stable, which is also the tie-break;
    - user profile: sum of the distinct seen-item vectors, L2-normalized;
    - score: cosine similarity with every eligible candidate;
    - seen items excluded; empty profile -> popularity order;
    - top-k selection and tie handling identical.
The only implementation difference is dense instead of sparse matrices.
tests/test_blair_title.py checks that both classes give the same ranking
when they receive the same vectors.

Embeddings are computed once by src.features.blair_embeddings.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.preprocessing import normalize

from ..data.interactions import group_seen_items
from .baselines import _recommendation_frame


class DenseProfileRecommender:
    """Cosine ranking of candidates against a user profile built from dense item vectors."""

    def _set_vectors(self, train_interactions: pd.DataFrame, vectors: np.ndarray,
                     vector_ids: pd.Index) -> None:
        counts = train_interactions.parent_asin.value_counts().sort_index()
        # Stable popularity order doubles as the tie-break for cosine scores (as in title_tfidf).
        self.ids_ = counts.sort_values(ascending=False, kind="stable").index
        positions = pd.Index(vector_ids).get_indexer(self.ids_)
        if (positions < 0).any():
            missing = list(self.ids_[positions < 0][:5])
            raise KeyError(f"{int((positions < 0).sum())} training products have no vector, e.g. {missing}")
        self.matrix_ = np.ascontiguousarray(vectors[positions], dtype=np.float32)

    def recommend(self, user_ids, candidate_items, seen_interactions, k=10):
        users = pd.Index(user_ids).unique()
        candidates = self.ids_[self.ids_.isin(candidate_items)]
        item_vectors = self.matrix_[self.ids_.get_indexer(candidates)].T
        positions = dict(zip(self.ids_, range(len(self.ids_))))
        eligible = dict(zip(candidates, range(len(candidates))))
        seen = group_seen_items(seen_interactions)
        out_users, items, ranks, scores = [], [], [], []
        for start in range(0, len(users), 128):
            batch = users[start:start + 128]
            rows, cols, excluded = [], [], []
            for row, user in enumerate(batch):
                history = sorted(seen.get(user, ()))
                known = [positions[item] for item in history if item in positions]
                rows.extend([row] * len(known))
                cols.extend(known)
                excluded.append([eligible[item] for item in history if item in eligible])
            history_matrix = csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)),
                                        shape=(len(batch), len(self.ids_)))
            profiles = normalize(np.asarray(history_matrix @ self.matrix_))
            similarities = profiles @ item_vectors
            for user, values, blocked in zip(batch, similarities, excluded):
                values[blocked] = -np.inf
                size = min(k, len(candidates) - len(blocked))
                if size <= 0:
                    continue
                cutoff = np.partition(values, len(values) - size)[-size]
                higher = np.flatnonzero(values > cutoff)
                equal = np.flatnonzero(values == cutoff)[:size - len(higher)]
                indices = np.concatenate((higher[np.argsort(-values[higher], kind="stable")], equal))
                out_users.extend([user] * size)
                items.extend(candidates.take(indices))
                ranks.extend(range(1, size + 1))
                scores.extend(values[indices])
        return _recommendation_frame(out_users, items, ranks, scores)


class BlairTitleRecommender(DenseProfileRecommender):
    """Title-based recommender using precomputed, frozen BLaIR embeddings."""

    def __init__(self, embeddings_dir="data/processed/Video_Games/blair_titles"):
        self.embeddings_dir = embeddings_dir

    def fit(self, train_interactions, item_features=None):
        directory = Path(self.embeddings_dir)
        vectors = np.load(directory / "embeddings.npy")
        ids = pd.read_csv(directory / "item_ids.csv", dtype="string",
                          keep_default_na=False, na_values=[""])["parent_asin"]
        if len(ids) != vectors.shape[0] or not ids.is_unique:
            raise ValueError("embeddings.npy and item_ids.csv do not match")
        self._set_vectors(train_interactions, vectors, pd.Index(ids))
        return self
