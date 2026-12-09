"""Recommend unseen items by the cosine similarity of their titles to user history."""
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from ..data.interactions import group_seen_items
from .baselines import _recommendation_frame


class TitleTfidfRecommender:
    def __init__(self, max_ngram=1):
        self.max_ngram = max_ngram

    def fit(self, train_interactions, item_features=None):
        products = getattr(item_features, "products", None)
        if products is None or "title" not in products:
            raise ValueError("Regenerate the product table with titles and pass --products.")
        counts = train_interactions.parent_asin.value_counts().sort_index()
        # Stable popularity order doubles as the tie-break for cosine scores.
        self.ids_ = counts.sort_values(ascending=False, kind="stable").index
        titles = products.title.reindex(self.ids_).fillna("")
        self.vectorizer_ = TfidfVectorizer(ngram_range=(1, self.max_ngram),
                                          strip_accents="unicode", sublinear_tf=True,
                                          dtype=np.float32)
        if any(self.vectorizer_.build_analyzer()(text) for text in titles):
            self.matrix_ = self.vectorizer_.fit_transform(titles)
        else:
            self.matrix_ = csr_matrix((len(titles), 1), dtype=np.float32)
        return self

    def recommend(self, user_ids, candidate_items, seen_interactions, k=10):
        users = pd.Index(user_ids).unique()
        candidates = self.ids_[self.ids_.isin(candidate_items)]
        item_vectors = self.matrix_[self.ids_.get_indexer(candidates)].T.tocsr()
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
            # Normalizing the sum gives the same direction as normalizing the mean.
            profiles = normalize(history_matrix @ self.matrix_)
            similarities = (profiles @ item_vectors).toarray()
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
