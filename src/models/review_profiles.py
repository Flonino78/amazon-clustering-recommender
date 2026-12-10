"""Recommend items whose title is close to what the user wrote in their reviews.

Owner: Raphaël.

BLaIR V2 and its non-neural control. Both models:
    - describe items by their TITLE vector (as title_tfidf and blair_title);
    - describe users by the sum of the vectors of THEIR OWN REVIEWS for the
      pairs in seen_interactions, L2-normalized;
    - rank eligible candidates by cosine similarity, exclude seen items,
      break ties by training popularity, fall back to popularity for an empty
      profile, and select the top k exactly like title_tfidf.

The only difference between the two classes is the text encoder:
    BlairReviewRecommender  frozen BLaIR vectors (titles: V1 embeddings,
                            reviews: encoded on Kaggle)
    TfidfReviewRecommender  TF-IDF, vocabulary fitted on training titles and
                            training reviews only

No validation text leaks into validation results: only reviews of pairs in
seen_interactions are read, and on validation seen_interactions = train.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from ..data.interactions import group_seen_items
from .baselines import _recommendation_frame


class ReviewProfileRecommender:
    """Shared ranking: user profile from review vectors, items from title vectors."""

    def _set_items(self, train_interactions, vectors, vector_ids) -> None:
        counts = train_interactions.parent_asin.value_counts().sort_index()
        # Stable popularity order doubles as the tie-break (as in title_tfidf).
        self.ids_ = counts.sort_values(ascending=False, kind="stable").index
        positions = pd.Index(vector_ids).get_indexer(self.ids_)
        if (positions < 0).any():
            missing = list(self.ids_[positions < 0][:5])
            raise KeyError(f"{int((positions < 0).sum())} training products have no title vector, e.g. {missing}")
        self.items_ = vectors[positions]

    def _set_reviews(self, keys: pd.DataFrame, vectors) -> None:
        if len(keys) != vectors.shape[0]:
            raise ValueError("Review keys and review vectors have different lengths")
        pairs = zip(keys["user_id"].astype(str), keys["parent_asin"].astype(str))
        self.review_rows_ = {pair: row for row, pair in enumerate(pairs)}
        if len(self.review_rows_) != len(keys):
            raise ValueError("Review keys contain duplicate (user_id, parent_asin) pairs")
        self.reviews_ = vectors

    def recommend(self, user_ids, candidate_items, seen_interactions, k=10):
        users = pd.Index(user_ids).unique()
        candidates = self.ids_[self.ids_.isin(candidate_items)]
        item_vectors = self.items_[self.ids_.get_indexer(candidates)].T
        if sparse.issparse(item_vectors):
            item_vectors = item_vectors.tocsr()
        eligible = dict(zip(candidates, range(len(candidates))))
        seen = group_seen_items(seen_interactions)
        self.users_without_review_ = 0
        out_users, items, ranks, scores = [], [], [], []
        for start in range(0, len(users), 128):
            batch = users[start:start + 128]
            rows, cols, excluded = [], [], []
            for row, user in enumerate(batch):
                history = sorted(seen.get(user, ()))
                known = [self.review_rows_[(str(user), str(item))] for item in history
                         if (str(user), str(item)) in self.review_rows_]
                self.users_without_review_ += not known
                rows.extend([row] * len(known))
                cols.extend(known)
                excluded.append([eligible[item] for item in history if item in eligible])
            selector = sparse.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)),
                                         shape=(len(batch), self.reviews_.shape[0]))
            profiles = selector @ self.reviews_
            profiles = normalize(profiles if sparse.issparse(profiles) else np.asarray(profiles))
            similarities = profiles @ item_vectors
            if sparse.issparse(similarities):
                similarities = similarities.toarray()
            similarities = np.asarray(similarities, dtype=np.float64)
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


class BlairReviewRecommender(ReviewProfileRecommender):
    """Frozen BLaIR: title vectors from V1, review vectors encoded on Kaggle."""

    def __init__(self, title_embeddings_dir="data/processed/Video_Games/blair_titles",
                 review_embeddings_dir="data/processed/Video_Games/blair_reviews"):
        self.title_embeddings_dir = title_embeddings_dir
        self.review_embeddings_dir = review_embeddings_dir

    def fit(self, train_interactions, item_features=None):
        titles = Path(self.title_embeddings_dir)
        title_ids = pd.read_csv(titles / "item_ids.csv", dtype="string",
                                keep_default_na=False, na_values=[""])["parent_asin"]
        self._set_items(train_interactions, np.load(titles / "embeddings.npy").astype(np.float32),
                        pd.Index(title_ids))
        reviews = Path(self.review_embeddings_dir)
        keys = pd.read_parquet(reviews / "keys.parquet")
        # float16 on disk (Kaggle download size), float32 in memory for the products.
        self._set_reviews(keys, np.load(reviews / "embeddings.npy").astype(np.float32))
        return self


class TfidfReviewRecommender(ReviewProfileRecommender):
    """Non-neural control: same profiles and ranking, TF-IDF instead of BLaIR."""

    def __init__(self, review_texts="data/processed/Video_Games/review_texts.parquet", max_ngram=1):
        self.review_texts = review_texts
        self.max_ngram = max_ngram

    def fit(self, train_interactions, item_features=None):
        products = getattr(item_features, "products", None)
        if products is None or "title" not in products:
            raise ValueError("Pass --products with a product table that contains titles.")
        reviews = pd.read_parquet(self.review_texts)
        reviews["text"] = reviews["text"].fillna("")

        counts = train_interactions.parent_asin.value_counts().sort_index()
        train_ids = counts.sort_values(ascending=False, kind="stable").index
        titles = products.title.reindex(train_ids).fillna("")

        # Same settings as title_tfidf. Vocabulary and IDF from TRAINING text only.
        self.vectorizer_ = TfidfVectorizer(ngram_range=(1, self.max_ngram),
                                           strip_accents="unicode", sublinear_tf=True,
                                           dtype=np.float32)
        train_reviews = reviews.loc[reviews["split"] == "train", "text"]
        self.vectorizer_.fit(pd.concat([titles, train_reviews], ignore_index=True))

        self._set_items(train_interactions, self.vectorizer_.transform(titles).tocsr(), train_ids)
        self._set_reviews(reviews, self.vectorizer_.transform(reviews["text"]).tocsr())
        return self
