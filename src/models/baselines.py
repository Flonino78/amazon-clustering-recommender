"""Random and most-popular baselines.

Owner: Raphaël.

Both classes follow the common model interface from the README:

    model.fit(train_interactions, item_features)
    recommendations = model.recommend(user_ids, candidate_items, seen_interactions, k=10)

Recommendation schema: user_id (string), parent_asin (string),
rank (int, from 1), score (float, higher = more recommended);
at most k unique products per user, never a product already seen.
"""

import zlib

import numpy as np
import pandas as pd

from ..data.interactions import group_seen_items


def _recommendation_frame(users: list, items: list, ranks: list, scores: list) -> pd.DataFrame:
    """Build a DataFrame that follows the recommendation schema."""
    return pd.DataFrame({
        "user_id": pd.array(users, dtype="string"),
        "parent_asin": pd.array(items, dtype="string"),
        "rank": np.asarray(ranks, dtype=np.int64),
        "score": np.asarray(scores, dtype=np.float64),
    })


class RandomRecommender:
    """Recommend k unseen eligible products uniformly at random (lower bound)."""

    def __init__(self, seed: int = 42):
        self.seed = seed

    def fit(self, train_interactions: pd.DataFrame, item_features=None):
        return self

    def recommend(self, user_ids, candidate_items, seen_interactions: pd.DataFrame,
                  k: int = 10) -> pd.DataFrame:
        candidates = pd.Index(candidate_items).astype("string").unique().to_numpy()
        seen = group_seen_items(seen_interactions)
        users, items, ranks, scores = [], [], [], []

        for user in pd.Index(user_ids).unique():
            user_seen = seen.get(user, set())
            # One generator per user: the draw does not depend on the other users.
            rng = np.random.default_rng([self.seed, zlib.crc32(str(user).encode("utf-8"))])
            draw_size = min(len(candidates), k + len(user_seen))
            drawn = rng.choice(len(candidates), size=draw_size, replace=False)
            picked = [candidates[index] for index in drawn if candidates[index] not in user_seen][:k]
            for rank, item in enumerate(picked, start=1):
                users.append(user)
                items.append(item)
                ranks.append(rank)
                scores.append(1.0 / rank)

        return _recommendation_frame(users, items, ranks, scores)


class PopularityRecommender:
    """Recommend the most reviewed training products the user has not seen."""

    def fit(self, train_interactions: pd.DataFrame, item_features=None):
        # Same counting rule as Florentin's product_encoding.py: one row = one interaction.
        self.counts_ = train_interactions["parent_asin"].astype("string").value_counts()
        return self

    def recommend(self, user_ids, candidate_items, seen_interactions: pd.DataFrame,
                  k: int = 10) -> pd.DataFrame:
        candidates = pd.Index(candidate_items).astype("string").unique()
        ranking = pd.DataFrame({
            "parent_asin": candidates,
            "score": self.counts_.reindex(candidates, fill_value=0).to_numpy(dtype=np.float64),
        }).sort_values(["score", "parent_asin"], ascending=[False, True], kind="mergesort")
        ranked_items = ranking["parent_asin"].tolist()
        ranked_scores = ranking["score"].tolist()

        seen = group_seen_items(seen_interactions)
        users, items, ranks, scores = [], [], [], []
        for user in pd.Index(user_ids).unique():
            user_seen = seen.get(user, set())
            rank = 0
            for item, score in zip(ranked_items, ranked_scores):
                if item in user_seen:
                    continue
                rank += 1
                users.append(user)
                items.append(item)
                ranks.append(rank)
                scores.append(score)
                if rank == k:
                    break

        return _recommendation_frame(users, items, ranks, scores)