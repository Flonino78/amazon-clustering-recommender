"""Rank products by training popularity and the user's affinity for product clusters."""
import heapq
from collections import Counter

import pandas as pd
from sklearn.cluster import KMeans

from ..data.interactions import group_seen_items
from .baselines import _recommendation_frame


class ProductClusterRecommender:
    def __init__(self, n_clusters=20, seed=42, include_popularity=True, prior_strength=5):
        self.n_clusters = n_clusters
        self.seed = seed
        self.include_popularity = include_popularity
        self.prior_strength = prior_strength

    def fit(self, train_interactions, item_features=None):
        if self.prior_strength <= 0:
            raise ValueError("prior_strength must be positive")
        if item_features is None or item_features.matrix is None:
            raise ValueError("Product K-Means requires --encoding")
        counts = train_interactions.parent_asin.value_counts().sort_index()
        ids = counts.index
        matrix = item_features.matrix[item_features.rows_for(ids)]
        if not self.include_popularity:
            column = item_features.feature_names.index("log_train_interaction_count:standardized")
            matrix = matrix[:, [i for i in range(matrix.shape[1]) if i != column]]
        labels = KMeans(n_clusters=self.n_clusters, random_state=self.seed,
                        n_init=10).fit_predict(matrix)
        self.cluster_for_ = dict(zip(ids, labels))
        self.counts_ = counts.to_dict()
        self.mass_ = counts.groupby(labels).sum().to_dict()
        self.total_ = int(counts.sum())
        return self

    def recommend(self, user_ids, candidate_items, seen_interactions, k=10):
        # Within each cluster the user-specific multiplier is constant.
        # Sorting once lets a heap merge cluster lists without scoring every pair.
        buckets = {}
        for item in sorted(set(candidate_items), key=lambda x: (-self.counts_[x], x)):
            buckets.setdefault(self.cluster_for_[item], []).append(item)
        histories = group_seen_items(seen_interactions)
        users, items, ranks, scores = [], [], [], []
        for user in pd.Index(user_ids).unique():
            seen = histories.get(user, set())
            profile = Counter(self.cluster_for_[i] for i in seen if i in self.cluster_for_)
            # Posterior cluster probability times within-cluster item probability.
            # The common denominator (history size + prior strength) cancels in ranking.
            multipliers = {c: profile[c] / self.mass_[c] + self.prior_strength / self.total_
                           for c in buckets}
            heap = [(-self.counts_[group[0]] * multipliers[c], group[0], c, 0)
                    for c, group in buckets.items()]
            heapq.heapify(heap)
            rank = 0
            while heap and rank < k:
                neg_score, item, cluster, position = heapq.heappop(heap)
                if item not in seen:
                    rank += 1
                    users.append(user)
                    items.append(item)
                    ranks.append(rank)
                    scores.append(-neg_score)
                position += 1
                if position < len(buckets[cluster]):
                    following = buckets[cluster][position]
                    heapq.heappush(heap, (-self.counts_[following] * multipliers[cluster],
                                          following, cluster, position))
        return _recommendation_frame(users, items, ranks, scores)
