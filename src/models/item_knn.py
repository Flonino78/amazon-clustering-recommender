"""Item-kNN on transitions: "customers who reviewed X then reviewed Y".

Owner: Raphaël.

Collaborative filtering without neural networks and without product
descriptions. It is also the control for SASRec: both exploit the order of
interactions, only SASRec uses deep learning.

fit (training interactions only):
    1. Sort every user's history by (timestamp, parent_asin), the split order.
    2. For every pair (X at position p, Y at position p + d) of the same user
       with 1 <= d <= window, add 1 / d ** distance_decay to C[X, Y].
       directed=False also adds C[Y, X] ("X and Y reviewed close together").
    3. Normalize: S[X, Y] = C[X, Y] / (n_X ** alpha * n_Y ** (1 - alpha)),
       where n is the training interaction count of each product.
         alpha = 0.5 -> cosine-like, popular products are damped;
         alpha = 1.0 -> share of X's transitions that go to Y, close to P(Y | X),
                        which favours popular Y.

recommend:
    score(Y) = sum over the user's seen products H, from the most recent one,
               of recency_decay ** r * S[H, Y]   (r = 0 for the most recent)
    Seen products are excluded. Products with the same score, including the
    zero score of products with no link, keep the training popularity order,
    then parent_asin, as in the other models. A user without any link
    therefore gets the popularity ranking.

Limits to write in the report:
    - C mixes calendar periods between users (leave-last-out split), like the
      popularity counts;
    - the model is fitted on train only (refit on train + validation is still
      a pending group decision).
"""

import numpy as np
import pandas as pd
from scipy import sparse

from .baselines import _recommendation_frame


ORDER = ["user_id", "timestamp", "parent_asin"]


class ItemTransitionRecommender:
    def __init__(self, window=3, distance_decay=1.0, alpha=0.5, recency_decay=0.7, directed=True):
        self.window = window
        self.distance_decay = distance_decay
        self.alpha = alpha
        self.recency_decay = recency_decay
        self.directed = directed

    def fit(self, train_interactions, item_features=None):
        if self.window < 1:
            raise ValueError("window must be at least 1")
        if not 0.0 <= self.alpha <= 1.0:
            raise ValueError("alpha must be between 0 and 1")
        if not 0.0 < self.recency_decay <= 1.0:
            raise ValueError("recency_decay must be in (0, 1]")
        if "timestamp" not in train_interactions:
            raise ValueError("Transitions need the timestamp column")

        counts = train_interactions.parent_asin.value_counts().sort_index()
        # Stable popularity order doubles as the tie-break (as in the other models).
        self.ids_ = counts.sort_values(ascending=False, kind="stable").index
        popularity = counts.reindex(self.ids_).to_numpy(dtype=np.float64)
        n = len(self.ids_)

        ordered = train_interactions.sort_values(ORDER, kind="mergesort")
        codes = self.ids_.get_indexer(ordered["parent_asin"])
        users = ordered["user_id"].to_numpy()

        rows, cols, values = [], [], []
        for d in range(1, self.window + 1):
            same_user = users[:-d] == users[d:]      # sorted by user: same sequence
            source, target = codes[:-d][same_user], codes[d:][same_user]
            weight = np.full(len(source), 1.0 / d ** self.distance_decay)
            rows.append(source); cols.append(target); values.append(weight)
            if not self.directed:
                rows.append(target); cols.append(source); values.append(weight)
        counts_matrix = sparse.coo_matrix(
            (np.concatenate(values), (np.concatenate(rows), np.concatenate(cols))),
            shape=(n, n)).tocsr()                     # duplicates are summed
        counts_matrix.sum_duplicates()

        left = sparse.diags(1.0 / popularity ** self.alpha)
        right = sparse.diags(1.0 / popularity ** (1.0 - self.alpha))
        self.similarity_ = (left @ counts_matrix @ right).tocsr()
        self.transitions_ = int(counts_matrix.nnz)
        return self

    def _histories(self, seen_interactions) -> dict:
        """{user: product codes from the most recent to the oldest} and {user: seen set}."""
        if "timestamp" not in seen_interactions:
            raise ValueError("seen_interactions must contain the timestamp column")
        ordered = seen_interactions.sort_values(ORDER, kind="mergesort")
        positions = dict(zip(self.ids_, range(len(self.ids_))))
        recent_first, seen = {}, {}
        for user, items in ordered.groupby("user_id", sort=False)["parent_asin"]:
            items = list(items)
            seen[user] = set(items)
            recent_first[user] = [positions[i] for i in reversed(items) if i in positions]
        return recent_first, seen

    def recommend(self, user_ids, candidate_items, seen_interactions, k=10):
        users = pd.Index(user_ids).unique()
        candidates = self.ids_[self.ids_.isin(candidate_items)]
        candidate_columns = self.ids_.get_indexer(candidates)
        eligible = dict(zip(candidates, range(len(candidates))))
        recent_first, seen = self._histories(seen_interactions)
        out_users, items, ranks, scores = [], [], [], []
        for start in range(0, len(users), 256):
            batch = users[start:start + 256]
            rows, cols, weights, excluded = [], [], [], []
            for row, user in enumerate(batch):
                history = recent_first.get(user, [])
                rows.extend([row] * len(history))
                cols.extend(history)
                weights.extend(self.recency_decay ** np.arange(len(history)))
                excluded.append([eligible[i] for i in seen.get(user, ()) if i in eligible])
            profile = sparse.csr_matrix((np.asarray(weights, dtype=np.float64), (rows, cols)),
                                        shape=(len(batch), len(self.ids_)))
            similarities = (profile @ self.similarity_)[:, candidate_columns].toarray()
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
