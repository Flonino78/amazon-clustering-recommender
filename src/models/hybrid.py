"""Hybrid: weighted rank fusion of the customer K-Means and the product K-Means.

Owner: Pierre-Louis.

Why: on validation the customer model beats popularity when the target is on a platform
family the user already knows, and loses to it when the target is on a new family
(results/customer_clusters/README.md). The product K-Means ranks like popularity, so
mixing the two ranked lists lets popularity step in where the customer model is weak.

Each component returns its top `pool` products for every user (seen products already
removed, only candidate products). A product at position r of a list gets the points
1 - (r - 1) / pool in that list, 0 if it is not in the list. The final score is
    weight * points_customer + (1 - weight) * points_product
Ties are broken by training popularity, then parent_asin, like everywhere else.
weight = 1 gives the customer ranking and weight = 0 the product ranking (the tests check it).

Common interface: fit(train, item_features) and recommend(user_ids, candidate_items,
seen_interactions, k). item_features must hold the encoded matrix (--encoding) for the
product model and the product table (--products) for the customer model.

    python -m scripts.evaluate_model --model src.models.hybrid:HybridRecommender \
        --params "{\"weight\": 0.5}" --name hybrid_w50 --family hybrid \
        --splits data/processed/Video_Games --encoding data/processed/Video_Games/encoding \
        --products data/processed/Video_Games/product_features.csv
"""

import numpy as np
import pandas as pd

from .baselines import _recommendation_frame
from .customer_clusters import CustomerClusterRecommender
from .product_clusters import ProductClusterRecommender


class HybridRecommender:
    def __init__(self, weight: float = 0.5, pool: int = 100, n_clusters: int = 50,
                 platform_mode: str = "detailed", product_clusters: int = 20, seed: int = 42):
        self.weight = weight
        self.pool = pool
        self.n_clusters = n_clusters
        self.platform_mode = platform_mode
        self.product_clusters = product_clusters
        self.seed = seed

    def _build_models(self):
        """(customer model, product model). Overridden by the tests with light models."""
        return (
            CustomerClusterRecommender(n_clusters=self.n_clusters,
                                       platform_mode=self.platform_mode, seed=self.seed),
            ProductClusterRecommender(n_clusters=self.product_clusters, seed=self.seed),
        )

    def fit(self, train_interactions: pd.DataFrame, item_features=None):
        if not 0.0 <= self.weight <= 1.0:
            raise ValueError("weight must be between 0 and 1")
        if self.pool < 1:
            raise ValueError("pool must be at least 1")
        self.customer_, self.product_ = self._build_models()
        self.customer_.fit(train_interactions, item_features)
        self.product_.fit(train_interactions, item_features)
        self.popularity_ = train_interactions["parent_asin"].astype("string").value_counts()
        return self

    def recommend(self, user_ids, candidate_items, seen_interactions: pd.DataFrame,
                  k: int = 10) -> pd.DataFrame:
        pool = max(self.pool, k)
        parts = []
        for model, weight in ((self.customer_, self.weight), (self.product_, 1.0 - self.weight)):
            if weight == 0.0:
                continue
            recs = model.recommend(user_ids, candidate_items, seen_interactions, k=pool)
            points = 1.0 - (recs["rank"].to_numpy(np.float64) - 1.0) / pool
            parts.append(pd.DataFrame({
                "user_id": recs["user_id"].astype("string"),
                "parent_asin": recs["parent_asin"].astype("string"),
                "score": weight * points,
            }))
        fused = pd.concat(parts, ignore_index=True)
        fused = fused.groupby(["user_id", "parent_asin"], as_index=False)["score"].sum()
        fused["popularity"] = fused["parent_asin"].map(self.popularity_).fillna(0).to_numpy(np.float64)
        fused = fused.sort_values(["user_id", "score", "popularity", "parent_asin"],
                                  ascending=[True, False, False, True], kind="mergesort")
        top = fused.groupby("user_id", sort=False).head(k)
        ranks = top.groupby("user_id", sort=False).cumcount().to_numpy() + 1
        return _recommendation_frame(top["user_id"].tolist(), top["parent_asin"].tolist(),
                                     ranks.tolist(), top["score"].tolist())
