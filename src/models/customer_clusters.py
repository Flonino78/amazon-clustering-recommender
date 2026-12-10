"""Customer profiles, customer K-Means and cluster-popularity ranking.

Owner: Pierre-Louis.

One row per customer:
    family:*     share of the history per platform family      (mode family / both)
    platform:*   share of the history per detailed platform    (mode detailed / both)
    type:*       share of the history per product type
    median_price median known price of the reviewed products (empty if none)
    n_reviews    number of interactions

Everything that is learned (platform and type lists, price imputation, scaling
bounds) comes from the data given to fit(), which must be the training split.
Reviews are implicit interactions: they do not prove a purchase.

Build the profile tables from the repository root:
    python -m src.models.customer_clusters --splits data/processed/Video_Games \
        --products data/processed/Video_Games/product_features.csv --platform-mode family
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

from ..data.interactions import group_seen_items
from ..evaluation.runner import load_item_features


PLATFORM_MODES = ("family", "detailed", "both")
FAMILIES = ("playstation", "xbox", "nintendo", "pc", "other", "unknown")
FAMILY_PREFIXES = {
    "playstation": ("playstation", "psp"),
    "xbox": ("xbox",),
    "nintendo": ("nintendo", "wii", "game boy", "gamecube", "super nintendo"),
}
# Spelling variants found in the metadata, mapped to one name.
PLATFORM_ALIASES = {
    "nintendo wii": "wii",
    "nintendo wii u": "wii u",
    "nintendo 3ds": "nintendo 3ds & 2ds",
    "nintendo switch lite": "nintendo switch",
}


def normalize_platform(value) -> str | None:
    """Return one lower-case name per platform, or None when it is unknown."""
    if pd.isna(value):
        return None
    name = " ".join(str(value).replace("_", " ").split()).casefold()
    name = name.removeprefix("sony ").removeprefix("microsoft ")
    if not name or name == "not machine specific":
        return None
    return PLATFORM_ALIASES.get(name, name)


def platform_family(platform) -> str:
    """Family of a normalized platform. Values listing several platforms are 'other'."""
    if pd.isna(platform):
        return "unknown"
    if "," in platform or "/" in platform:
        return "other"
    if platform in ("pc", "mac"):
        return "pc"
    for family, prefixes in FAMILY_PREFIXES.items():
        if platform.startswith(prefixes):
            return family
    return "other"


def _product_attributes(item_features) -> pd.DataFrame:
    """Index the product table by parent_asin and add the platform columns.

    item_features is the ItemFeatures object of the common runner (table in
    .products) or directly the product table as a DataFrame.
    """
    if hasattr(item_features, "products"):
        item_features = item_features.products
    if item_features is None:
        raise ValueError("Customer clusters need the product table (--products)")
    table = item_features
    if "parent_asin" in table.columns:
        table = table.set_index("parent_asin")
    if not table.index.is_unique:
        raise ValueError("item_features contains duplicate parent_asin values")
    platform = table["platform"].map(normalize_platform)
    return pd.DataFrame({
        "platform": platform,
        "family": platform.map(platform_family),
        "product_type": table["product_type"],
        "price": pd.to_numeric(table["price"]).astype("float64"),
    }, index=table.index.astype("string"))


def _shares(users: pd.Series, values: pd.Series, levels: list, prefix: str) -> pd.DataFrame:
    """Share of each level in every user's history. Rows sum to 1."""
    counts = pd.crosstab(users, values).reindex(columns=levels, fill_value=0)
    shares = counts.div(counts.sum(axis=1), axis=0)
    shares.columns = [f"{prefix}:{level}" for level in levels]
    return shares


def _bounds(values: pd.Series) -> tuple:
    return float(values.min()), float(values.max())


def _min_max(values: pd.Series, bounds: tuple) -> pd.Series:
    low, high = bounds
    return ((values - low) / ((high - low) or 1.0)).clip(0.0, 1.0)


class CustomerProfiler:
    """Learn the profile definition on train, then build profiles.

    numeric_weight multiplies the price and history features in to_matrix(),
    to tune how much they count against the shares in K-Means.
    """

    def __init__(self, platform_mode: str = "family", top_platforms: int = 15,
                 numeric_weight: float = 1.0):
        if platform_mode not in PLATFORM_MODES:
            raise ValueError(f"platform_mode must be one of {PLATFORM_MODES}")
        self.platform_mode = platform_mode
        self.top_platforms = top_platforms
        self.numeric_weight = numeric_weight

    def fit(self, train_interactions: pd.DataFrame, item_features: pd.DataFrame):
        self.products_ = _product_attributes(item_features)
        history = self._join(train_interactions)

        counts = history["platform"].value_counts()
        ranked = sorted(counts.index, key=lambda name: (-counts[name], name))
        self.platforms_ = sorted(ranked[:self.top_platforms])
        self.types_ = sorted(history["product_type"].dropna().unique())

        raw = self._raw_profiles(history)
        known = raw["median_price"].dropna()
        self.price_fill_ = float(known.median()) if len(known) else 0.0
        self.price_bounds_ = _bounds(np.log1p(raw["median_price"].fillna(self.price_fill_)))
        self.history_bounds_ = _bounds(np.log1p(raw["n_reviews"]))
        return self

    def transform(self, interactions: pd.DataFrame) -> pd.DataFrame:
        """Readable profiles (used for personas), one row per user, sorted by user_id."""
        return self._raw_profiles(self._join(interactions))

    def to_matrix(self, profiles: pd.DataFrame) -> pd.DataFrame:
        """Numeric features for K-Means, every column in [0, numeric_weight] or [0, 1]."""
        matrix = profiles.drop(columns=["median_price", "n_reviews"]).astype("float64")
        price = np.log1p(profiles["median_price"].fillna(self.price_fill_))
        numeric = {
            "price": _min_max(price, self.price_bounds_),
            "price_missing": profiles["median_price"].isna().astype("float64"),
            "history": _min_max(np.log1p(profiles["n_reviews"]), self.history_bounds_),
        }
        for name, values in numeric.items():
            matrix[name] = values * self.numeric_weight
        return matrix

    def _join(self, interactions: pd.DataFrame) -> pd.DataFrame:
        pairs = interactions[["user_id", "parent_asin"]].astype("string")
        history = pairs.join(self.products_, on="parent_asin")
        history["family"] = history["family"].fillna("unknown")  # product without metadata
        return history

    def _raw_profiles(self, history: pd.DataFrame) -> pd.DataFrame:
        users = history["user_id"]
        blocks = []
        if self.platform_mode in ("family", "both"):
            blocks.append(_shares(users, history["family"], list(FAMILIES), "family"))
        if self.platform_mode in ("detailed", "both"):
            platform = history["platform"]
            detailed = platform.where(platform.isna() | platform.isin(self.platforms_), "other")
            blocks.append(_shares(users, detailed.fillna("unknown"),
                                  self.platforms_ + ["other", "unknown"], "platform"))
        types = history["product_type"].where(
            history["product_type"].isin(self.types_), "unknown"
        )
        blocks.append(_shares(users, types, self.types_ + ["unknown"], "type"))

        grouped = history.groupby("user_id")
        profiles = pd.concat(blocks, axis=1)
        profiles["median_price"] = grouped["price"].median()
        profiles["n_reviews"] = grouped.size()
        profiles.index.name = "user_id"
        return profiles.sort_index()


class CustomerClusterRecommender:
    """Recommend what the customers of the same cluster review most.

    Common interface: fit(train, item_features), then
    recommend(user_ids, candidate_items, seen_interactions, k).
    score is the share of the cluster's training interactions on the product.
    Ties are broken by global popularity, then parent_asin. Users without any
    history get the most popular products. With n_clusters=1 the ranking is the
    popularity baseline.
    """

    def __init__(self, n_clusters: int = 10, platform_mode: str = "family",
                 numeric_weight: float = 1.0, top_platforms: int = 15, seed: int = 42):
        self.n_clusters = n_clusters
        self.platform_mode = platform_mode
        self.numeric_weight = numeric_weight
        self.top_platforms = top_platforms
        self.seed = seed

    def fit(self, train_interactions: pd.DataFrame, item_features: pd.DataFrame):
        self.profiler_ = CustomerProfiler(
            self.platform_mode, self.top_platforms, self.numeric_weight
        ).fit(train_interactions, item_features)
        self.profiles_ = self.profiler_.transform(train_interactions)
        self.matrix_ = self.profiler_.to_matrix(self.profiles_)
        self.kmeans_ = KMeans(self.n_clusters, n_init=10, random_state=self.seed)
        labels = self.kmeans_.fit_predict(self.matrix_.to_numpy())
        self.labels_ = pd.Series(labels, index=self.profiles_.index, name="cluster")

        pairs = train_interactions[["user_id", "parent_asin"]].astype("string")
        clusters = pairs["user_id"].map(self.labels_)
        self.cluster_counts_ = pairs.groupby([clusters, pairs["parent_asin"]]).size()
        self.popularity_ = pairs["parent_asin"].value_counts()
        return self

    def predict_clusters(self, interactions: pd.DataFrame) -> pd.Series:
        """Cluster of every user present in the given history."""
        matrix = self.profiler_.to_matrix(self.profiler_.transform(interactions))
        return pd.Series(self.kmeans_.predict(matrix.to_numpy()), index=matrix.index)

    def _ranking(self, candidates: pd.Index, counts: pd.Series, popularity: np.ndarray):
        table = pd.DataFrame({
            "parent_asin": candidates,
            "count": counts.reindex(candidates, fill_value=0).to_numpy(dtype=np.float64),
            "popularity": popularity,
        }).sort_values(["count", "popularity", "parent_asin"],
                       ascending=[False, False, True], kind="mergesort")
        total = counts.sum() or 1
        return table["parent_asin"].tolist(), (table["count"] / total).tolist()

    def recommend(self, user_ids, candidate_items, seen_interactions: pd.DataFrame,
                  k: int = 10) -> pd.DataFrame:
        requested = pd.Index(user_ids).astype("string").unique()
        candidates = pd.Index(candidate_items).astype("string").unique()
        history = seen_interactions[seen_interactions["user_id"].isin(requested)]
        clusters = self.predict_clusters(history).to_dict() if len(history) else {}
        seen = group_seen_items(history)

        popularity = self.popularity_.reindex(candidates, fill_value=0).to_numpy(np.float64)
        rankings = {None: self._ranking(candidates, self.popularity_, popularity)}
        for cluster, counts in self.cluster_counts_.groupby(level=0):
            rankings[cluster] = self._ranking(candidates, counts.droplevel(0), popularity)

        users, items, ranks, scores = [], [], [], []
        for user in requested:
            user_seen = seen.get(user, set())
            rank = 0
            for item, score in zip(*rankings[clusters.get(user)]):
                if item in user_seen:
                    continue
                rank += 1
                users.append(user)
                items.append(item)
                ranks.append(rank)
                scores.append(score)
                if rank == k:
                    break
        return pd.DataFrame({
            "user_id": pd.array(users, dtype="string"),
            "parent_asin": pd.array(items, dtype="string"),
            "rank": np.asarray(ranks, dtype=np.int64),
            "score": np.asarray(scores, dtype=np.float64),
        })


def main() -> None:
    parser = argparse.ArgumentParser(description="Build customer profiles from train.")
    parser.add_argument("--splits", required=True, type=Path,
                        help="Directory containing train.parquet")
    parser.add_argument("--products", required=True, type=Path, help="product_features.csv")
    parser.add_argument("--platform-mode", choices=PLATFORM_MODES, default="family")
    parser.add_argument("--top-platforms", type=int, default=15)
    args = parser.parse_args()

    train = pd.read_parquet(args.splits / "train.parquet", columns=["user_id", "parent_asin"])
    profiler = CustomerProfiler(args.platform_mode, args.top_platforms)
    profiler.fit(train, load_item_features(products_csv=args.products))
    profiles = profiler.transform(train)

    name = f"customer_profiles_{args.platform_mode}"
    profiles.to_parquet(args.splits / f"{name}.parquet")
    config = {
        "platform_mode": args.platform_mode,
        "platforms": profiler.platforms_,
        "product_types": profiler.types_,
        "price_fill": profiler.price_fill_,
        "log_price_bounds": profiler.price_bounds_,
        "log_history_bounds": profiler.history_bounds_,
        "users": len(profiles),
        "users_without_price": int(profiles["median_price"].isna().sum()),
        "columns": list(profiles.columns),
    }
    (args.splits / f"{name}.json").write_text(
        json.dumps(config, indent=2) + "\n", encoding="utf-8"
    )
    print(f"{len(profiles):,} profiles, {profiles.shape[1]} columns -> "
          f"{args.splits / f'{name}.parquet'}")


if __name__ == "__main__":
    main()
