"""Ranking metrics shared by every model.

Owner: Raphaël.

With one relevant held-out product per user:
    HitRate@k = 1 if the target is in the top k, else 0 (equals Recall@k)
    NDCG@k    = 1 / log2(rank + 1) for a hit at position rank, else 0
    Catalogue coverage = share of candidates recommended to at least one user
"""

import time

import numpy as np
import pandas as pd


RECOMMENDATION_COLUMNS = ("user_id", "parent_asin", "rank", "score")


def validate_recommendations(recommendations: pd.DataFrame, user_ids,
                             candidate_items, seen_interactions: pd.DataFrame,
                             k: int = 10) -> dict:
    """Check the recommendation contract. Raises ValueError on any violation."""
    missing_columns = [c for c in RECOMMENDATION_COLUMNS if c not in recommendations.columns]
    if missing_columns:
        raise ValueError(f"Missing recommendation columns: {missing_columns}")

    recs = recommendations[list(RECOMMENDATION_COLUMNS)].astype(
        {"user_id": "string", "parent_asin": "string"}
    )
    users = pd.Index(user_ids).astype("string").unique()
    candidates = pd.Index(candidate_items).astype("string").unique()
    problems = []

    if recs.isna().any().any():
        problems.append("missing values in recommendations")
    if not pd.api.types.is_numeric_dtype(recs["score"]):
        problems.append("score must be numeric")
    if not pd.api.types.is_integer_dtype(recs["rank"]):
        problems.append("rank must be an integer column")
    else:
        ordered = recs.sort_values(["user_id", "rank"], kind="mergesort")
        expected = ordered.groupby("user_id", sort=False).cumcount() + 1
        if (ordered["rank"].to_numpy() != expected.to_numpy()).any():
            problems.append("ranks must be 1, 2, 3, ... for each user")
    if recs.duplicated(["user_id", "parent_asin"]).any():
        problems.append("a product is recommended twice to the same user")
    if recs.groupby("user_id").size().gt(k).any():
        problems.append(f"a user receives more than {k} recommendations")
    if (~recs["parent_asin"].isin(candidates)).any():
        problems.append("a recommended product is outside the candidate catalogue")
    if (~recs["user_id"].isin(users)).any():
        problems.append("recommendations contain users that were not requested")

    seen_pairs = seen_interactions[["user_id", "parent_asin"]].astype("string").drop_duplicates()
    already_seen = recs[["user_id", "parent_asin"]].merge(seen_pairs, how="inner")
    if len(already_seen):
        problems.append(f"{len(already_seen)} recommended products were already seen")

    if problems:
        raise ValueError("Invalid recommendations: " + "; ".join(problems))

    per_user = recs.groupby("user_id").size().reindex(users, fill_value=0)
    return {
        "requested_users": int(len(users)),
        "users_without_recommendations": int(per_user.eq(0).sum()),
        "users_with_fewer_than_k": int(per_user.lt(k).sum()),
    }


def per_user_metrics(recommendations: pd.DataFrame, targets: pd.DataFrame,
                     k: int = 10) -> pd.DataFrame:
    """One row per target user: user_id, target, rank (NaN if absent), hit, ndcg.

    Users without recommendations are kept as misses.
    """
    target_table = targets[["user_id", "parent_asin"]].astype("string").rename(
        columns={"parent_asin": "target"}
    )
    if target_table["user_id"].duplicated().any():
        raise ValueError("targets must contain exactly one row per user")

    matches = recommendations[["user_id", "parent_asin", "rank"]].astype(
        {"user_id": "string", "parent_asin": "string"}
    ).rename(columns={"parent_asin": "target"})
    result = target_table.merge(matches, on=["user_id", "target"], how="left")

    rank = result["rank"].astype("float64")
    hit = rank.notna() & rank.le(k)
    result["rank"] = rank
    result["hit"] = hit.astype(np.int64)
    result["ndcg"] = np.where(hit, 1.0 / np.log2(rank.fillna(1.0).to_numpy() + 1.0), 0.0)
    return result


def summarize_metrics(per_user: pd.DataFrame, k: int = 10) -> dict:
    """Mean HitRate@k and NDCG@k over all target users."""
    return {
        "users": int(len(per_user)),
        f"hit_rate@{k}": float(per_user["hit"].mean()),
        f"ndcg@{k}": float(per_user["ndcg"].mean()),
    }


def catalogue_coverage(recommendations: pd.DataFrame, candidate_items) -> float:
    """Share of candidate products recommended to at least one user."""
    candidates = pd.Index(candidate_items).astype("string").unique()
    if len(candidates) == 0:
        return 0.0
    recommended = recommendations["parent_asin"].astype("string")
    return float(recommended[recommended.isin(candidates)].nunique() / len(candidates))


def evaluate_model(model, train_interactions: pd.DataFrame, targets: pd.DataFrame,
                   seen_interactions: pd.DataFrame, candidate_items,
                   item_features=None, k: int = 10) -> tuple:
    """Fit, recommend, validate and score one model with the shared protocol.

    Validation: targets = validation, seen_interactions = train.
    Test: targets = test, seen_interactions = train + validation (group decision).
    Returns (summary dictionary, per-user DataFrame).
    """
    user_ids = pd.Index(targets["user_id"]).astype("string").unique()

    start = time.perf_counter()
    model.fit(train_interactions, item_features)
    fit_seconds = time.perf_counter() - start

    start = time.perf_counter()
    recommendations = model.recommend(user_ids, candidate_items, seen_interactions, k=k)
    recommend_seconds = time.perf_counter() - start

    checks = validate_recommendations(recommendations, user_ids, candidate_items,
                                      seen_interactions, k)
    per_user = per_user_metrics(recommendations, targets, k)
    summary = {"model": type(model).__name__, **summarize_metrics(per_user, k)}
    summary.update(
        catalogue_coverage=catalogue_coverage(recommendations, candidate_items),
        fit_seconds=round(fit_seconds, 3),
        recommend_seconds=round(recommend_seconds, 3),
        **checks,
    )
    return summary, per_user