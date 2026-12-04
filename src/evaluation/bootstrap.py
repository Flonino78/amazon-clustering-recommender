"""User-level bootstrap for confidence intervals and paired model comparison.

Owner: Raphaël. Planned for week 4.

README, step 6: 1,000 user bootstrap resamples for 95 % intervals; compare
models with paired per-user differences on the same resamples.
"""

import numpy as np
import pandas as pd


N_RESAMPLES = 1_000
CONFIDENCE = 0.95


def _resampled_means(values: np.ndarray, n_resamples: int, seed: int) -> np.ndarray:
    """Means of n_resamples samples drawn with replacement, same size as values.

    The same seed gives the same resampled users for every call of the same
    size, so all models are compared on identical resamples.
    """
    rng = np.random.default_rng(seed)
    n = len(values)
    means = np.empty(n_resamples, dtype=np.float64)
    for i in range(n_resamples):
        means[i] = values[rng.integers(0, n, size=n)].mean()
    return means


def _interval(samples: np.ndarray, confidence: float) -> tuple:
    alpha = 1.0 - confidence
    lower, upper = np.quantile(samples, [alpha / 2, 1 - alpha / 2])
    return float(lower), float(upper)


def bootstrap_mean_ci(values, n_resamples: int = N_RESAMPLES,
                      confidence: float = CONFIDENCE, seed: int = 42) -> dict:
    """Percentile confidence interval of the mean of a per-user metric."""
    values = np.asarray(values, dtype=np.float64)
    if len(values) == 0 or np.isnan(values).any():
        raise ValueError("values must be a non-empty array without NaN")
    lower, upper = _interval(_resampled_means(values, n_resamples, seed), confidence)
    return {"mean": float(values.mean()), "lower": lower, "upper": upper,
            "n_users": int(len(values)), "n_resamples": n_resamples, "seed": seed}


def paired_bootstrap_difference(per_user_a: pd.DataFrame, per_user_b: pd.DataFrame,
                                metric: str = "hit", n_resamples: int = N_RESAMPLES,
                                confidence: float = CONFIDENCE, seed: int = 42) -> dict:
    """Interval of the mean per-user difference "model A minus model B"."""
    a = per_user_a.set_index("user_id")[metric]
    b = per_user_b.set_index("user_id")[metric]
    if a.index.has_duplicates or b.index.has_duplicates:
        raise ValueError("each user must appear once per model")
    if len(a) != len(b) or not a.index.isin(b.index).all():
        raise ValueError("both models must be evaluated on exactly the same users")

    differences = (a - b.reindex(a.index)).to_numpy(dtype=np.float64)
    lower, upper = _interval(_resampled_means(differences, n_resamples, seed), confidence)
    return {"metric": metric, "mean_difference": float(differences.mean()),
            "lower": lower, "upper": upper,
            "excludes_zero": bool(lower > 0 or upper < 0),
            "n_users": int(len(differences)), "n_resamples": n_resamples, "seed": seed}