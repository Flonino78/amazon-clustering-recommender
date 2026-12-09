"""Shared evaluation runner: one procedure for every model of the project.

Owner: Raphaël.

Why:
    Each model owner must not write their own evaluation loop, otherwise the
    results stop being comparable. This module loads the protocol data once,
    evaluates any model that follows the common interface through
    evaluate_model, adds bootstrap intervals and the paired comparison with
    the popularity baseline, saves the outputs and updates one shared results
    table.

Used by:
    scripts/evaluate_model.py (command line, one model per run)
    scripts/run_experiment.py (Pierre-Louis, can import these functions)

Common model interface (README, "Data and model contracts"):
    model.fit(train_interactions, item_features)
    model.recommend(user_ids, candidate_items, seen_interactions, k=10)
"""

import importlib
import json
import re
import subprocess
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from ..data.candidates import load_candidates
from .bootstrap import bootstrap_mean_ci, paired_bootstrap_difference
from .metrics import evaluate_model


METRICS = ("hit", "ndcg")
RUN_NAME_PATTERN = re.compile(r"^[A-Za-z0-9_.-]+$")


# --------------------------------------------------------------------------
# Item features passed to model.fit
# --------------------------------------------------------------------------

@dataclass
class ItemFeatures:
    """Product features given to model.fit as item_features.

    Attributes:
        matrix: encoded product matrix (Florentin's product_encoding output), or None.
        item_ids: parent_asin of each matrix row, in row order, or None.
        feature_names: matrix column names, in column order, or None.
        products: unencoded product table indexed by parent_asin
            (platform, product_type, brand, age_rating, price), or None.

    Always align by parent_asin with rows_for(), never by row position.
    """

    matrix: sparse.csr_matrix | None = None
    item_ids: pd.Index | None = None
    feature_names: list | None = None
    products: pd.DataFrame | None = None

    def rows_for(self, items) -> np.ndarray:
        """Matrix row positions of the given parent_asin values, in the same order.

        Raises KeyError if a product has no row, instead of silently misaligning.
        """
        if self.matrix is None or self.item_ids is None:
            raise ValueError("No encoded matrix was loaded (use --encoding).")
        items = pd.Index(items).astype("string")
        positions = self.item_ids.get_indexer(items)
        if (positions < 0).any():
            missing = items[positions < 0][:5].tolist()
            raise KeyError(f"{int((positions < 0).sum())} products have no feature row, e.g. {missing}")
        return positions


def load_item_features(encoding_dir: Path | None = None,
                       products_csv: Path | None = None) -> ItemFeatures | None:
    """Load Florentin's encoded matrix and/or product table. None if neither is given.

    encoding_dir must contain the three files written by
    src.features.product_encoding: product_features_matrix.npz,
    product_feature_rows.csv and product_encoding.json.
    """
    if encoding_dir is None and products_csv is None:
        return None
    features = ItemFeatures()

    if encoding_dir is not None:
        encoding_dir = Path(encoding_dir)
        features.matrix = sparse.load_npz(encoding_dir / "product_features_matrix.npz").tocsr()
        rows = pd.read_csv(encoding_dir / "product_feature_rows.csv",
                           dtype="string", keep_default_na=False, na_values=[""])
        features.item_ids = pd.Index(rows.iloc[:, 0], name="parent_asin", dtype="string")
        config = json.loads((encoding_dir / "product_encoding.json").read_text(encoding="utf-8"))
        features.feature_names = config.get("feature_names")
        if features.matrix.shape[0] != len(features.item_ids):
            raise ValueError("Matrix rows and product_feature_rows.csv have different lengths")
        if not features.item_ids.is_unique or features.item_ids.hasnans:
            raise ValueError("product_feature_rows.csv must contain unique, non-missing IDs")
        if features.feature_names is not None and len(features.feature_names) != features.matrix.shape[1]:
            raise ValueError("feature_names and matrix columns have different lengths")

    if products_csv is not None:
        products = pd.read_csv(products_csv, dtype="string",
                               keep_default_na=False, na_values=[""])
        products = products.set_index("parent_asin")
        if "price" in products.columns:
            products["price"] = pd.to_numeric(products["price"], errors="raise").astype(float)
        if not products.index.is_unique:
            raise ValueError("Product table contains duplicate parent_asin values")
        features.products = products

    return features


# --------------------------------------------------------------------------
# Protocol data and models
# --------------------------------------------------------------------------

@dataclass
class ProtocolData:
    """Everything a model sees during one evaluation, identical for all models."""

    split: str
    train: pd.DataFrame
    targets: pd.DataFrame
    seen: pd.DataFrame
    candidates: pd.Index
    seen_policy: str


def load_protocol_data(splits_dir: Path, split: str = "validation") -> ProtocolData:
    """Load train, targets, already-seen history and candidates for one split.

    validation: targets = validation, seen = train.
    test:       targets = test, seen = train + validation. This follows the
                current proposal in the README; change it here only after the
                group decision, so every model keeps the same policy.
    Models are always fitted on train (refit on train + validation is still a
    pending group decision).
    """
    splits_dir = Path(splits_dir)
    if split not in ("validation", "test"):
        raise ValueError("split must be 'validation' or 'test'")
    train = pd.read_parquet(splits_dir / "train.parquet")
    validation = pd.read_parquet(splits_dir / "validation.parquet")
    candidates = load_candidates(splits_dir / "candidates.csv")
    if split == "validation":
        return ProtocolData(split, train, validation, train, candidates, "train")
    test = pd.read_parquet(splits_dir / "test.parquet")
    seen = pd.concat([train, validation], ignore_index=True)
    return ProtocolData(split, train, test, seen, candidates, "train + validation")


def import_model(spec: str, params: dict | None = None):
    """Build a model from "package.module:ClassName" and keyword parameters.

    Example: import_model("src.models.baselines:RandomRecommender", {"seed": 7})
    """
    if ":" not in spec:
        raise ValueError('Model spec must look like "src.models.module:ClassName"')
    module_name, class_name = spec.split(":", 1)
    model_class = getattr(importlib.import_module(module_name), class_name)
    model = model_class(**(params or {}))
    for method in ("fit", "recommend"):
        if not callable(getattr(model, method, None)):
            raise TypeError(f"{spec} has no {method}() method (common interface)")
    return model


def git_revision() -> dict:
    """Current commit and whether the working tree has uncommitted changes."""
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                                text=True, check=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain"], capture_output=True,
                                    text=True, check=True).stdout.strip())
        return {"commit": commit, "uncommitted_changes": dirty}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "uncommitted_changes": None}


# --------------------------------------------------------------------------
# Evaluation and outputs
# --------------------------------------------------------------------------

def append_to_table(table_path: Path, row: dict) -> pd.DataFrame:
    """Add one run to the shared results table, replacing a previous run with the same name."""
    table_path = Path(table_path)
    new = pd.DataFrame([row])
    if table_path.exists():
        table = pd.read_csv(table_path)
        table = table[table["name"] != row["name"]]
        table = pd.concat([table, new], ignore_index=True)
    else:
        table = new
    table_path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(table_path, index=False)
    return table


def run_evaluation(model, name: str, data: ProtocolData, out_dir: Path,
                   item_features: ItemFeatures | None = None, k: int = 10,
                   seed: int = 42, bootstrap: bool = True,
                   reference: pd.DataFrame | None = None,
                   reference_name: str = "popularity",
                   table_path: Path | None = None,
                   extra_config: dict | None = None) -> dict:
    """Evaluate one model with the shared protocol and save everything.

    Args:
        model: object following the common interface (not yet fitted).
        name: unique run name, e.g. "product_kmeans_k20". Letters, digits, _ . - only.
        data: output of load_protocol_data.
        out_dir: folder of the experiment family, e.g. results/product_clusters.
            Files are written to out_dir/<split>/<name>/.
        reference: per-user metrics of the reference model on the same split
            (popularity), for the paired comparison. Skipped if None.
        table_path: shared results table to update, e.g. results/validation_results.csv.
        extra_config: model parameters and anything needed to reproduce the run.

    Returns:
        The table row written for this run.
    """
    if not RUN_NAME_PATTERN.match(name):
        raise ValueError("Run name may only contain letters, digits, '_', '.' and '-'")

    summary, per_user = evaluate_model(model, data.train, data.targets, data.seen,
                                       data.candidates, item_features, k=k)
    created = datetime.now(timezone.utc).isoformat(timespec="seconds")
    revision = git_revision()
    row = {
        "name": name,
        "model": summary["model"],
        "split": data.split,
        "users": summary["users"],
        f"hit_rate@{k}": summary[f"hit_rate@{k}"],
        f"ndcg@{k}": summary[f"ndcg@{k}"],
        "catalogue_coverage": summary["catalogue_coverage"],
        "users_with_fewer_than_k": summary["users_with_fewer_than_k"],
        "fit_seconds": summary["fit_seconds"],
        "recommend_seconds": summary["recommend_seconds"],
    }

    if bootstrap:
        for metric in METRICS:
            interval = bootstrap_mean_ci(per_user[metric], seed=seed)
            row[f"{metric}_ci95_lower"] = interval["lower"]
            row[f"{metric}_ci95_upper"] = interval["upper"]

    comparison = None
    if reference is not None:
        comparison = {
            metric: paired_bootstrap_difference(per_user, reference, metric=metric, seed=seed)
            for metric in METRICS
        }
        for metric, result in comparison.items():
            row[f"{metric}_minus_{reference_name}"] = result["mean_difference"]
            row[f"{metric}_minus_{reference_name}_lower"] = result["lower"]
            row[f"{metric}_minus_{reference_name}_upper"] = result["upper"]
            row[f"{metric}_beats_{reference_name}"] = bool(result["lower"] > 0)

    row.update(created_utc=created, git_commit=revision["commit"],
               uncommitted_changes=revision["uncommitted_changes"])

    run_dir = Path(out_dir) / data.split / name
    run_dir.mkdir(parents=True, exist_ok=True)
    per_user.to_parquet(run_dir / "per_user.parquet", index=False)  # user IDs: never commit
    (run_dir / "summary.json").write_text(json.dumps({**summary, **row}, indent=2, default=str) + "\n",
                                          encoding="utf-8")
    if comparison is not None:
        (run_dir / f"paired_vs_{reference_name}.json").write_text(
            json.dumps(comparison, indent=2) + "\n", encoding="utf-8")
    config = {
        "name": name,
        "created_utc": created,
        "split": data.split,
        "fitted_on": "train",
        "seen_interactions": data.seen_policy,
        "candidates": int(len(data.candidates)),
        "k": k,
        "seed": seed,
        "bootstrap": bootstrap,
        "reference": reference_name if reference is not None else None,
        "item_features": {
            "matrix_shape": list(item_features.matrix.shape)
            if item_features is not None and item_features.matrix is not None else None,
            "product_table_rows": int(len(item_features.products))
            if item_features is not None and item_features.products is not None else None,
        },
        "git": revision,
        **(extra_config or {}),
    }
    (run_dir / "config.json").write_text(json.dumps(config, indent=2, default=str) + "\n",
                                         encoding="utf-8")

    if table_path is not None:
        append_to_table(table_path, row)
    return row
