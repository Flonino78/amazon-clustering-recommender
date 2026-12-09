"""Checks for the shared evaluation runner on a tiny hand-made dataset.

Run from the repository root:  python -m pytest tests
"""

import json

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from src.evaluation import runner
from src.models.baselines import PopularityRecommender, RandomRecommender


def events(rows: list) -> pd.DataFrame:
    """rows = [(user, item, timestamp_ms), ...]"""
    return pd.DataFrame({
        "user_id": pd.array([u for u, _, _ in rows], dtype="string"),
        "parent_asin": pd.array([i for _, i, _ in rows], dtype="string"),
        "rating": [5.0] * len(rows),
        "timestamp": pd.to_datetime([t for _, _, t in rows], unit="ms", utc=True),
    })


@pytest.fixture
def splits_dir(tmp_path):
    """Two users. P1 is the most popular training product."""
    train = events([("u1", "P1", 1), ("u1", "P2", 2), ("u1", "P3", 3),
                    ("u2", "P1", 1), ("u2", "P4", 2), ("u2", "P5", 3)])
    validation = events([("u1", "P4", 4), ("u2", "P2", 4)])
    test = events([("u1", "P5", 5), ("u2", "P3", 5)])
    for name, frame in (("train", train), ("validation", validation), ("test", test)):
        frame.to_parquet(tmp_path / f"{name}.parquet", index=False)
    pd.DataFrame({"parent_asin": ["P1", "P2", "P3", "P4", "P5"]}).to_csv(
        tmp_path / "candidates.csv", index=False)
    return tmp_path


def test_import_model_with_params():
    model = runner.import_model("src.models.baselines:RandomRecommender", {"seed": 7})
    assert isinstance(model, RandomRecommender)
    assert model.seed == 7


def test_import_model_rejects_bad_spec():
    with pytest.raises(ValueError):
        runner.import_model("src.models.baselines.RandomRecommender")


def test_protocol_data_policies(splits_dir):
    validation = runner.load_protocol_data(splits_dir, "validation")
    assert validation.seen_policy == "train"
    assert len(validation.seen) == 6
    test = runner.load_protocol_data(splits_dir, "test")
    assert test.seen_policy == "train + validation"
    assert len(test.seen) == 8


def test_run_evaluation_writes_outputs_and_one_table_row(splits_dir, tmp_path):
    data = runner.load_protocol_data(splits_dir, "validation")
    out_dir = tmp_path / "results" / "baselines"
    table = tmp_path / "results" / "validation_results.csv"

    # Popularity: u1 has seen P1, P2, P3 -> gets P4 (target) and P5; u2 gets P2 (target) and P3.
    row = runner.run_evaluation(PopularityRecommender(), "pop", data, out_dir,
                                k=2, table_path=table)
    assert row["hit_rate@2"] == 1.0
    assert (out_dir / "validation" / "pop" / "per_user.parquet").exists()
    assert json.loads((out_dir / "validation" / "pop" / "config.json").read_text())["seen_interactions"] == "train"

    # Paired comparison with itself: difference exactly zero, not "beating" the reference.
    reference = pd.read_parquet(out_dir / "validation" / "pop" / "per_user.parquet")
    row = runner.run_evaluation(PopularityRecommender(), "pop", data, out_dir, k=2,
                                reference=reference, table_path=table)
    assert row["hit_minus_popularity"] == 0.0
    assert row["hit_beats_popularity"] is False

    # Same run name twice -> still one row in the shared table.
    assert len(pd.read_csv(table)) == 1


def test_run_name_is_checked(splits_dir, tmp_path):
    data = runner.load_protocol_data(splits_dir, "validation")
    with pytest.raises(ValueError):
        runner.run_evaluation(PopularityRecommender(), "bad name/..", data, tmp_path, k=2)


def test_item_features_align_by_parent_asin(tmp_path):
    matrix = sparse.csr_matrix(np.array([[1.0, 0.0], [0.0, 2.0], [3.0, 3.0]]))
    sparse.save_npz(tmp_path / "product_features_matrix.npz", matrix)
    pd.Series(["A", "B", "C"], name="parent_asin").to_csv(tmp_path / "product_feature_rows.csv", index=False)
    (tmp_path / "product_encoding.json").write_text(json.dumps({"feature_names": ["f1", "f2"]}))

    features = runner.load_item_features(encoding_dir=tmp_path)
    rows = features.rows_for(["C", "A"])
    assert rows.tolist() == [2, 0]
    assert features.matrix[rows].toarray().tolist() == [[3.0, 3.0], [1.0, 0.0]]
    with pytest.raises(KeyError):
        features.rows_for(["Z"])


def test_no_features_returns_none():
    assert runner.load_item_features() is None
