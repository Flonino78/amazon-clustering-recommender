"""Candidate catalogue: the products every model is allowed to recommend.

Owner: Raphaël.

README contract: "Stable ordered product IDs, identical for all models;
recorded eligibility policy." Every model ranks this complete catalogue.

Outputs:
    <splits>/candidates.csv            one column parent_asin, fixed order
    <splits>/candidates_policy.json    eligibility rule and coverage counts

Run from the repository root:
    python -m src.data.candidates --splits <directory containing the parquet files>
"""

import argparse
import json
from pathlib import Path

import pandas as pd


ELIGIBILITY_POLICY = "products with at least one training interaction"


def build_candidate_catalogue(train: pd.DataFrame) -> pd.Index:
    """Sorted, unique parent_asin values of the training interactions.

    The catalogue is included in Florentin's product matrix rows (metadata
    products plus training products). Models must align by parent_asin, not
    by row position.
    """
    product_ids = train["parent_asin"].dropna().astype("string").unique()
    return pd.Index(sorted(product_ids), name="parent_asin", dtype="string")


def target_coverage_report(catalogue: pd.Index, validation: pd.DataFrame,
                           test: pd.DataFrame) -> dict:
    """Count targets outside the catalogue. They stay in the evaluation as misses."""
    report = {"catalogue_size": int(len(catalogue))}
    for name, frame in (("validation", validation), ("test", test)):
        outside = ~frame["parent_asin"].isin(catalogue)
        report[name] = {
            "targets": int(len(frame)),
            "outside_catalogue": int(outside.sum()),
            "outside_pct": round(100 * float(outside.mean()), 4) if len(frame) else 0.0,
        }
    return report


def save_candidates(catalogue: pd.Index, report: dict, out_dir: Path) -> None:
    """Write candidates.csv and candidates_policy.json."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    catalogue.to_frame(index=False).to_csv(out_dir / "candidates.csv", index=False)
    policy = {"eligibility_policy": ELIGIBILITY_POLICY, "order": "sorted parent_asin", **report}
    (out_dir / "candidates_policy.json").write_text(
        json.dumps(policy, indent=2) + "\n", encoding="utf-8"
    )


def load_candidates(path: Path) -> pd.Index:
    """Read candidates.csv back, keeping the saved order (used by every model)."""
    frame = pd.read_csv(path, dtype={"parent_asin": "string"},
                        keep_default_na=False, na_values=[""])
    return pd.Index(frame["parent_asin"], name="parent_asin", dtype="string")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the shared candidate catalogue.")
    parser.add_argument("--splits", required=True, type=Path,
                        help="Directory containing train/validation/test parquet files")
    args = parser.parse_args()

    frames = {
        name: pd.read_parquet(args.splits / f"{name}.parquet", columns=["parent_asin"])
        for name in ("train", "validation", "test")
    }
    catalogue = build_candidate_catalogue(frames["train"])
    report = target_coverage_report(catalogue, frames["validation"], frames["test"])
    save_candidates(catalogue, report, args.splits)

    print(f"Candidates: {len(catalogue):,} ({ELIGIBILITY_POLICY})")
    for name in ("validation", "test"):
        print(f"{name}: {report[name]['outside_catalogue']:,} targets outside the catalogue "
              f"({report[name]['outside_pct']} %)")


if __name__ == "__main__":
    main()