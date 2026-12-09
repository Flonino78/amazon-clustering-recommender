"""Verify the product metadata file: provenance, record count and coverage.

Owner: Raphaël.

Why:
    The specification reports 137,269 metadata records for Video_Games, but
    the README marks this count as "not verified yet". This module counts the
    records independently of Florentin's product table, computes the file
    size and SHA-256 for the provenance table, and measures how many products
    of the 5-core interactions have metadata.

Output:
    <out> JSON report (aggregate counts only, no user IDs).

Run from the repository root:
    python -m src.data.metadata_check \
        --meta data/raw/meta_Video_Games.jsonl.gz \
        --splits data/processed/Video_Games \
        --out data/processed/Video_Games/metadata_check.json
"""

import argparse
import gzip
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from .splits import SPLIT_NAMES


EXPECTED_METADATA_RECORDS = 137_269
CHUNK_SIZE = 1 << 20


def file_fingerprint(path: Path) -> dict:
    """Size in bytes and uppercase SHA-256 of the file as stored on disk."""
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(CHUNK_SIZE), b""):
            digest.update(chunk)
    return {"size_bytes": Path(path).stat().st_size, "sha256": digest.hexdigest().upper()}


def count_metadata(path: Path) -> tuple:
    """Count records in a .jsonl.gz file and return (report, set of parent_asin)."""
    counts = {"records_read": 0, "empty_lines": 0, "invalid_json": 0,
              "missing_parent_asin": 0, "duplicate_parent_asin": 0}
    ids = set()
    with gzip.open(path, "rt", encoding="utf-8") as metadata:
        for line in metadata:
            if not line.strip():
                counts["empty_lines"] += 1
                continue
            counts["records_read"] += 1
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                counts["invalid_json"] += 1
                continue
            asin = record.get("parent_asin") if isinstance(record, dict) else None
            if not isinstance(asin, str) or not asin.strip():
                counts["missing_parent_asin"] += 1
                continue
            asin = asin.strip()
            if asin in ids:
                counts["duplicate_parent_asin"] += 1
            ids.add(asin)
    counts["distinct_parent_asin"] = len(ids)
    counts["matches_specification"] = counts["records_read"] == EXPECTED_METADATA_RECORDS
    return counts, ids


def coverage(ids: set, splits_dir: Path) -> dict:
    """Share of interaction products (all splits, and train only) found in the metadata."""
    frames = {name: pd.read_parquet(Path(splits_dir) / f"{name}.parquet", columns=["parent_asin"])
              for name in SPLIT_NAMES}
    all_products = set(pd.concat(frames.values())["parent_asin"])
    train_products = set(frames["train"]["parent_asin"])
    report = {}
    for label, products in (("all_interaction_products", all_products),
                            ("train_products", train_products)):
        found = len(products & ids)
        report[label] = {
            "products": len(products),
            "with_metadata": found,
            "without_metadata": len(products) - found,
            "share_with_metadata": round(found / len(products), 6) if products else None,
        }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Check the product metadata file.")
    parser.add_argument("--meta", required=True, type=Path, help="meta_<category>.jsonl.gz")
    parser.add_argument("--splits", type=Path, help="Directory with the local parquet splits (optional)")
    parser.add_argument("--out", required=True, type=Path, help="JSON report path")
    args = parser.parse_args()

    counts, ids = count_metadata(args.meta)
    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source_file": args.meta.name,
        "file": file_fingerprint(args.meta),
        "expected_records_from_specification": EXPECTED_METADATA_RECORDS,
        "records": counts,
    }
    if args.splits:
        report["coverage"] = coverage(ids, args.splits)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(f"File: {report['file']['size_bytes']:,} bytes, SHA-256 {report['file']['sha256']}")
    print(f"Records read: {counts['records_read']:,} "
          f"(specification: {EXPECTED_METADATA_RECORDS:,}, match: {counts['matches_specification']})")
    print(f"Distinct parent_asin: {counts['distinct_parent_asin']:,} | "
          f"duplicates {counts['duplicate_parent_asin']:,} | invalid JSON {counts['invalid_json']:,}")
    for label, values in report.get("coverage", {}).items():
        print(f"{label}: {values['with_metadata']:,} / {values['products']:,} with metadata")
    print(f"Report: {args.out}")


if __name__ == "__main__":
    main()
