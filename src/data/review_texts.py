"""Extract the review text of every train and validation interaction.

Owner: Raphaël.

Why:
    BLaIR V2 builds user profiles from what users wrote. Our splits only hold
    (user_id, parent_asin, rating, timestamp). This module reads the full
    review file of the category and keeps the text of the reviews that match
    an interaction of our train or validation split.

    - train reviews build the profiles when evaluating on validation;
    - validation reviews are only needed later, for the final test run
      (test-time history = train + validation). They are NEVER used when
      evaluating on validation: the models only read reviews of the pairs in
      seen_interactions, and on validation seen_interactions = train.
    - test reviews are never extracted.

Matching:
    By (user_id, parent_asin), which is unique in our splits. The timestamp of
    the review file is compared with ours and mismatches are counted. If the
    source has several reviews for one pair, the one with our timestamp wins.

Text:
    review title + ". " + review body, HTML tags removed, spaces collapsed.

Outputs (ignored by Git, contain user IDs and text: never commit):
    <out>/review_texts.parquet   user_id, parent_asin, split, text
    <out>/review_texts_report.json   counts, field names, optional token lengths

Run from the repository root:
    python -m src.data.review_texts \
        --reviews data/raw/Video_Games.jsonl.gz \
        --splits data/processed/Video_Games \
        --out data/processed/Video_Games \
        --token-stats
"""

import argparse
import gzip
import json
import re
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


SPLITS = ("train", "validation")
TIMESTAMP_FIELDS = ("timestamp", "sort_timestamp")
TOKENIZER = "hyp1231/blair-roberta-base"
TAG = re.compile(r"<[^>]+>")
SPACES = re.compile(r"\s+")


def clean_text(title, body) -> str:
    """Join review title and body, remove HTML tags and collapse whitespace."""
    parts = []
    for value in (title, body):
        if isinstance(value, str):
            value = SPACES.sub(" ", TAG.sub(" ", value)).strip()
            if value:
                parts.append(value)
    return ". ".join(parts)


def to_milliseconds(timestamps: pd.Series) -> np.ndarray:
    """UTC datetimes of our splits -> integer milliseconds, as in the raw files."""
    return ((timestamps - pd.Timestamp(0, tz="UTC")) // pd.Timedelta(milliseconds=1)).to_numpy()


def wanted_pairs(splits_dir: Path) -> dict:
    """{(user_id, parent_asin): (split, timestamp_ms)} for train and validation."""
    wanted = {}
    for split in SPLITS:
        frame = pd.read_parquet(Path(splits_dir) / f"{split}.parquet",
                                columns=["user_id", "parent_asin", "timestamp"])
        for user, item, ms in zip(frame["user_id"], frame["parent_asin"],
                                  to_milliseconds(frame["timestamp"])):
            wanted[(str(user), str(item))] = (split, int(ms))
    return wanted


def extract(reviews_path: Path, wanted: dict) -> tuple:
    """Stream the review file and keep the text of the wanted pairs.

    Returns (DataFrame user_id/parent_asin/split/text, report dict).
    """
    found = {}            # key -> (timestamp_matches, text)
    counts = {"lines_read": 0, "invalid_json": 0, "duplicate_source_reviews": 0}
    first_fields = None
    timestamp_field = None

    with gzip.open(reviews_path, "rt", encoding="utf-8") as reviews:
        for line in reviews:
            if not line.strip():
                continue
            counts["lines_read"] += 1
            if counts["lines_read"] % 1_000_000 == 0:
                print(f"  read {counts['lines_read']:,} lines, matched {len(found):,}")
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                counts["invalid_json"] += 1
                continue
            if first_fields is None:
                first_fields = sorted(record)
                timestamp_field = next((f for f in TIMESTAMP_FIELDS if f in record), None)
            key = (str(record.get("user_id")), str(record.get("parent_asin")))
            if key not in wanted:
                continue
            ts = record.get(timestamp_field) if timestamp_field else None
            matches = ts is not None and int(ts) == wanted[key][1]
            text = clean_text(record.get("title"), record.get("text"))
            if key in found:
                counts["duplicate_source_reviews"] += 1
                if found[key][0] or not matches:
                    continue
            found[key] = (matches, text)

    rows = [(user, item, wanted[(user, item)][0], text)
            for (user, item), (_, text) in found.items()]
    texts = pd.DataFrame(rows, columns=["user_id", "parent_asin", "split", "text"])
    texts = texts.astype("string").sort_values(["split", "user_id", "parent_asin"],
                                                ignore_index=True)

    per_split = {}
    for split in SPLITS:
        expected = sum(1 for value in wanted.values() if value[0] == split)
        matched = int((texts["split"] == split).sum())
        per_split[split] = {"interactions": expected, "with_text": matched,
                            "missing": expected - matched}
    report = {
        **counts,
        "source_fields": first_fields,
        "timestamp_field": timestamp_field,
        "per_split": per_split,
        "timestamp_mismatches": int(sum(1 for matches, _ in found.values() if not matches)),
        "empty_texts": int((texts["text"] == "").sum()),
    }
    return texts, report


def token_lengths(texts: pd.Series, tokenizer_name: str = TOKENIZER) -> dict:
    """Distribution of BLaIR token counts (tokenizer only, no model) to choose max_length."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
    lengths = []
    values = texts.tolist()
    for start in range(0, len(values), 10_000):
        encoded = tokenizer(values[start:start + 10_000], add_special_tokens=True,
                            truncation=False)["input_ids"]
        lengths.extend(len(ids) for ids in encoded)
    lengths = np.asarray(lengths)
    return {
        "percentiles": {str(q): int(np.percentile(lengths, q)) for q in (50, 75, 90, 95, 99)},
        "share_above": {str(limit): round(float((lengths > limit).mean()), 4)
                        for limit in (128, 256, 512)},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract review texts of train and validation pairs.")
    parser.add_argument("--reviews", required=True, type=Path, help="<category>.jsonl.gz (full reviews)")
    parser.add_argument("--splits", required=True, type=Path, help="Directory with the parquet splits")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--token-stats", action="store_true",
                        help="Also measure BLaIR token lengths (needs transformers)")
    args = parser.parse_args()

    wanted = wanted_pairs(args.splits)
    print(f"Pairs to find: {len(wanted):,}")
    texts, report = extract(args.reviews, wanted)
    if args.token_stats:
        print("Measuring token lengths...")
        report["token_lengths"] = token_lengths(texts["text"])
    report = {"created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "source_file": args.reviews.name, **report}

    args.out.mkdir(parents=True, exist_ok=True)
    texts.to_parquet(args.out / "review_texts.parquet", index=False)
    (args.out / "review_texts_report.json").write_text(json.dumps(report, indent=2) + "\n",
                                                        encoding="utf-8")

    print(f"Source fields: {report['source_fields']} (timestamp field: {report['timestamp_field']})")
    for split, values in report["per_split"].items():
        print(f"{split:<10} {values['with_text']:,} / {values['interactions']:,} with text "
              f"({values['missing']:,} missing)")
    print(f"Timestamp mismatches: {report['timestamp_mismatches']:,} | "
          f"empty texts: {report['empty_texts']:,} | duplicates in source: "
          f"{report['duplicate_source_reviews']:,}")
    if "token_lengths" in report:
        print(f"Token lengths: {report['token_lengths']}")
    print(f"Saved: {args.out / 'review_texts.parquet'}")


if __name__ == "__main__":
    main()
