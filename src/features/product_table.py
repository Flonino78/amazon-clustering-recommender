"""Build the unencoded Video Games product catalogue from Amazon metadata."""

import argparse
import csv
import gzip
import json
import math
import re
from collections import Counter
from pathlib import Path


COLUMNS = ("parent_asin", "platform", "product_type", "brand", "age_rating", "price")
CATALOGUE_COLUMNS = (*COLUMNS, "title")
CURRENT_PLATFORMS = {
    "PC", "Mac", "Nintendo Switch", "PlayStation 4", "PlayStation 5",
    "Xbox One", "Xbox Series X & S",
}
PRODUCT_TYPES = {
    "accessories": "accessory",
    "consoles": "console",
    "standalone hardware": "console",
    "games": "game",
    "downloadable content": "dlc",
    "interactive gaming figures": "gaming_figure",
    "virtual reality": "virtual_reality",
    "video games accessories": "accessory",
}


def clean_text(value):
    if isinstance(value, str):
        return " ".join(value.split()) or None
    return None


def clean_price(value):
    if isinstance(value, bool):
        return None
    if isinstance(value, str):
        value = value.strip()
        if not re.fullmatch(r"\d+(?:\.\d+)?", value):
            return None
    if isinstance(value, (int, float, str)):
        price = float(value)
        if math.isfinite(price) and price > 0:
            return price
    return None


def category_platform(categories):
    if len(categories) >= 4 and categories[1] == "Legacy Systems":
        legacy_path = categories[3:5]
        if legacy_path[0] == "Game Boy Systems" and len(legacy_path) == 2:
            return legacy_path[1]
        if legacy_path[0].casefold() not in PRODUCT_TYPES:
            return legacy_path[0]
    if len(categories) >= 2 and categories[1] in CURRENT_PLATFORMS:
        return categories[1]
    return None


def build_table(source):
    products = {}
    counters = Counter(records_read=0, invalid_json=0, invalid_record=0,
                       missing_parent_asin=0, duplicate_parent_asin=0,
                       invalid_details=0, invalid_price=0)
    with gzip.open(source, "rt", encoding="utf-8") as metadata:
        for line in metadata:
            counters["records_read"] += 1
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                counters["invalid_json"] += 1
                continue
            if not isinstance(record, dict):
                counters["invalid_record"] += 1
                continue
            asin = clean_text(record.get("parent_asin"))
            if asin is None:
                counters["missing_parent_asin"] += 1
                continue
            if asin in products:
                counters["duplicate_parent_asin"] += 1
                continue

            details = record.get("details")
            if not isinstance(details, dict):
                counters["invalid_details"] += details is not None
                details = {}
            path = record.get("categories")
            categories = [name for entry in path if (name := clean_text(entry))] if isinstance(path, list) else []
            product_type = next(
                (PRODUCT_TYPES[name.casefold()] for name in reversed(categories)
                 if name.casefold() in PRODUCT_TYPES),
                None,
            )
            price = clean_price(record.get("price"))
            counters["invalid_price"] += price is None and record.get("price") is not None
            products[asin] = {
                "parent_asin": asin,
                "title": clean_text(record.get("title")),
                "platform": category_platform(categories) or clean_text(details.get("Hardware Platform")),
                "product_type": product_type,
                "brand": clean_text(details.get("Brand")),
                "age_rating": clean_text(details.get("Rated")),
                "price": price,
            }

    if not products:
        raise ValueError(f"No usable product IDs in {source}")
    rows = [products[asin] for asin in sorted(products)]
    missing = {column: sum(row[column] is None for row in rows) for column in CATALOGUE_COLUMNS[1:]}
    return rows, {**counters, "products": len(rows), "missing": missing}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--meta", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="Output directory")
    args = parser.parse_args()

    rows, quality = build_table(args.meta)
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "product_features.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=CATALOGUE_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    (args.out / "product_features_quality.json").write_text(
        json.dumps(quality, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
