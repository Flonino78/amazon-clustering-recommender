# Minimal Video Games product table

Run from the repository root with Python 3.11 or newer.

```bash
python -m src.features.product_table \
  --meta data/raw/Video_Games/meta_Video_Games.jsonl.gz \
  --out data/processed/Video_Games
```

The CSV contains one row per metadata product, sorted by `parent_asin`. In
the event of a duplicate ID, the first record is kept. The catalogue includes
products outside the 5-core interactions. Left-join it to interactions to
preserve products without metadata. Missing values are empty CSV cells.

| Column | Source and rules |
|---|---|
| `parent_asin` | Metadata identifier, stored as a string |
| `platform` | Recognized category platform or deep Legacy Systems platform, then explicit Hardware Platform |
| `product_type` | Deepest mapped category such as game, accessory, console or DLC |
| `brand` | Explicit Brand field in details |
| `age_rating` | Rated field in details, including rating-pending labels when present |
| `price` | Finite positive numeric snapshot price. Missing, range or starting-price text is left empty |

The quality JSON counts records read, skipped records, rejected price or
details values, and missing values in the final table. Price is a metadata
snapshot. Popularity, ratings and sales-rank fields are absent. Train-fitted
encoding, price bands and interaction counts belong in subsequent preprocessing.
