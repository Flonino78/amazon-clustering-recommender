"""Encode training product titles with BLaIR, once, and save the vectors.

Owner: Raphaël (file placed in src/features/ with Florentin's agreement).

Why:
    The BLaIR extension must be compared with Florentin's title TF-IDF on the
    same text and the same products. This script reads exactly the same input
    as TitleTfidfRecommender (the "title" column of product_features.csv, for
    the products of the training split) and replaces TF-IDF vectors with BLaIR
    vectors. BLaIR is frozen: no training, no fine-tuning.

Choices kept identical to the TF-IDF model:
    - products: every distinct parent_asin of the training interactions;
    - text: the raw title; a missing title becomes an empty text;
    - an empty title gets a zero vector (TF-IDF also gives a zero vector),
      so it is never similar to anything;
    - every non-empty vector is L2-normalized (TfidfVectorizer default).

BLaIR choices (write them in the report):
    - model: hyp1231/blair-roberta-base (MIT, fine-tuned from roberta-base);
    - pooling: first token ([CLS] / <s>), as in the model card usage example.
      Check the model card before the final run and update POOLING if needed;
    - titles are truncated to --max-length tokens (the count is reported).

Outputs (in --out, ignored by Git):
    embeddings.npy   float32 array, one row per product, in item_ids.csv order
    item_ids.csv     one column parent_asin
    config.json      model, revision, pooling, counts, library versions

Requirements (not in requirements.txt yet, coordinate with Florentin):
    pip install torch transformers
The first run downloads the weights (about 500 MB) into the Hugging Face cache.

Run from the repository root:
    python -m src.features.blair_embeddings \
        --products data/processed/Video_Games/product_features.csv \
        --train data/processed/Video_Games/train.parquet \
        --out data/processed/Video_Games/blair_titles
"""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


MODEL_NAME = "hyp1231/blair-roberta-base"
POOLING = "first_token"
TEXT_FIELD = "title"


def training_titles(products_csv: Path, train_parquet: Path) -> pd.Series:
    """Titles of the distinct training products, sorted by parent_asin.

    Same text as TitleTfidfRecommender: products.title for the training IDs,
    missing values replaced by "".
    """
    products = pd.read_csv(products_csv, dtype="string", keep_default_na=False, na_values=[""])
    if TEXT_FIELD not in products.columns:
        raise ValueError("The product table has no title column: regenerate it with "
                         "src.features.product_table.")
    products = products.set_index("parent_asin")
    if not products.index.is_unique:
        raise ValueError("Product table contains duplicate parent_asin values")
    train_ids = pd.read_parquet(train_parquet, columns=["parent_asin"])["parent_asin"]
    ids = pd.Index(train_ids.astype("string").unique()).sort_values()
    titles = products[TEXT_FIELD].reindex(ids).fillna("").astype(str).str.strip()
    titles.index.name = "parent_asin"
    return titles


def l2_normalize(vectors: np.ndarray) -> np.ndarray:
    """Normalize each non-zero row to unit length; zero rows stay zero."""
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return np.divide(vectors, norms, out=np.zeros_like(vectors), where=norms > 0)


def encode(texts: list, model_name: str = MODEL_NAME, batch_size: int = 64,
           max_length: int = 64, device: str = "cpu") -> tuple:
    """Return (vectors, report). Empty texts get a zero vector without calling the model."""
    import torch
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(device)
    model.eval()

    dimension = model.config.hidden_size
    vectors = np.zeros((len(texts), dimension), dtype=np.float32)
    non_empty = [i for i, text in enumerate(texts) if text]
    truncated = 0

    with torch.no_grad():
        for start in range(0, len(non_empty), batch_size):
            batch_index = non_empty[start:start + batch_size]
            batch_texts = [texts[i] for i in batch_index]
            full_lengths = [len(ids) for ids in tokenizer(batch_texts)["input_ids"]]
            truncated += sum(length > max_length for length in full_lengths)
            inputs = tokenizer(batch_texts, padding=True, truncation=True,
                               max_length=max_length, return_tensors="pt").to(device)
            output = model(**inputs, return_dict=True).last_hidden_state[:, 0]
            vectors[batch_index] = output.float().cpu().numpy()
            done = min(start + batch_size, len(non_empty))
            if done % (batch_size * 50) < batch_size or done == len(non_empty):
                print(f"  encoded {done:,} / {len(non_empty):,}")

    report = {
        "model": model_name,
        "revision": getattr(model.config, "_commit_hash", None),
        "dimension": dimension,
        "pooling": POOLING,
        "max_length": max_length,
        "truncated_titles": int(truncated),
        "torch_version": torch.__version__,
        "transformers_version": __import__("transformers").__version__,
        "device": device,
    }
    return l2_normalize(vectors), report


def save(out_dir: Path, ids: pd.Index, vectors: np.ndarray, config: dict) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "embeddings.npy", vectors)
    pd.Series(ids, name="parent_asin").to_csv(out_dir / "item_ids.csv", index=False)
    (out_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Encode training product titles with BLaIR.")
    parser.add_argument("--products", required=True, type=Path, help="product_features.csv with titles")
    parser.add_argument("--train", required=True, type=Path, help="train.parquet")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--model", default=MODEL_NAME)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-length", type=int, default=64)
    parser.add_argument("--device", default="cpu", help="cpu or cuda")
    args = parser.parse_args()

    titles = training_titles(args.products, args.train)
    print(f"Training products: {len(titles):,} | empty titles: {int((titles == '').sum()):,}")
    vectors, report = encode(titles.tolist(), args.model, args.batch_size,
                             args.max_length, args.device)
    config = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "products_file": args.products.name,
        "train_file": args.train.name,
        "text_field": TEXT_FIELD,
        "items": int(len(titles)),
        "empty_titles_zero_vector": int((titles == "").sum()),
        "normalized": "l2",
        **report,
    }
    save(args.out, titles.index, vectors, config)
    print(f"Saved {vectors.shape[0]:,} x {vectors.shape[1]} vectors to {args.out} "
          f"({config['truncated_titles']:,} titles truncated at {args.max_length} tokens)")


if __name__ == "__main__":
    main()
