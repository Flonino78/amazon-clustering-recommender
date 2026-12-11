"""Error analysis of the validation misses (popularity, product K-Means, customer K-Means).

Owner: Pierre-Louis. Validation only: the test split is not an option.

Each model recommends its top 100 (not only 10) to every validation user, so that a
miss at rank 11 can be told apart from a miss at rank 5,000. Then:
  * who is hit by which model (overlap table);
  * hit rate by segment: history length, popularity of the target, platform of the
    target compared with the user's history, product type;
  * every miss of the customer model gets one cause, by fixed rules (first rule that
    applies), and 100 random misses are saved for reading by hand.

Run from the repository root, after the splits, candidates, product table and encoding:
    python -m scripts.error_analysis --splits data/processed/Video_Games \
        --products data/processed/Video_Games/product_features.csv \
        --encoding data/processed/Video_Games/encoding

Outputs in --out (ignored by Git; the markdown holds aggregates only, no user ID):
    error_analysis.md, segments.csv, sample_100_misses.csv (anonymous rows)
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluation.runner import import_model, load_item_features, load_protocol_data
from src.models.customer_clusters import normalize_platform, platform_family

TOP = 100
RARE = 5          # target seen at most this many times in train
SHORT_HISTORY = 3  # user with at most this many train interactions


def target_ranks(model, data, features, top: int) -> pd.Series:
    """Rank of each user's target in the model's top list (NaN beyond top)."""
    model.fit(data.train, features)
    users = data.targets["user_id"].astype("string")
    recs = model.recommend(users, data.candidates, data.seen, k=top)
    target = data.targets.set_index(data.targets["user_id"].astype("string"))["parent_asin"].astype("string")
    recs = recs.assign(target=recs["user_id"].map(target))
    found = recs[recs["parent_asin"] == recs["target"]].set_index("user_id")["rank"]
    return found.reindex(target.index)


def attributes(data, features) -> pd.DataFrame:
    """One row per validation user: history and target descriptors (train only)."""
    products = features.products
    platform = products["platform"].map(normalize_platform)
    family = platform.map(platform_family)
    ptype = products["product_type"].fillna("unknown")

    train = data.train[["user_id", "parent_asin"]].astype("string")
    train = train.assign(family=train["parent_asin"].map(family).fillna("unknown"),
                         ptype=train["parent_asin"].map(ptype).fillna("unknown"))
    targets = data.targets[["user_id", "parent_asin"]].astype("string").set_index("user_id")
    counts = train["parent_asin"].value_counts()

    out = pd.DataFrame(index=targets.index)
    out["target"] = targets["parent_asin"]
    out["history"] = train.groupby("user_id").size().reindex(out.index).fillna(0).astype(int)
    out["target_count"] = out["target"].map(counts).fillna(0).astype(int)
    out["target_family"] = out["target"].map(family).fillna("unknown")
    out["target_type"] = out["target"].map(ptype).fillna("unknown")
    out["target_price"] = pd.to_numeric(out["target"].map(products["price"]), errors="coerce")

    for column, name in (("family", "family"), ("ptype", "type")):
        pairs = train[["user_id", column]].drop_duplicates()
        known = pd.MultiIndex.from_frame(pairs)
        wanted = pd.MultiIndex.from_arrays([out.index, out[f"target_{name}"]])
        out[f"target_{name}_in_history"] = wanted.isin(known)
        main = train.groupby(["user_id", column]).size().unstack(fill_value=0).idxmax(axis=1)
        out[f"history_main_{name}"] = main.reindex(out.index)
    return out


def cause(row) -> str:
    """One cause per miss, first rule that applies (fixed order, see the report)."""
    if row["target_count"] <= RARE:
        return "1 rare target (<= 5 train interactions)"
    if row["target_family"] not in ("unknown", "other") and not row["target_family_in_history"]:
        return "2 target on a platform family absent from the history"
    if row["rank"] <= TOP:
        return f"3 near miss (rank 11-{TOP})"
    if row["history"] <= SHORT_HISTORY:
        return f"4 short history (<= {SHORT_HISTORY} interactions)"
    return "5 other (taste not captured)"


def pct(x) -> str:
    return f"{100 * x:.2f}%"


def segment_table(frame: pd.DataFrame, by: str, models: list) -> pd.DataFrame:
    grouped = frame.groupby(by, observed=True)
    table = pd.DataFrame({"users": grouped.size()})
    for name in models:
        table[f"hit_{name}"] = grouped[f"hit_{name}"].mean()
    return table


def main() -> None:
    parser = argparse.ArgumentParser(description="Error analysis on validation.")
    parser.add_argument("--splits", required=True, type=Path)
    parser.add_argument("--products", required=True, type=Path)
    parser.add_argument("--encoding", required=True, type=Path)
    parser.add_argument("--out", type=Path, default=Path("results/customer_clusters/error_analysis"))
    parser.add_argument("--customer-params", default='{"n_clusters": 50, "platform_mode": "detailed", "seed": 42}')
    parser.add_argument("--product-params-file", type=Path, default=Path("configs/product_clusters/product_kmeans_k20.json"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    data = load_protocol_data(args.splits, "validation")
    features = load_item_features(encoding_dir=args.encoding, products_csv=args.products)
    models = {
        "popularity": import_model("src.models.baselines:PopularityRecommender"),
        "product_k20": import_model("src.models.product_clusters:ProductClusterRecommender",
                                    json.loads(args.product_params_file.read_text(encoding="utf-8"))),
        "customer": import_model("src.models.customer_clusters:CustomerClusterRecommender",
                                 json.loads(args.customer_params)),
    }

    frame = attributes(data, features)
    for name, model in models.items():
        print(f"{name}: recommending top {TOP} ...", flush=True)
        frame[f"rank_{name}"] = target_ranks(model, data, features, TOP)
        frame[f"hit_{name}"] = (frame[f"rank_{name}"] <= 10).astype(float)
    customer = models["customer"]
    frame["cluster"] = frame.index.map(customer.labels_)
    names = list(models)

    lines = ["# Error analysis, validation split", "",
             f"{len(frame):,} target users. Models recommend their top {TOP}; HitRate@10 below. "
             "Aggregates only (no user ID). Causes are fixed rules, not hand labels.", ""]

    # 1. Overall and overlap ------------------------------------------------------
    lines += ["## 1. Overall", "", "| Model | HitRate@10 | In top 100 | Never in top 100 |", "|---|---:|---:|---:|"]
    for n in names:
        r = frame[f"rank_{n}"]
        lines.append(f"| {n} | {pct(frame[f'hit_{n}'].mean())} | {pct(r.notna().mean())} | {pct(r.isna().mean())} |")
    lines += ["", "Customer K-Means against popularity (same users):", "",
              "| | Hit by popularity | Missed by popularity |", "|---|---:|---:|"]
    both = ((frame.hit_customer == 1) & (frame.hit_popularity == 1)).sum()
    only_c = ((frame.hit_customer == 1) & (frame.hit_popularity == 0)).sum()
    only_p = ((frame.hit_customer == 0) & (frame.hit_popularity == 1)).sum()
    none = ((frame.hit_customer == 0) & (frame.hit_popularity == 0)).sum()
    lines += [f"| Hit by customer | {both:,} | {only_c:,} |", f"| Missed by customer | {only_p:,} | {none:,} |", ""]
    only_prod = ((frame.hit_customer == 0) & (frame.hit_product_k20 == 1)).sum()
    lines += [f"Customer model misses that the product K-Means (20 clusters) hits: {only_prod:,}. "
              f"Misses of all three models: {int(((frame[[f'hit_{n}' for n in names]] == 0).all(axis=1)).sum()):,}.", ""]

    # 2. Segments -----------------------------------------------------------------
    frame["history_bucket"] = pd.cut(frame["history"], [0, 3, 5, 10, 30, 10**9],
                                     labels=["<=3", "4-5", "6-10", "11-30", ">30"])
    frame["target_popularity"] = pd.cut(frame["target_count"], [-1, 5, 30, 200, 10**9],
                                        labels=["<=5", "6-30", "31-200", ">200"])
    frame["target_family_in_history_label"] = np.where(
        frame["target_family"].isin(["unknown", "other"]), "unknown/other",
        np.where(frame["target_family_in_history"], "family seen before", "new family"))
    segments = []
    lines += ["## 2. HitRate@10 by segment", ""]
    for by, title in (("history_bucket", "History length (train interactions)"),
                      ("target_popularity", "Train popularity of the target"),
                      ("target_family_in_history_label", "Platform family of the target vs. history"),
                      ("target_type", "Product type of the target")):
        table = segment_table(frame, by, names)
        segments.append(table.reset_index().rename(columns={by: "segment"}).assign(variable=by))
        lines += [f"**{title}**", "", "| Segment | Users | " + " | ".join(names) + " |",
                  "|---|---:|" + "---:|" * len(names)]
        for key, row in table.iterrows():
            lines.append(f"| {key} | {int(row['users']):,} | " + " | ".join(pct(row[f'hit_{n}']) for n in names) + " |")
        lines.append("")

    # 3. Clusters -----------------------------------------------------------------
    clusters = frame.groupby("cluster").agg(users=("hit_customer", "size"), hit=("hit_customer", "mean"),
                                            history=("history", "median"))
    big = clusters[clusters["users"] >= 500].sort_values("hit")
    lines += ["## 3. Customer clusters (50, detailed)", "",
              f"Cluster sizes: median {int(clusters['users'].median()):,}, "
              f"smallest {int(clusters['users'].min()):,}, largest {int(clusters['users'].max()):,}. "
              f"HitRate@10 by cluster (clusters with >= 500 users): worst {pct(big['hit'].iloc[0])}, "
              f"median {pct(big['hit'].median())}, best {pct(big['hit'].iloc[-1])}.", ""]

    # 4. Causes of the customer misses --------------------------------------------
    misses = frame[frame["hit_customer"] == 0].copy()
    misses["rank"] = misses["rank_customer"].fillna(TOP + 1)
    misses["cause"] = misses.apply(cause, axis=1)
    sample = misses.sample(100, random_state=args.seed)
    lines += ["## 4. Causes of the customer model misses", "",
              f"{len(misses):,} misses. Rules, first that applies: (1) target with at most {RARE} train "
              "interactions; (2) target on a known platform family absent from the user's history; "
              f"(3) target ranked 11-{TOP}; (4) history of at most {SHORT_HISTORY} interactions; (5) other.", "",
              "| Cause | All misses | Share | Random sample of 100 |", "|---|---:|---:|---:|"]
    all_c, samp_c = misses["cause"].value_counts().sort_index(), sample["cause"].value_counts()
    for key, value in all_c.items():
        lines.append(f"| {key} | {value:,} | {pct(value / len(misses))} | {int(samp_c.get(key, 0))} |")
    lines += ["", "Conditions seen on their own (not exclusive), all misses:", "",
              f"- target with at most {RARE} train interactions: {pct((misses['target_count'] <= RARE).mean())}",
              f"- target product type absent from the history: {pct((~misses['target_type_in_history']).mean())}",
              f"- target in the top {TOP} but not the top 10: {pct((misses['rank_customer'] <= TOP).mean())}",
              f"- target never in the top {TOP}: {pct(misses['rank_customer'].isna().mean())}", ""]

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "error_analysis.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    pd.concat(segments).to_csv(args.out / "segments.csv", index=False)
    keep = ["history", "history_main_family", "history_main_type", "target", "target_family", "target_type",
            "target_price", "target_count", "rank_customer", "rank_popularity", "rank_product_k20", "cluster", "cause"]
    sample[keep].reset_index(drop=True).rename_axis("sample_id").to_csv(args.out / "sample_100_misses.csv")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
