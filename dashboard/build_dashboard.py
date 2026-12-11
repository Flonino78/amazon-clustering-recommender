"""Build C'lazon, the interactive recommendation dashboard, from the frozen models.

Owners: Florentin (dashboard design), simulation export added with Raphaël.

Why this script:
    The first version of Clazon.html always showed the popularity top 10, whatever
    model was selected. The page must instead take a history of 4 to 10 products and
    return the 10 products recommended by the selected model.

What it does (repository root, Python 3.11, same environment as the evaluator):
    1. loads train, the candidate catalogue and the product features with the shared
       loaders (src.evaluation.runner), exactly like scripts/evaluate_model.py;
    2. fits every frozen model that can run in a browser with the repository classes
       and its frozen configuration (configs/FROZEN_CONFIGS.md), on train only;
    3. exports the fitted state the page needs to recommend for any history:
       counts, product clusters, customer centroids and cluster rankings, item-kNN
       co-occurrences, title TF-IDF vectors. Only aggregates: no user history is written;
    4. reads validation and test metrics from results/*.csv and ranks the models by
       validation HitRate@10 (the only metric available for every model);
    5. calls the real model.recommend() on a few synthetic histories (random products,
       not real users) and stores the expected top 10. The button at the bottom of the
       page replays them in JavaScript to check that the page matches Python.

Usage:
    python dashboard/build_dashboard.py \
        --splits data/processed/Video_Games \
        --encoding data/processed/Video_Games/encoding \
        --products data/processed/Video_Games/product_features.csv

Output: dashboard/Clazon.html, one self-contained file to open in a browser.
Optional afterwards: python dashboard/preparer_photos.py (embeds the first photos).

Limits (also shown in the page):
    - large arrays (item-kNN links, title TF-IDF) are stored as base64 binary to keep
      the page small enough; item-kNN keeps every link of the fitted model by default
      (--knn-neighbors N keeps only the N strongest per product: lighter, approximate);
    - the review models (TF-IDF reviews, BLaIR reviews) need the text written by the
      user, and BLaIR titles needs 768-dimension vectors for 25,000 products: they are
      shown in the ranking with their metrics, but not simulated.
"""

import argparse
import base64
import json
import math
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.evaluation.runner import git_revision, load_item_features, load_protocol_data  # noqa: E402
from src.models.baselines import PopularityRecommender  # noqa: E402
from src.models.customer_clusters import FAMILIES, CustomerClusterRecommender  # noqa: E402
from src.models.hybrid import HybridRecommender  # noqa: E402
from src.models.item_knn import ItemTransitionRecommender  # noqa: E402
from src.models.product_clusters import ProductClusterRecommender  # noqa: E402
from src.models.title_tfidf import TitleTfidfRecommender  # noqa: E402


MIN_HISTORY, MAX_HISTORY, K = 4, 10, 10
CATALOG_PATTERN = re.compile(r'<script type="application/json" id="catalog">(.*?)</script>', re.S)


def load_config(name: str) -> dict:
    """name = "<family>/<run_name>.json", as listed in configs/registry.csv."""
    return json.loads((ROOT / "configs" / name).read_text(encoding="utf-8"))


# --------------------------------------------------------------------------
# Frozen models (configs/FROZEN_CONFIGS.md). Order does not matter: the page
# ranks them by validation HitRate@10.
# --------------------------------------------------------------------------

def frozen_models(with_tfidf: bool) -> list[dict]:
    knn = load_config("item_knn/item_knn_w5_a10_r05_undirected.json")
    hybrid = load_config("hybrid/hybrid_grid_best.json")
    product = load_config("product_clusters/product_kmeans_k20.json")
    tfidf = load_config("text_similarity/title_tfidf_ngram2.json")
    customer = load_config("customer_clusters/customer_kmeans_detailed_k50.json")
    weight = str(hybrid["weight"]).replace(".", ",")
    return [
        {"id": "item_knn_w5_a10_r05_undirected", "kind": "item_knn", "owner": "Raphaël",
         "family": "Filtrage collaboratif", "name": "Item-kNN sur transitions",
         "model": ItemTransitionRecommender(**knn), "params": knn,
         "desc": (f"« Les clients qui ont noté X ont aussi noté Y » : co-occurrences à moins de "
                  f"{knn['window']} avis d'écart dans l'historique d'un même client "
                  f"({'non orienté' if not knn['directed'] else 'orienté'}), normalisées par la "
                  f"popularité de X (alpha = {knn['alpha']}). Ton dernier produit compte le plus, "
                  f"chaque produit plus ancien est multiplié par {knn['recency_decay']}.")},
        {"id": "hybrid_grid_best", "kind": "hybrid", "owner": "Pierre-Louis",
         "family": "Clustering", "name": "Hybride clients + produits",
         "model": HybridRecommender(**hybrid), "params": hybrid,
         "desc": (f"Fusion des rangs : {weight} × top {hybrid['pool']} du K-Means clients "
                  f"({hybrid['n_clusters']} groupes, plateformes {hybrid['platform_mode']}) + le reste "
                  f"× top {hybrid['pool']} du K-Means produits ({hybrid['product_clusters']} groupes). "
                  "Popularité pour départager.")},
        {"id": "customer_kmeans_detailed_k50", "kind": "customer", "owner": "Pierre-Louis",
         "family": "Clustering", "name": "K-Means clients (k = 50)",
         "model": CustomerClusterRecommender(**customer), "params": customer,
         "desc": ("Ton profil = parts par plateforme détaillée et par type de produit, prix médian, "
                  "taille de l'historique. Il est rangé dans le groupe de clients le plus proche, "
                  "qui recommande ce qu'il a le plus noté.")},
        {"id": "product_kmeans_k20", "kind": "product", "owner": "Florentin",
         "family": "Clustering", "name": "K-Means produits (k = 20)",
         "model": ProductClusterRecommender(**product), "params": product,
         "desc": ("Produits groupés par plateforme, type, marque, prix et popularité ; "
                  "score = popularité × affinité de ton historique pour le groupe.")},
        {"id": "popularity", "kind": "popularity", "owner": "Raphaël",
         "family": "Référence", "name": "Popularité", "model": PopularityRecommender(),
         "desc": "Les produits les plus notés du train, sauf ceux de ton historique."},
        {"id": "title_tfidf_ngram2", "kind": "title_tfidf" if with_tfidf else None,
         "owner": "Florentin", "family": "Texte", "name": "TF-IDF des titres",
         "model": TitleTfidfRecommender(**tfidf) if with_tfidf else None, "params": tfidf,
         "why": "export TF-IDF désactivé (--without-tfidf)",
         "desc": ("Profil = moyenne des vecteurs TF-IDF (mots et paires de mots) des titres de "
                  "ton historique ; on recommande les titres les plus proches (cosinus).")},
        {"id": "blair_title", "kind": None, "owner": "Raphaël",
         "family": "Texte (extension)", "name": "BLaIR titres",
         "why": "il faudrait les vecteurs BLaIR (768 dimensions) des 25 000 titres, trop lourds pour la page",
         "desc": "Même modèle que le TF-IDF des titres avec des vecteurs BLaIR figés."},
        {"id": "tfidf_reviews", "kind": None, "owner": "Raphaël, Florentin",
         "family": "Texte (extension)", "name": "TF-IDF des reviews",
         "why": "il faut le texte des reviews écrites par l'utilisateur",
         "desc": "Profil = moyenne TF-IDF des reviews écrites par l'utilisateur ; produits = TF-IDF des titres."},
        {"id": "blair_reviews", "kind": None, "owner": "Raphaël",
         "family": "Texte (extension)", "name": "BLaIR reviews",
         "why": "il faut le texte des reviews écrites par l'utilisateur",
         "desc": "Même modèle avec des vecteurs BLaIR (reviews encodées sur GPU Kaggle)."},
        {"id": "random", "kind": "random", "owner": "Raphaël",
         "family": "Référence", "name": "Aléatoire",
         "desc": "10 produits non vus tirés au hasard (dans la page : tirage différent de celui de Python)."},
    ]


# --------------------------------------------------------------------------
# Metrics from the shared results tables
# --------------------------------------------------------------------------

METRIC_ALIASES = {"popularity": ("popularity", "popularity_check")}


def _number(value):
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    return float(value)


def read_metrics(results_dir: Path) -> dict:
    """{run name: {split: metrics}} from results/<split>_results.csv and the baseline summaries."""
    tables = {}
    for split in ("validation", "test"):
        rows = {}
        for path in (results_dir / "baselines" / f"{split}_summary.csv",
                     results_dir / f"{split}_results.csv"):     # the shared table wins
            if path.exists():
                for row in pd.read_csv(path).to_dict("records"):
                    rows[str(row["name"])] = row
        tables[split] = rows

    def pick(row):
        return {
            "hit": _number(row.get(f"hit_rate@{K}")),
            "ndcg": _number(row.get(f"ndcg@{K}")),
            "hit_low": _number(row.get("hit_ci95_lower")),
            "hit_high": _number(row.get("hit_ci95_upper")),
            "coverage": _number(row.get("catalogue_coverage")),
            "beats_popularity": _number(row.get("hit_beats_popularity")),
        }

    found = {}
    names = set(tables["validation"]) | set(tables["test"])
    for name in names | set(METRIC_ALIASES):
        for split, rows in tables.items():
            for alias in METRIC_ALIASES.get(name, (name,)):
                if alias in rows:
                    found.setdefault(name, {})[split] = pick(rows[alias])
                    break
    return found


# --------------------------------------------------------------------------
# Catalogue: one row per candidate, in popularity order (count desc, parent_asin)
# Row format kept from the first version (preparer_photos.py relies on it):
#     [parent_asin, title, platform, train count, image, [other images]]
# --------------------------------------------------------------------------

def read_previous_catalog(path: Path) -> dict:
    if not path.exists():
        return {}
    match = CATALOG_PATTERN.search(path.read_text(encoding="utf-8"))
    return {row[0]: row for row in json.loads(match[1])} if match else {}


def build_catalog(train, candidates, products, previous: dict) -> tuple[list, list]:
    counts = train["parent_asin"].astype("string").value_counts()
    ids = sorted(pd.Index(candidates).astype("string").unique(),
                 key=lambda item: (-int(counts.get(item, 0)), item))
    rows, reused = [], 0
    for item in ids:
        old = previous.get(item)
        if old is not None:
            reused += 1
            title, platform = old[1], old[2]
            image, others = (old[4] if len(old) > 4 else ""), (old[5] if len(old) > 5 else [])
        else:
            info = products.loc[item] if products is not None and item in products.index else None
            title = None if info is None or pd.isna(info.get("title")) else str(info["title"])
            platform = None if info is None or pd.isna(info.get("platform")) else str(info["platform"])
            image, others = "", []
        rows.append([item, title, platform, int(counts.get(item, 0)), image, others])
    print(f"Catalogue: {len(rows):,} products ({reused:,} with title/photos from the previous page)")
    return ids, rows


# --------------------------------------------------------------------------
# Exported state, one function per model kind. JavaScript mirrors each one.
# Positions always refer to the catalogue order above (= popularity tie-break).
# --------------------------------------------------------------------------

def pack(values, dtype: str) -> dict:
    """Little-endian binary array as base64, decoded with a typed array in the page."""
    array = np.ascontiguousarray(values, dtype=np.dtype(dtype).newbyteorder("<"))
    return {"dtype": dtype, "b64": base64.b64encode(array.tobytes()).decode("ascii")}


def smallest_uint(values) -> str:
    return "u2" if np.max(values, initial=0) < 2 ** 16 else "u4"


def export_item_knn(model: ItemTransitionRecommender, ids: list, counts: np.ndarray,
                    neighbors: int) -> dict:
    positions = model.ids_.get_indexer(pd.Index(ids, dtype="string"))
    if (positions < 0).any():
        raise ValueError("Some candidates are missing from the item-kNN products")
    similarity = model.similarity_[positions][:, positions].tocsr()
    similarity.sort_indices()
    total = similarity.nnz
    if neighbors > 0:                                        # optional lighter, approximate page
        indptr, kept_cols, kept_vals = [0], [], []
        for row in range(similarity.shape[0]):
            start, end = similarity.indptr[row], similarity.indptr[row + 1]
            cols, vals = similarity.indices[start:end], similarity.data[start:end]
            keep = np.sort(np.lexsort((cols, -vals))[:neighbors])   # strongest links
            kept_cols.append(cols[keep]); kept_vals.append(vals[keep])
            indptr.append(indptr[-1] + len(keep))
        indptr = np.asarray(indptr)
        indices = np.concatenate(kept_cols) if kept_cols else np.empty(0, np.int64)
        values = np.concatenate(kept_vals) if kept_vals else np.empty(0)
    else:
        indptr, indices, values = similarity.indptr, similarity.indices, similarity.data

    # S[X, Y] = C[X, Y] / (n_X ** alpha * n_Y ** (1 - alpha)). With distance_decay = 1,
    # C is a sum of 1 / d (d <= window), so C * lcm(1..window) is an integer: exact export.
    scale = math.lcm(*range(1, model.window + 1)) if model.distance_decay == 1.0 else None
    if scale is not None:
        rows = np.repeat(np.arange(len(indptr) - 1), np.diff(indptr))
        raw = values * counts[rows] ** model.alpha * counts[indices] ** (1.0 - model.alpha) * scale
        exact = np.rint(raw)
        if np.abs(raw - exact).max(initial=0.0) > 1e-6:
            raise ValueError("Unexpected non-integer co-occurrence count")
        data = pack(exact, smallest_uint(exact))
    else:
        data = pack(values, "f8")
    print(f"Item-kNN: {len(indices):,} links exported out of {total:,} in the fitted model"
          + (f" (at most {neighbors} per product)" if neighbors > 0 else " (all, exact)"))
    return {"indptr": pack(indptr, "i4"), "indices": pack(indices, smallest_uint(indices)),
            "data": data, "scale": scale, "alpha": model.alpha,
            "recency_decay": model.recency_decay, "neighbors": neighbors, "links": total}


def export_product_clusters(model: ProductClusterRecommender, ids: list) -> dict:
    cluster = [int(model.cluster_for_[item]) for item in ids]
    mass = [int(model.mass_.get(c, 0)) for c in range(model.n_clusters)]
    return {"cluster": cluster, "mass": mass, "total": int(model.total_),
            "prior": model.prior_strength}


def export_customer_clusters(model: CustomerClusterRecommender, ids: list, top: int) -> dict:
    profiler = model.profiler_
    index = pd.Index(ids, dtype="string")
    attributes = profiler.products_.reindex(index)        # products without metadata -> NaN

    platform = attributes["platform"]
    platform_levels = list(profiler.platforms_) + ["other", "unknown"]
    detailed = platform.where(platform.isna() | platform.isin(profiler.platforms_), "other").fillna("unknown")
    family = attributes["family"].fillna("unknown")
    type_levels = list(profiler.types_) + ["unknown"]
    product_type = attributes["product_type"].where(attributes["product_type"].isin(profiler.types_), "unknown")

    blocks = []
    if profiler.platform_mode in ("family", "both"):
        blocks += [f"family:{level}" for level in FAMILIES]
    if profiler.platform_mode in ("detailed", "both"):
        blocks += [f"platform:{level}" for level in platform_levels]
    blocks += [f"type:{level}" for level in type_levels] + ["price", "price_missing", "history"]
    if list(model.matrix_.columns) != blocks:
        raise ValueError(f"Unexpected customer profile columns: {list(model.matrix_.columns)}")

    # Cluster rankings with the model's own method (count, global popularity, parent_asin).
    position = {item: i for i, item in enumerate(ids)}
    popularity = model.popularity_.reindex(index, fill_value=0).to_numpy(np.float64)
    fallback = model._ranking(index, model.popularity_, popularity)
    rankings = {}
    for cluster, cluster_counts in model.cluster_counts_.groupby(level=0):
        rankings[int(cluster)] = model._ranking(index, cluster_counts.droplevel(0), popularity)
    ranking_items, ranking_scores = [], []
    for cluster in range(model.n_clusters):
        items, scores = rankings.get(cluster, fallback)
        ranking_items.append([position[item] for item in items[:top]])
        ranking_scores.append([float(s) for s in scores[:top]])

    def price(value):
        return None if pd.isna(value) else float(value)

    return {
        "mode": profiler.platform_mode,
        "families": list(FAMILIES), "platforms": platform_levels, "types": type_levels,
        "family": [FAMILIES.index(v) for v in family],
        "platform": [platform_levels.index(v) for v in detailed],
        "type": [type_levels.index(v) for v in product_type],
        "price": [price(v) for v in attributes["price"]],
        "price_fill": float(profiler.price_fill_),
        "price_bounds": [float(b) for b in profiler.price_bounds_],
        "history_bounds": [float(b) for b in profiler.history_bounds_],
        "numeric_weight": float(profiler.numeric_weight),
        "columns": blocks,
        "centers": model.kmeans_.cluster_centers_.tolist(),
        "ranking": ranking_items, "ranking_score": ranking_scores,
    }


def export_hybrid(model: HybridRecommender, ids: list) -> dict:
    pool = max(model.pool, K)
    return {"weight": model.weight, "pool": pool,
            "customer": export_customer_clusters(model.customer_, ids, pool + MAX_HISTORY),
            "product": export_product_clusters(model.product_, ids)}


def export_title_tfidf(model: TitleTfidfRecommender, ids: list) -> dict:
    positions = model.ids_.get_indexer(pd.Index(ids, dtype="string"))
    if (positions < 0).any():
        raise ValueError("Some candidates are missing from the TF-IDF products")
    matrix = model.matrix_[positions].tocsr()
    matrix.sort_indices()
    print(f"Title TF-IDF: {matrix.nnz:,} non-zero weights, {matrix.shape[1]:,} terms")
    return {"indptr": pack(matrix.indptr, "i4"), "indices": pack(matrix.indices, smallest_uint(matrix.indices)),
            "data": pack(matrix.data, "f4")}                 # exact float32 weights of the fitted model


# --------------------------------------------------------------------------
# Self-check: real model.recommend() on synthetic histories
# --------------------------------------------------------------------------

def synthetic_histories(n_items: int, counts: np.ndarray, size: int, seed: int) -> list[list[int]]:
    """Random products (half weighted by popularity, half uniform), never real users."""
    rng = np.random.default_rng(seed)
    weights = counts / counts.sum()
    histories = []
    for t in range(size):
        length = int(rng.integers(MIN_HISTORY, MAX_HISTORY + 1))
        p = weights if t % 2 == 0 else None
        histories.append(rng.choice(n_items, size=length, replace=False, p=p).tolist())
    return histories


def expected_top10(fitted: dict, ids: list, histories: list) -> dict:
    start = pd.Timestamp("2020-01-01", tz="UTC")
    records = [(f"selfcheck_{t:03d}", ids[i], 5.0, start + pd.Timedelta(seconds=r))
               for t, history in enumerate(histories) for r, i in enumerate(history)]
    seen = pd.DataFrame(records, columns=["user_id", "parent_asin", "rating", "timestamp"])
    seen = seen.astype({"user_id": "string", "parent_asin": "string"})
    users = [f"selfcheck_{t:03d}" for t in range(len(histories))]
    candidates = pd.Index(ids, dtype="string")
    position = {item: i for i, item in enumerate(ids)}
    expected = {}
    for model_id, model in fitted.items():
        recs = model.recommend(users, candidates, seen, k=K).sort_values(["user_id", "rank"])
        lists = recs.groupby("user_id", sort=False)["parent_asin"].apply(list).to_dict()
        expected[model_id] = [[position[str(item)] for item in lists.get(user, [])] for user in users]
    return expected


# --------------------------------------------------------------------------

def to_json(value) -> str:
    """Compact JSON that is safe inside a <script> element."""
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the C'lazon dashboard from the frozen models.")
    parser.add_argument("--splits", required=True, type=Path,
                        help="Directory with train.parquet, validation.parquet and candidates.csv")
    parser.add_argument("--encoding", required=True, type=Path, help="Encoded product matrix (product K-Means)")
    parser.add_argument("--products", required=True, type=Path,
                        help="product_features.csv with titles (customer K-Means, TF-IDF)")
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--catalog-from", type=Path, default=ROOT / "dashboard" / "Clazon.html",
                        help="Previous page: titles and photo URLs are reused from it")
    parser.add_argument("--template", type=Path, default=ROOT / "dashboard" / "clazon_template.html")
    parser.add_argument("--out", type=Path, default=ROOT / "dashboard" / "Clazon.html")
    parser.add_argument("--knn-neighbors", type=int, default=0,
                        help="Item-kNN links kept per product; 0 = all (exact, default)")
    parser.add_argument("--without-tfidf", action="store_true", help="Do not export title TF-IDF (lighter page)")
    parser.add_argument("--selfcheck", type=int, default=20, help="Synthetic histories for the self-check (0 = none)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    template = args.template.read_text(encoding="utf-8")
    data = load_protocol_data(args.splits, "validation")      # train + candidates; models fit on train only
    features = load_item_features(args.encoding, args.products)
    ids, catalog = build_catalog(data.train, data.candidates, features.products,
                                 read_previous_catalog(args.catalog_from))
    counts = np.array([row[3] for row in catalog], dtype=np.float64)

    metrics = read_metrics(args.results)
    registry, state, fitted = [], {}, {}
    for spec in frozen_models(with_tfidf=not args.without_tfidf):
        kind, model = spec["kind"], spec.get("model")
        if model is not None:
            print(f"Fitting {spec['id']} ...", flush=True)
            model.fit(data.train, features)
            fitted[spec["id"]] = model
        if kind == "item_knn":
            state[spec["id"]] = export_item_knn(model, ids, counts, args.knn_neighbors)
        elif kind == "hybrid":
            state[spec["id"]] = export_hybrid(model, ids)
        elif kind == "customer":
            state[spec["id"]] = export_customer_clusters(model, ids, K + MAX_HISTORY)
        elif kind == "product":
            state[spec["id"]] = export_product_clusters(model, ids)
        elif kind == "title_tfidf":
            state[spec["id"]] = export_title_tfidf(model, ids)
        elif kind == "random":
            state[spec["id"]] = {"seed": args.seed}
        found = metrics.get(spec["id"], {})
        if not found:
            print(f"Warning: no metrics found for {spec['id']} in {args.results}")
        registry.append({key: spec.get(key) for key in ("id", "name", "family", "owner", "kind", "desc", "why", "params")}
                        | {"validation": found.get("validation"), "test": found.get("test")})

    selfcheck = {"histories": [], "expected": {}}
    if args.selfcheck > 0:
        histories = synthetic_histories(len(ids), counts, args.selfcheck, args.seed)
        selfcheck = {"histories": histories, "expected": expected_top10(fitted, ids, histories)}

    revision = git_revision()
    meta = {
        "built_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "commit": (revision.get("commit") or "")[:7],
        "uncommitted_changes": revision.get("uncommitted_changes"),
        "products": len(ids), "min_history": MIN_HISTORY, "max_history": MAX_HISTORY, "k": K,
    }

    page = template
    for placeholder, value in (("__CATALOG_JSON__", catalog), ("__MODELS_JSON__", registry),
                               ("__STATE_JSON__", state), ("__SELFCHECK_JSON__", selfcheck),
                               ("__META_JSON__", meta)):
        if page.count(placeholder) != 1:
            raise ValueError(f"{placeholder} must appear exactly once in {args.template}")
        page = page.replace(placeholder, to_json(value))
    args.out.write_text(page, encoding="utf-8")
    print(f"Written {args.out} ({args.out.stat().st_size / 1e6:.1f} MB). Open it in a browser, "
          "then click 'Vérifier contre Python' at the bottom of the page.")


if __name__ == "__main__":
    main()
