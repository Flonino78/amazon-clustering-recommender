#!/usr/bin/env python3
"""
Exploration d'un dataset Amazon Reviews 2023 (McAuley Lab) pour un projet de
clustering / recommandation SANS NLP.

Usage (dans un terminal, environnement conda activé) :

    # Métadonnées seules
    python explore_amazon.py --meta meta_Electronics.jsonl.gz

    # Métadonnées + avis (nécessaire pour l'historique par client)
    python explore_amazon.py --meta meta_Electronics.jsonl.gz --reviews Electronics.jsonl.gz

    # Métadonnées + interactions 5-core officielles (CSV, beaucoup plus léger)
    python explore_amazon.py --meta data/Video_Games/meta_Video_Games.jsonl.gz --reviews data/Video_Games/Video_Games.5core.csv.gz

    # Test rapide sur les 500 000 premières lignes de chaque fichier
    python explore_amazon.py --meta meta_Electronics.jsonl.gz --reviews Electronics.jsonl.gz --max-lines 500000

    # Exporter aussi une table "produits" avec les features structurées parsées
    python explore_amazon.py --meta meta_Electronics.jsonl.gz --export-items

Les fichiers sont lus en streaming (ligne par ligne) : pas besoin de tout
charger en RAM. Résultats : affichés dans le terminal + dossier --out
(rapport.md, CSV, graphiques PNG si matplotlib est installé).

Dépendances : numpy (obligatoire), matplotlib et orjson (optionnels).
"""

import argparse
import csv
import gzip
import json
import random
import re
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

try:
    import orjson  # 3 à 5x plus rapide que json pour les gros fichiers
    _loads = orjson.loads
except ImportError:
    _loads = json.loads

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAS_MPL = True
except ImportError:
    HAS_MPL = False


# --------------------------------------------------------------------------
# Utilitaires
# --------------------------------------------------------------------------

class Report:
    """Affiche dans le terminal ET accumule un rapport markdown."""

    def __init__(self):
        self.lines = []

    def __call__(self, text=""):
        print(text)
        self.lines.append(text)

    def title(self, text, level=2):
        self("")
        self("#" * level + " " + text)
        self("")

    def table(self, headers, rows):
        self("| " + " | ".join(headers) + " |")
        self("|" + "|".join("---" for _ in headers) + "|")
        for r in rows:
            self("| " + " | ".join(str(x) for x in r) + " |")

    def save(self, path):
        Path(path).write_text("\n".join(self.lines), encoding="utf-8")


def open_any(path):
    path = str(path)
    if path.endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8")
    return open(path, "r", encoding="utf-8")


def iter_jsonl(path, max_lines=None, label=""):
    """Itère sur un .jsonl(.gz) en ignorant les lignes corrompues.
    Accepte aussi les CSV 5-core officiels (user_id,parent_asin,rating,timestamp[,history])."""
    if str(path).endswith((".csv", ".csv.gz")):
        with open_any(path) as f:
            for i, row in enumerate(csv.DictReader(f)):
                if max_lines is not None and i >= max_lines:
                    break
                row.pop("history", None)
                yield row
        return
    t0 = time.time()
    n_bad = 0
    with open_any(path) as f:
        for i, line in enumerate(f):
            if max_lines is not None and i >= max_lines:
                break
            if i and i % 1_000_000 == 0:
                print(f"  [{label}] {i:,} lignes lues ({time.time() - t0:.0f}s)", file=sys.stderr)
            try:
                yield _loads(line)
            except Exception:
                n_bad += 1
    if n_bad:
        print(f"  [{label}] {n_bad} lignes illisibles ignorées", file=sys.stderr)


EMPTY_STRINGS = {"", "none", "null", "nan", "n/a"}


def is_filled(v):
    """Vrai si la valeur contient une information réelle.
    Attention : [] et {} et "None" (chaîne) sont considérés VIDES,
    contrairement à pandas.isna() qui ne les détecte pas."""
    if v is None:
        return False
    if isinstance(v, str):
        return v.strip().lower() not in EMPTY_STRINGS
    if isinstance(v, (list, tuple)):
        return any(is_filled(x) for x in v)
    if isinstance(v, dict):
        return any(is_filled(x) for x in v.values())
    if isinstance(v, float) and np.isnan(v):
        return False
    return True  # int, float, bool


_num_re = re.compile(r"[-+]?\d[\d,]*\.?\d*")


def parse_number(v):
    """'$1,299.99' -> 1299.99 ; 'None' -> None ; 12 -> 12.0"""
    if v is None:
        return None
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return None if (isinstance(v, float) and np.isnan(v)) else float(v)
    m = _num_re.search(str(v))
    if not m:
        return None
    try:
        return float(m.group().replace(",", ""))
    except ValueError:
        return None


_WEIGHT_TO_G = {
    "ounce": 28.3495, "ounces": 28.3495, "oz": 28.3495,
    "pound": 453.592, "pounds": 453.592, "lbs": 453.592, "lb": 453.592,
    "gram": 1.0, "grams": 1.0, "g": 1.0,
    "kilogram": 1000.0, "kilograms": 1000.0, "kg": 1000.0,
    "milligram": 0.001, "milligrams": 0.001, "mg": 0.001,
}
_weight_re = re.compile(r"(\d+(?:[.,]\d+)?)\s*(ounces?|oz|pounds?|lbs?|grams?|g|kilograms?|kg|milligrams?|mg)\b", re.I)


def parse_weight_g(text):
    """'3.84 ounces' -> 108.9 ; '7.1 x 5.5 x 3 inches; 2.38 Pounds' -> 1079.6"""
    if not isinstance(text, str):
        return None
    m = _weight_re.search(text)
    if not m:
        return None
    return float(m.group(1).replace(",", ".")) * _WEIGHT_TO_G[m.group(2).lower()]


_dims_re = re.compile(r"(\d+(?:\.\d+)?)\s*x\s*(\d+(?:\.\d+)?)\s*x\s*(\d+(?:\.\d+)?)\s*(inches|inch|cm|centimeters|mm|millimeters)?", re.I)


def parse_volume_cm3(text):
    """'14.13 x 9.8 x 0.16 inches' -> volume en cm3"""
    if not isinstance(text, str):
        return None
    m = _dims_re.search(text)
    if not m:
        return None
    a, b, c = (float(m.group(i)) for i in (1, 2, 3))
    unit = (m.group(4) or "inches").lower()
    k = {"mm": 0.1, "millimeters": 0.1, "cm": 1.0, "centimeters": 1.0}.get(unit, 2.54)  # défaut : pouces
    return a * b * c * k ** 3


def parse_year(text):
    """'June 3, 2021' -> 2021"""
    if not isinstance(text, str):
        return None
    for fmt in ("%B %d, %Y", "%b %d, %Y", "%Y-%m-%d"):
        try:
            return datetime.strptime(text.strip(), fmt).year
        except ValueError:
            pass
    m = re.search(r"\b(19[5-9]\d|20[0-3]\d)\b", text)
    return int(m.group()) if m else None


def parse_bsr(v):
    """Best Sellers Rank : dict {'Electronics': 1234, ...} ou chaîne '#1,234 in ...'"""
    if isinstance(v, dict):
        nums = [parse_number(x) for x in v.values()]
        nums = [x for x in nums if x is not None]
        return min(nums) if nums else None
    if isinstance(v, str):
        m = re.search(r"#?\s*([\d,]+)\s+in\b", v)
        return float(m.group(1).replace(",", "")) if m else parse_number(v)
    return parse_number(v)


def first_key(d, candidates):
    for k in candidates:
        if k in d and is_filled(d[k]):
            return d[k]
    return None


def quantiles(arr, qs=(0, 0.25, 0.5, 0.75, 0.9, 0.99, 1)):
    if len(arr) == 0:
        return {q: None for q in qs}
    return {q: float(np.quantile(arr, q)) for q in qs}


def fmt_q(arr, digits=2):
    q = quantiles(arr)
    return " / ".join(f"{'—' if v is None else round(v, digits)}" for v in q.values())


def pct(a, b):
    return f"{100 * a / b:.1f} %" if b else "—"


def save_csv(path, headers, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(headers)
        w.writerows(rows)


def save_hist(path, data, title, xlabel, log=False, bins=50):
    if not HAS_MPL or len(data) == 0:
        return
    fig, ax = plt.subplots(figsize=(8, 4.5))
    data = np.asarray(data, dtype=float)
    if log:
        data = data[data > 0]
        bins = np.logspace(np.log10(data.min()), np.log10(data.max() + 1), bins)
        ax.set_xscale("log")
        ax.set_yscale("log")
    ax.hist(data, bins=bins, color="#3b6ea8", edgecolor="white", linewidth=0.3)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("effectif")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def save_barh(path, labels, values, title, xlabel):
    if not HAS_MPL or not labels:
        return
    fig, ax = plt.subplots(figsize=(8, max(3, 0.32 * len(labels))))
    ax.barh(labels[::-1], values[::-1], color="#3b6ea8")
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.grid(alpha=0.3, axis="x")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


# --------------------------------------------------------------------------
# 1. Exploration des métadonnées produits
# --------------------------------------------------------------------------

WEIGHT_KEYS = ["Item Weight", "Package Weight"]
DIMS_KEYS = ["Product Dimensions", "Item Dimensions LxWxH", "Package Dimensions", "Item Package Dimensions L x W x H"]
DATE_KEYS = ["Date First Available"]
BRAND_KEYS = ["Brand", "Brand Name", "Manufacturer"]
BSR_KEYS = ["Best Sellers Rank"]

VALUE_CAP = 20_000  # nb max de valeurs distinctes suivies par clé de `details`


def explore_meta(path, rep, out, max_lines=None, export_items=False):
    n = 0
    field_present = Counter()   # clé présente dans le JSON
    field_filled = Counter()    # clé présente ET non vide
    all_fields = set()

    main_cat = Counter()
    cat_depth = Counter()
    cat_level = [Counter() for _ in range(4)]  # niveaux 1..4 de l'arborescence
    store_counts = Counter()

    details_key_counts = Counter()
    details_n_keys = []
    details_values = defaultdict(Counter)
    details_overflow = Counter()

    prices, avg_ratings, rating_numbers = [], [], []
    n_images, n_features, n_desc_items = [], [], []
    weights, volumes, years, bsrs = [], [], [], []
    price_raw_types = Counter()
    parsed_ok = Counter()
    brand_vs_store = Counter()
    asins = set()
    dup_asins = 0

    items_writer = None
    items_file = None
    if export_items:
        items_file = open(out / "items_features.csv", "w", newline="", encoding="utf-8")
        items_writer = csv.writer(items_file)
        items_writer.writerow([
            "parent_asin", "main_category", "cat_l1", "cat_l2", "cat_l3", "cat_depth",
            "store", "brand", "price", "average_rating", "rating_number",
            "weight_g", "volume_cm3", "year_first_available", "best_sellers_rank",
            "n_images", "n_features", "has_description", "n_detail_keys",
        ])

    for rec in iter_jsonl(path, max_lines, "meta"):
        n += 1
        all_fields.update(rec.keys())
        for k, v in rec.items():
            field_present[k] += 1
            if is_filled(v):
                field_filled[k] += 1

        pa = rec.get("parent_asin")
        if pa in asins:
            dup_asins += 1
        asins.add(pa)

        # --- catégories ---
        mc = rec.get("main_category")
        main_cat[mc if is_filled(mc) else "<vide>"] += 1
        cats = rec.get("categories") or []
        cats = [c for c in cats if is_filled(c)]
        cat_depth[len(cats)] += 1
        for lvl in range(min(len(cats), 4)):
            cat_level[lvl][" > ".join(cats[: lvl + 1])] += 1

        # --- store ---
        st = rec.get("store")
        if is_filled(st):
            store_counts[st.strip()] += 1

        # --- prix / notes ---
        p_raw = rec.get("price")
        price_raw_types[type(p_raw).__name__ if p_raw is not None else "None"] += 1
        p = parse_number(p_raw)
        if p is not None and p > 0:
            prices.append(p)
        ar = parse_number(rec.get("average_rating"))
        if ar is not None:
            avg_ratings.append(ar)
        rn = parse_number(rec.get("rating_number"))
        if rn is not None:
            rating_numbers.append(rn)

        imgs = rec.get("images") or []
        n_img = sum(1 for x in imgs if is_filled(x)) if isinstance(imgs, list) else 0
        n_images.append(n_img)
        feats = rec.get("features") or []
        n_feat = sum(1 for x in feats if is_filled(x)) if isinstance(feats, list) else 0
        n_features.append(n_feat)
        has_desc = is_filled(rec.get("description"))
        n_desc_items.append(int(has_desc))

        # --- details (dict libre) ---
        det = rec.get("details") or {}
        if isinstance(det, str):  # certaines versions stockent details en chaîne JSON
            try:
                det = json.loads(det)
            except Exception:
                det = {}
        det = {k: v for k, v in det.items() if is_filled(v)} if isinstance(det, dict) else {}
        details_n_keys.append(len(det))
        for k, v in det.items():
            details_key_counts[k] += 1
            sv = v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)
            sv = sv.strip()[:80]
            c = details_values[k]
            if sv in c or len(c) < VALUE_CAP:
                c[sv] += 1
            else:
                details_overflow[k] += 1

        # --- features structurées parsées depuis details ---
        w = None
        for wk in WEIGHT_KEYS + DIMS_KEYS:  # le poids est parfois dans "Package Dimensions"
            if wk in det:
                w = parse_weight_g(det[wk] if isinstance(det[wk], str) else str(det[wk]))
                if w is not None:
                    break
        if w is not None:
            weights.append(w)
            parsed_ok["poids"] += 1

        vol = None
        for dk in DIMS_KEYS:
            if dk in det:
                vol = parse_volume_cm3(det[dk] if isinstance(det[dk], str) else str(det[dk]))
                if vol is not None:
                    break
        if vol is not None:
            volumes.append(vol)
            parsed_ok["dimensions"] += 1

        yr = parse_year(first_key(det, DATE_KEYS))
        if yr is not None:
            years.append(yr)
            parsed_ok["année de mise en vente"] += 1

        bsr = parse_bsr(first_key(det, BSR_KEYS))
        if bsr is not None:
            bsrs.append(bsr)
            parsed_ok["best sellers rank"] += 1

        brand = first_key(det, BRAND_KEYS)
        if brand is not None:
            parsed_ok["marque (details)"] += 1
            if is_filled(st):
                same = str(brand).strip().lower() == st.strip().lower()
                brand_vs_store["identiques" if same else "différents"] += 1

        if items_writer:
            items_writer.writerow([
                pa, mc if is_filled(mc) else "",
                cats[0] if len(cats) > 0 else "", cats[1] if len(cats) > 1 else "",
                cats[2] if len(cats) > 2 else "", len(cats),
                st.strip() if is_filled(st) else "", str(brand).strip() if brand else "",
                "" if p is None or p <= 0 else p, "" if ar is None else ar, "" if rn is None else int(rn),
                "" if w is None else round(w, 1), "" if vol is None else round(vol, 1),
                "" if yr is None else yr, "" if bsr is None else int(bsr),
                n_img, n_feat, int(has_desc), len(det),
            ])

    if items_file:
        items_file.close()

    # ======================== RAPPORT ========================
    rep.title("1. Métadonnées produits", 2)
    rep(f"Fichier : `{path}`")
    rep(f"Nombre de produits lus : **{n:,}**  (parent_asin uniques : {len(asins):,} ; doublons : {dup_asins:,})")

    # 1.a complétion
    rep.title("1.a Taux de complétion de chaque feature", 3)
    rep("« Rempli » = présent ET non vide (`None`, `'None'`, `''`, `[]`, `{}` comptent comme vides).")
    rep("")
    rows = []
    for k in sorted(all_fields, key=lambda k: -field_filled[k]):
        rows.append([f"`{k}`", pct(field_present[k], n), pct(field_filled[k], n), f"{field_filled[k]:,}"])
    rep.table(["feature", "clé présente", "**remplie**", "nb rempli"], rows)
    save_csv(out / "meta_completion.csv", ["feature", "present_pct", "filled_pct", "filled_n"],
             [[k, 100 * field_present[k] / n, 100 * field_filled[k] / n, field_filled[k]] for k in all_fields])
    save_barh(out / "meta_completion.png",
              [k for k in sorted(all_fields, key=lambda k: -field_filled[k])],
              [100 * field_filled[k] / n for k in sorted(all_fields, key=lambda k: -field_filled[k])],
              "Taux de complétion des features (métadonnées)", "% de produits avec la feature remplie")

    # 1.b catégories
    rep.title("1.b Catégories", 3)
    rep("`main_category` (top 15) :")
    rep("")
    rep.table(["main_category", "nb", "%"], [[k, f"{v:,}", pct(v, n)] for k, v in main_cat.most_common(15)])
    rep("")
    rep("Profondeur de l'arborescence `categories` :")
    rep("")
    rep.table(["profondeur", "nb", "%"], [[d, f"{cat_depth[d]:,}", pct(cat_depth[d], n)] for d in sorted(cat_depth)])
    for lvl in range(4):
        rep("")
        rep(f"Niveau {lvl + 1} : **{len(cat_level[lvl]):,}** valeurs distinctes. Top 10 :")
        rep("")
        rep.table(["chemin", "nb"], [[k, f"{v:,}"] for k, v in cat_level[lvl].most_common(10)])
    save_csv(out / "categories_level2.csv", ["path", "count"], cat_level[1].most_common())
    save_csv(out / "categories_level3.csv", ["path", "count"], cat_level[2].most_common())

    # 1.c store / marques
    rep.title("1.c Vendeurs / marques (`store`)", 3)
    n_store = sum(store_counts.values())
    rep(f"Valeurs distinctes : **{len(store_counts):,}** pour {n_store:,} produits renseignés.")
    top100 = sum(v for _, v in store_counts.most_common(100))
    rep(f"Les 100 stores les plus fréquents couvrent {pct(top100, n_store)} des produits renseignés.")
    once = sum(1 for v in store_counts.values() if v == 1)
    rep(f"Stores n'apparaissant qu'une fois : {once:,} ({pct(once, len(store_counts))} des stores).")
    if brand_vs_store:
        tot = sum(brand_vs_store.values())
        rep(f"Comparaison `details['Brand']` vs `store` : identiques dans {pct(brand_vs_store['identiques'], tot)} des cas.")
    rep("")
    rep.table(["store", "nb"], [[k, f"{v:,}"] for k, v in store_counts.most_common(15)])
    save_csv(out / "stores.csv", ["store", "count"], store_counts.most_common())

    # 1.d numériques
    rep.title("1.d Features numériques (quantiles min / 25 % / médiane / 75 % / 90 % / 99 % / max)", 3)
    rep(f"Types bruts rencontrés pour `price` : {dict(price_raw_types)}")
    rep("")
    rows = [
        ["price ($)", f"{len(prices):,}", pct(len(prices), n), fmt_q(prices)],
        ["average_rating", f"{len(avg_ratings):,}", pct(len(avg_ratings), n), fmt_q(avg_ratings)],
        ["rating_number", f"{len(rating_numbers):,}", pct(len(rating_numbers), n), fmt_q(rating_numbers, 0)],
        ["nb images", f"{n:,}", "100 %", fmt_q(n_images, 0)],
        ["nb puces `features`", f"{n:,}", "100 %", fmt_q(n_features, 0)],
        ["nb clés `details`", f"{n:,}", "100 %", fmt_q(details_n_keys, 0)],
    ]
    rep.table(["feature", "nb valeurs", "% produits", "quantiles"], rows)
    save_hist(out / "price_hist.png", prices, "Distribution des prix", "prix ($, échelle log)", log=True)
    save_hist(out / "rating_number_hist.png", rating_numbers, "Nombre de notes par produit", "rating_number (log)", log=True)
    save_hist(out / "average_rating_hist.png", avg_ratings, "Note moyenne des produits", "average_rating", bins=40)

    # 1.e details
    rep.title("1.e Clés du dictionnaire `details` (top 40)", 3)
    rep(f"Nombre de clés distinctes : **{len(details_key_counts):,}**. "
        f"Clés présentes dans ≥ 1 % des produits : {sum(1 for v in details_key_counts.values() if v >= 0.01 * n)}.")
    rep("« Cardinalité » = nb de valeurs distinctes ; « couverture top 20 » = part des produits couverte par les 20 valeurs les plus fréquentes "
        "(élevée ⇒ bonne variable catégorielle pour un one-hot ; faible ⇒ quasi-identifiant ou texte libre).")
    rep("")
    rows = []
    for k, v in details_key_counts.most_common(40):
        c = details_values[k]
        card = f"{len(c):,}" + ("+" if details_overflow[k] else "")
        top20 = sum(x for _, x in c.most_common(20))
        ex = " ; ".join(val for val, _ in c.most_common(3))[:70]
        rows.append([k, pct(v, n), card, pct(top20, v), ex])
    rep.table(["clé", "% produits", "cardinalité", "couverture top 20", "exemples"], rows)
    save_csv(out / "details_keys.csv", ["key", "count", "pct", "n_distinct_values"],
             [[k, v, 100 * v / n, len(details_values[k])] for k, v in details_key_counts.most_common()])

    # 1.f features parsées
    rep.title("1.f Features structurées extractibles SANS NLP (parsing de `details`)", 3)
    rows = [
        ["poids (g)", pct(parsed_ok["poids"], n), fmt_q(weights, 0)],
        ["volume (cm³)", pct(parsed_ok["dimensions"], n), fmt_q(volumes, 0)],
        ["année de 1re mise en vente", pct(parsed_ok["année de mise en vente"], n), fmt_q(years, 0)],
        ["best sellers rank", pct(parsed_ok["best sellers rank"], n), fmt_q(bsrs, 0)],
        ["marque (details)", pct(parsed_ok["marque (details)"], n), "—"],
    ]
    rep.table(["feature parsée", "% produits", "quantiles"], rows)
    if years:
        yc = Counter(years)
        rep("")
        rep("Produits par année de mise en vente : " + ", ".join(f"{y}: {yc[y]:,}" for y in sorted(yc) if yc[y] >= 0.005 * len(years)))
    if export_items:
        rep("")
        rep(f"→ Table produits exportée : `{out / 'items_features.csv'}` (base pour le clustering de contenu).")

    return {
        "n": n, "asins": asins, "field_filled": field_filled, "all_fields": all_fields,
        "cat_level": cat_level, "cat_depth": cat_depth, "prices": prices,
        "parsed_ok": parsed_ok, "store_counts": store_counts,
    }


# --------------------------------------------------------------------------
# 2. Exploration des avis (interactions client x produit)
# --------------------------------------------------------------------------

def explore_reviews(path, rep, out, meta_asins=None, max_lines=None, n_examples=5, seed=42):
    n = 0
    field_filled = Counter()
    all_fields = set()
    user_counts = Counter()
    item_counts = Counter()
    ratings = Counter()
    verified = Counter()
    years = Counter()
    helpful = []
    with_images = 0
    in_meta = 0
    ts_min, ts_max = None, None

    for rec in iter_jsonl(path, max_lines, "reviews"):
        n += 1
        all_fields.update(rec.keys())
        for k, v in rec.items():
            if is_filled(v):
                field_filled[k] += 1
        u = rec.get("user_id")
        it = rec.get("parent_asin") or rec.get("asin")
        user_counts[u] += 1
        item_counts[it] += 1
        if meta_asins is not None and it in meta_asins:
            in_meta += 1
        r = parse_number(rec.get("rating"))
        if r is not None:
            ratings[r] += 1
        if "verified_purchase" in rec:
            verified[bool(rec.get("verified_purchase"))] += 1
        hv = parse_number(rec.get("helpful_vote"))
        if hv is not None and len(helpful) < 5_000_000:
            helpful.append(hv)
        if is_filled(rec.get("images")):
            with_images += 1
        ts = parse_number(rec.get("timestamp"))
        if ts:
            ts_min = ts if ts_min is None else min(ts_min, ts)
            ts_max = ts if ts_max is None else max(ts_max, ts)
            years[datetime.fromtimestamp(ts / 1000, timezone.utc).year] += 1

    U, I = len(user_counts), len(item_counts)
    uc = np.fromiter(user_counts.values(), dtype=np.int64, count=U)
    ic = np.fromiter(item_counts.values(), dtype=np.int64, count=I)

    rep.title("2. Avis = interactions client × produit", 2)
    rep(f"Fichier : `{path}`")
    rep(f"Avis lus : **{n:,}** — clients distincts (`user_id`) : **{U:,}** — produits distincts (`parent_asin`) : **{I:,}**")
    if ts_min:
        d0 = datetime.fromtimestamp(ts_min / 1000, timezone.utc).date()
        d1 = datetime.fromtimestamp(ts_max / 1000, timezone.utc).date()
        rep(f"Période couverte : {d0} → {d1}")

    rep.title("2.a Complétion des champs des avis", 3)
    rep.table(["champ", "rempli"], [[f"`{k}`", pct(field_filled[k], n)] for k in sorted(all_fields, key=lambda k: -field_filled[k])])

    rep.title("2.b Historique par client : est-ce exploitable ?", 3)
    rep("Chaque avis porte un `user_id` (identifiant anonymisé, unique par compte client). "
        "En regroupant les avis par `user_id` et en les triant par `timestamp`, on obtient l'historique de chaque client. "
        "⚠ Un avis n'est pas une commande : on ne voit que les achats que le client a **notés**.")
    rep("")
    rows = []
    for t in (1, 2, 3, 5, 10, 20, 50):
        rows.append([f"≥ {t}", f"{(uc >= t).sum():,}", pct((uc >= t).sum(), U), f"{(ic >= t).sum():,}", pct((ic >= t).sum(), I)])
    rep.table(["nb d'avis", "clients", "% clients", "produits", "% produits"], rows)
    rep("")
    rep(f"Avis par client (quantiles) : {fmt_q(uc, 0)}  — moyenne {uc.mean():.2f}")
    rep(f"Avis par produit (quantiles) : {fmt_q(ic, 0)}  — moyenne {ic.mean():.2f}")
    density = n / (U * I) if U and I else 0
    rep(f"Densité de la matrice clients × produits : **{density:.2e}** (soit {density * 100:.5f} % des cases remplies)")

    # popularité
    ic_sorted = np.sort(ic)[::-1]
    top1 = ic_sorted[: max(1, I // 100)].sum()
    top10 = ic_sorted[: max(1, I // 10)].sum()
    rep(f"Concentration : le top 1 % des produits reçoit {pct(top1, n)} des avis, le top 10 % en reçoit {pct(top10, n)}.")
    rep("→ Plus c'est concentré, plus la baseline « popularité » sera difficile à battre.")

    # 5-core approximatif (une passe) — borne haute
    users5 = {u for u, c in user_counts.items() if c >= 5}
    items5 = {i for i, c in item_counts.items() if c >= 5}
    rep(f"Clients avec ≥ 5 avis : {len(users5):,} ; produits avec ≥ 5 avis : {len(items5):,} "
        "(borne haute d'un 5-core : le vrai 5-core officiel, itératif, est plus petit).")

    if meta_asins is not None:
        rep("")
        rep(f"Jointure avis → métadonnées : {pct(in_meta, n)} des avis portent sur un produit présent dans le fichier meta.")
        no_review = len(meta_asins - set(item_counts)) if len(meta_asins) < 5_000_000 else None
        if no_review is not None:
            rep(f"Produits du fichier meta sans aucun avis (cold start) : {no_review:,} ({pct(no_review, len(meta_asins))}).")

    rep.title("2.c Notes, achats vérifiés, temporalité", 3)
    rep("Distribution des notes : " + ", ".join(f"{int(k)}★ {pct(v, n)}" for k, v in sorted(ratings.items())))
    if verified:
        rep(f"Achats vérifiés (`verified_purchase`) : {pct(verified[True], sum(verified.values()))}")
    else:
        rep("_(pas de champ `verified_purchase` : fichier 5-core pure IDs)_")
    rep(f"Avis avec photos : {pct(with_images, n)}")
    if helpful:
        h = np.asarray(helpful)
        rep(f"`helpful_vote` : {pct((h > 0).sum(), len(h))} des avis ont ≥ 1 vote utile")
    rep("")
    rep("Avis par année : " + ", ".join(f"{y}: {years[y]:,}" for y in sorted(years)))
    save_csv(out / "reviews_per_year.csv", ["year", "count"], sorted(years.items()))
    save_csv(out / "reviews_per_user_hist.csv", ["n_reviews", "n_users"], sorted(Counter(uc.tolist()).items()))
    save_hist(out / "reviews_per_user.png", uc, "Nombre d'avis par client", "avis par client (log)", log=True)
    save_hist(out / "reviews_per_item.png", ic, "Nombre d'avis par produit", "avis par produit (log)", log=True)

    # Exemples d'historiques : 2e passe sur les avis pour quelques clients
    rng = random.Random(seed)
    top_users = [u for u, _ in user_counts.most_common(2)]
    mid = [u for u, c in user_counts.items() if 5 <= c <= 20]
    sample_users = top_users + rng.sample(mid, min(n_examples - len(top_users), len(mid)))
    histories = defaultdict(list)
    target = set(sample_users)
    if target:
        for rec in iter_jsonl(path, max_lines, "reviews (2e passe)"):
            u = rec.get("user_id")
            if u in target:
                histories[u].append((parse_number(rec.get("timestamp")) or 0, rec.get("parent_asin"), rec.get("rating"),
                                     rec.get("verified_purchase")))

    del user_counts, item_counts  # libère la RAM
    return {"n": n, "U": U, "I": I, "uc": uc, "ic": ic, "density": density,
            "histories": histories, "sample_users": sample_users}


def print_histories(rep, meta_path, histories, sample_users, out, max_lines=None):
    """3e passe (rapide) sur le meta pour récupérer les titres des produits des exemples."""
    needed = {pa for h in histories.values() for _, pa, _, _ in h}
    info = {}
    if meta_path and needed:
        for rec in iter_jsonl(meta_path, max_lines, "meta (titres)"):
            pa = rec.get("parent_asin")
            if pa in needed:
                cats = rec.get("categories") or []
                info[pa] = ((rec.get("title") or "")[:60], " > ".join(cats[1:3]) if len(cats) > 1 else "")
    rep.title("2.d Exemples d'historiques client (triés par date)", 3)
    rows_csv = []
    for u in sample_users:
        h = sorted(histories.get(u, []))
        rep(f"**Client `{u}`** — {len(h)} avis")
        rep("")
        rows = []
        for ts, pa, r, v in h[:15]:
            d = datetime.fromtimestamp(ts / 1000, timezone.utc).date() if ts else "?"
            t, c = info.get(pa, ("<absent du meta>", ""))
            rows.append([d, pa, r, "—" if v is None else ("oui" if v else "non"), t, c])
            rows_csv.append([u, d, pa, r, v, t, c])
        rep.table(["date", "parent_asin", "note", "vérifié", "titre", "catégorie"], rows)
        if len(h) > 15:
            rep(f"… et {len(h) - 15} autres")
        rep("")
    save_csv(out / "example_histories.csv", ["user_id", "date", "parent_asin", "rating", "verified", "title", "category"], rows_csv)


# --------------------------------------------------------------------------
# 3. Diagnostic final
# --------------------------------------------------------------------------

def diagnostic(rep, meta_stats, rev_stats):
    rep.title("3. Diagnostic : ce dataset permet-il un bon clustering pour la recommandation (sans NLP) ?", 2)
    n = meta_stats["n"]
    ff = meta_stats["field_filled"]

    def ok(cond):
        return "✅" if cond else "⚠️"

    rep("**Features de contenu utilisables sans NLP** (seuil : ≥ 60 % de complétion) :")
    rep("")
    non_nlp = ["main_category", "categories", "store", "price", "average_rating", "rating_number", "details"]
    for k in non_nlp:
        if k in meta_stats["all_fields"]:
            r = ff[k] / n
            rep(f"- {ok(r >= 0.6)} `{k}` : {r * 100:.1f} %")
    for k, v in meta_stats["parsed_ok"].items():
        rep(f"- {ok(v / n >= 0.6)} {k} (parsé depuis details) : {100 * v / n:.1f} %")

    n_l2 = len(meta_stats["cat_level"][1])
    rep("")
    rep(f"- {ok(n_l2 >= 10)} Granularité des catégories : {n_l2} chemins distincts au niveau 2, "
        f"{len(meta_stats['cat_level'][2])} au niveau 3 → utilisable comme variable catégorielle (one-hot / target).")

    if rev_stats:
        uc = rev_stats["uc"]
        U = rev_stats["U"]
        p5 = (uc >= 5).mean()
        p1 = (uc == 1).mean()
        rep("")
        rep("**Signal d'interaction (filtrage collaboratif / clustering de clients)** :")
        rep("")
        rep(f"- {ok(p1 < 0.5)} Clients avec 1 seul avis : {p1 * 100:.1f} % → impossibles à évaluer en leave-last-out "
            "(il faut au moins 2 interactions : une pour l'historique, une pour le test).")
        rep(f"- {ok((uc >= 5).sum() >= 10_000)} Clients avec ≥ 5 avis : {(uc >= 5).sum():,} ({p5 * 100:.1f} %) → "
            "taille de ton jeu d'évaluation réaliste.")
        rep(f"- Densité : {rev_stats['density']:.2e} → matrice extrêmement creuse ; "
            "réduire par SVD tronquée avant tout K-Means sur les clients.")
        rep("")
        rep("**Recommandations** :")
        rep("")
        rep("1. Filtrer en 5-core (ou utiliser directement les fichiers officiels `benchmark/5core/timestamp`).")
        rep("2. Clustering **produits** : one-hot des catégories niveau 2-3 + top marques + log(prix) + log(rating_number) "
            "+ average_rating + poids/volume parsés, avec indicatrices de valeurs manquantes.")
        rep("3. Clustering **clients** : profil = répartition de leurs avis par catégorie niveau 2 (vecteur de proportions) "
            "+ prix moyen acheté + nb d'avis ; puis K-Means.")
        rep("4. Évaluer avec un split temporel (Recall@10, NDCG@10) contre les baselines aléatoire et popularité.")
    else:
        rep("")
        rep("⚠️ Sans le fichier d'avis, impossible de juger le signal d'interaction. "
            "Relance avec `--reviews Electronics.jsonl.gz`.")


# --------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description="Exploration Amazon Reviews 2023 (meta + avis).")
    ap.add_argument("--meta", required=True, help="meta_<Categorie>.jsonl(.gz)")
    ap.add_argument("--reviews", help="<Categorie>.jsonl(.gz) — fichier d'avis (optionnel)")
    ap.add_argument("--out", default="exploration_output", help="dossier de sortie")
    ap.add_argument("--max-lines", type=int, default=None,
                    help="limiter le nombre de lignes lues par fichier (test rapide ; ce sont les PREMIÈRES lignes, pas un échantillon aléatoire)")
    ap.add_argument("--export-items", action="store_true", help="exporter items_features.csv (features structurées par produit)")
    ap.add_argument("--n-examples", type=int, default=5, help="nb d'historiques clients à afficher")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rep = Report()
    rep(f"# Exploration Amazon Reviews 2023 — {Path(args.meta).name}")
    rep(f"_Généré le {datetime.now():%Y-%m-%d %H:%M}"
        + (f" — limité aux {args.max_lines:,} premières lignes par fichier_" if args.max_lines else "_"))
    if not HAS_MPL:
        rep("_(matplotlib absent : pas de graphiques)_")

    t0 = time.time()
    meta_stats = explore_meta(args.meta, rep, out, args.max_lines, args.export_items)
    rev_stats = None
    if args.reviews:
        rev_stats = explore_reviews(args.reviews, rep, out, meta_stats["asins"], args.max_lines, args.n_examples)
        print_histories(rep, args.meta, rev_stats["histories"], rev_stats["sample_users"], out, args.max_lines)
    diagnostic(rep, meta_stats, rev_stats)

    rep("")
    rep(f"_Durée totale : {time.time() - t0:.0f} s_")
    rep.save(out / "rapport.md")
    print(f"\n→ Rapport complet : {out / 'rapport.md'}  |  CSV et graphiques dans {out}/", file=sys.stderr)


if __name__ == "__main__":
    main()
