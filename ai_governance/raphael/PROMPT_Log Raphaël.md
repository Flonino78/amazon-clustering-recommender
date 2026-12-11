
> [!info] 
> Voici un extrait d'un conversation avec l'ia (Claude Sonnet) lors de la phase d'Exploratory Data Analysis


# Raphael
>donne moi un code par cellule pour afficher , un plot avec en ordonné le nombre de personne qui ont fait un certain nombre de review de review
>4, 6 ,8 , 10 ,15 20 30 40 50 60+

# LLM :
Voici une cellule à placer après le chargement de `ratings` (je ne l'ai pas exécutée) :

python

```python
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

reviews_per_user = ratings.groupby("user_id").size()

# Each bin includes its lower bound and excludes the next one
bins = [4, 6, 8, 10, 15, 20, 30, 40, 50, 60, np.inf]
labels = ["4-5", "6-7", "8-9", "10-14", "15-19",
          "20-29", "30-39", "40-49", "50-59", "60+"]

users_per_bin = (
    pd.cut(reviews_per_user, bins=bins, labels=labels, right=False)
    .value_counts(sort=False)
)

fig, ax = plt.subplots(figsize=(10, 5))
bars = ax.bar(users_per_bin.index.astype(str), users_per_bin.values)
ax.bar_label(bars, labels=[f"{v:,}" for v in users_per_bin.values], padding=2)
ax.set(
    title="Number of users by review count",
    xlabel="Reviews per user",
    ylabel="Number of users",
)
ax.margins(y=0.1)
plt.show()
```

J'ai lu tes valeurs comme des **débuts de tranches** : « 10 » compte les clients ayant de 10 à 14 avis. Sur des données 5-core, chaque client a au moins 5 avis, donc la tranche « 4-5 » ne contiendra en pratique que ceux qui en ont 5.

# Raphael
>est-ce qu'il y aurait un meilleur moyen d'afficehr cette info selon toi ?

# LLM :
Choosing a clearer chart scale for review counts.

Oui. Pour un rapport, je garderais les barres, très lisibles, avec deux changements : afficher des **pourcentages** plutôt que des effectifs, et commencer à **5** puisqu'il n'y a personne en dessous.

Remplace la partie qui suit le calcul de `reviews_per_user` :

python

```python
bins = [5, 6, 7, 8, 9, 10, 15, 20, 30, 50, np.inf]
labels = ["5", "6", "7", "8", "9", "10-14", "15-19", "20-29", "30-49", "50+"]

share = (
    pd.cut(reviews_per_user, bins=bins, labels=labels, right=False)
    .value_counts(sort=False, normalize=True) * 100
)

fig, ax = plt.subplots(figsize=(10, 5))
colors = ["tab:blue"] * 5 + ["tab:gray"] * 5  # gray = grouped values
bars = ax.bar(labels, share.values, color=colors)
ax.bar_label(bars, fmt="%.1f%%", padding=2)
ax.set(
    title="Most users have very few reviews",
    xlabel="Reviews per user (gray bars group several values)",
    ylabel="Share of users (%)",
)
ax.spines[["top", "right"]].set_visible(False)
ax.margins(y=0.1)
plt.show()
```

La couleur grise signale que ces barres couvrent plusieurs valeurs : leur hauteur ne se compare pas directement à celle des barres bleues.

L'autre bonne option est une **courbe cumulée** (« X % des clients ont au plus N avis »), qui évite le choix arbitraire des tranches. Le notebook 02 en contient déjà une, sur l'historique d'entraînement (total moins 2 avis), donc l'histogramme la complète mieux qu'une seconde courbe.

# Raphael
>ok mainteant je voudrais un graphique simialire qui porte sur la longeur des texte de review, il faut utiliser ratings qui lit le ficichier reveiw_texts

# LLM :
Les notes seules (`ratings`) ne contiennent pas le texte. La cellule lit donc `review_texts.parquet`, produit par ton script `src/data/review_texts.py` (je ne l'ai pas exécutée) :

python

```python
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

project_root = Path.cwd()
if project_root.name == "notebooks":
    project_root = project_root.parent

texts = pd.read_parquet(
    project_root / "data" / "processed" / "Video_Games" / "review_texts.parquet",
    columns=["text"],
)
word_counts = texts["text"].fillna("").str.split().str.len()

bins = [0, 5, 10, 20, 30, 50, 100, 200, 500, np.inf]
labels = ["0-4", "5-9", "10-19", "20-29", "30-49",
          "50-99", "100-199", "200-499", "500+"]

share = (
    pd.cut(word_counts, bins=bins, labels=labels, right=False)
    .value_counts(sort=False, normalize=True) * 100
)

fig, ax = plt.subplots(figsize=(10, 5))
bars = ax.bar(labels, share.values, color="tab:blue")
ax.bar_label(bars, fmt="%.1f%%", padding=2)
ax.set(
    title="Distribution of review length (train + validation)",
    xlabel="Words per review, title included (bin widths differ)",
    ylabel="Share of reviews (%)",
)
ax.spines[["top", "right"]].set_visible(False)
ax.margins(y=0.1)
plt.show()

print(f"Median: {word_counts.median():.0f} words")
print(f"90th percentile: {word_counts.quantile(0.9):.0f} words")
```

- **Périmètre** : le fichier couvre le train et la validation, pas le test. C'est à préciser dans le rapport.
- **Unité** : ce sont des mots, pas des tokens. Pour justifier la longueur maximale de BLaIR, utilise l'option `--token-stats` du script.
- **Si le fichier manque** : lance d'abord `python -m src.data.review_texts` avec les arguments indiqués en tête du script.

# Raphael
> comment je pourrais mesurer la qualité des reviews, que ce soit la longueur de la reveiw, la rareté de certins mots  propose moi plusieur solutions (pas de deep learnign juste des methode statistique ou feature engineering) , ne passe pas au code tout de suite ,reste clair et concis

# LLM :
Pour ton projet, je dirais : **une review qui aide à comprendre les goûts du client**.

|Solution|Principe|Limite|
|---|---|---|
|**Longueur et richesse**|Nombre de mots, part de mots distincts|Long ne veut pas dire informatif|
|**Votes utiles** (`helpful_vote`)|Les autres clients jugent l'avis|Beaucoup d'avis à 0 vote probables, et les anciens ont eu plus de temps pour en recevoir|
|**Achat vérifié** (`verified_purchase`)|Indice de fiabilité|Ne dit rien sur le contenu|
|**Spécificité du texte**|Score TF-IDF : un avis avec des termes précis vaut plus que « great game »|Les fautes et mots rares gonflent le score|
|**Annotation manuelle**|Noter environ 100 avis sur une grille (parle du produit, donne une raison, exprime une préférence)|Long et subjectif|
|**Utilité pour le modèle**|Filtrer ou pondérer les avis selon un critère, puis comparer HitRate@10 et NDCG@10|Demande de relancer des évaluations|

**Ce que je ferais :** la dernière solution, avec la longueur ou la spécificité comme critère. C'est la seule qui montre si la « qualité » améliore réellement les recommandations. Une petite annotation manuelle peut ensuite vérifier que le critère a du sens.

Compare les variantes sur la validation uniquement. `helpful_vote` et `verified_purchase` sont dans le fichier brut des avis, mais ton `review_texts.parquet` ne les conserve pas.

# Raphael :
> je voudrais afficher un graphe qui montre la similarité entre les titres de jeux vidéo, est-ce que je evrais trier selon aprent asin ,qu'en pesnes -tu ? Je cherche a montre r la diversité du dataset , comment ferais tu cela ?

# LLM :
Choosing a projection method for titles.

Non, ne trie pas selon `parent_asin` : c'est un identifiant, son ordre ne dit rien sur le contenu. Une matrice de similarité triée ainsi ressemblerait à du bruit.

**Ce que je ferais : une carte 2D des titres**

1. Vectoriser les titres avec TF-IDF.
2. Réduire à environ 50 dimensions (TruncatedSVD), puis à 2 avec t-SNE.
3. Dessiner un point par produit, **coloré par plateforme ou type de produit** (jeu, accessoire, console).

On voit d'un coup d'œil les grandes familles et la variété du catalogue. La catégorie Video_Games ne contient pas que des jeux, ce qui est justement intéressant à montrer.

**À ajouter pour un chiffre solide :** un histogramme de la similarité de chaque titre avec son plus proche voisin. Beaucoup de valeurs faibles indiquent des titres variés, des valeurs proches de 1 signalent des éditions ou des déclinaisons.

**Si tu tiens à une matrice (heatmap)**, prends un échantillon de quelques centaines de produits et trie-les par plateforme ou par cluster.

**Deux précautions pour le rapport :**

- TF-IDF mesure les mots en commun, pas la ressemblance entre les jeux.
- Les distances entre groupes éloignés sur un t-SNE ne s'interprètent pas.

Pour montrer la diversité à elle seule, un simple graphique en barres des plateformes et types de produits serait même plus direct. La carte le complète bien.
# Raphael
>j'aime bien l'idé de la carte 2D avec de titres , on pourrait aussi le faire avec un genre de jeu vidéo ?

# LLM :
Oui sur le principe, mais **le genre (action, RPG, sport…) n'est pas disponible** dans votre table produits : elle contient la plateforme, le type de produit, la marque, la classification d'âge et le prix. Il faudrait donc le reconstruire.

|Option|Principe|Limite|
|---|---|---|
|**Vérifier les métadonnées brutes**|Chercher une clé « genre » dans `details` ou `categories`|Probablement absente ou très incomplète|
|**Mots-clés**|« FIFA », « NBA » → sport ; « racing », « kart » → course|Beaucoup de jeux resteront « inconnus »|
|**Base externe** (IGDB par exemple)|Associer chaque titre à son genre|Rapprochement des titres délicat|

Je commencerais par vérifier `details_keys.csv`, produit par `explore_amazon.py`. S'il n'y a rien, je ferais les **mots-clés**, appliqués aux seuls produits de type jeu :

- carte 2D des titres, colorée par genre ;
- produits non classés en gris clair ;
- part des jeux classés indiquée dans la légende ou le sous-titre.

Ne choisis pas la couleur avec les mêmes mots que ceux qui placent les points sans le signaler : si « racing » définit le genre et rapproche aussi les titres dans TF-IDF, les groupes apparaîtront en partie **par construction**. La carte illustre alors le catalogue, elle ne prouve pas que les titres révèlent le genre.

Si tu veux seulement une carte fiable et rapide, colore par **plateforme**.
# Raphaël
>on va juste utiliser les infos dans le dataste pour l'instant , fait une carte 2D , j'avai penser a des cluster dont la taille serait proportionelle au nobre
>de jeux et le cluster serait calculé a a partir du titre des jeu, comment ferai tu cela ?

# LLM :
Je ferais **une bulle par cluster de titres** :

1. garder les jeux présents dans vos interactions ;
2. vectoriser les titres (TF-IDF), en retirant les noms de consoles pour ne pas regrouper par plateforme ;
3. former 15 clusters avec K-Means ;
4. placer les clusters en 2D selon leur proximité (MDS), avec une surface proportionnelle au nombre de jeux.

La cellule (non exécutée) :

python

```python
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.manifold import MDS
from sklearn.preprocessing import normalize

root = Path.cwd()
if root.name == "notebooks":
    root = root.parent

products = pd.read_csv(root / "data/processed/Video_Games/product_features.csv",
                       dtype={"parent_asin": "string"})
ratings = pd.read_csv(root / "data/raw/Video_Games/Video_Games.csv",
                      usecols=["parent_asin"], dtype="string")
games = products[
    (products["product_type"] == "game")
    & products["parent_asin"].isin(ratings["parent_asin"])
].dropna(subset=["title"]).copy()

platform_words = ["playstation", "xbox", "nintendo", "switch", "wii", "ps", "ds",
                  "pc", "mac", "sega", "gamecube", "psp", "vita", "advance",
                  "boy", "game", "games", "video", "edition"]
vectorizer = TfidfVectorizer(
    stop_words=list(ENGLISH_STOP_WORDS.union(platform_words)),
    token_pattern=r"(?u)\b[a-zA-Z]{2,}\b",
    min_df=3,
)
tfidf = vectorizer.fit_transform(games["title"])
reduced = normalize(TruncatedSVD(n_components=50, random_state=42).fit_transform(tfidf))

kmeans = KMeans(n_clusters=15, n_init=10, random_state=42)
games["cluster"] = kmeans.fit_predict(reduced)
positions = MDS(n_components=2, n_init=4, random_state=42).fit_transform(
    kmeans.cluster_centers_
)

sizes = games["cluster"].value_counts().sort_index()
terms = vectorizer.get_feature_names_out()

fig, ax = plt.subplots(figsize=(13, 9))
ax.scatter(positions[:, 0], positions[:, 1], s=4000 * sizes / sizes.max(),
           c=range(len(sizes)), cmap="tab20", alpha=0.6)

for cluster, (x, y) in zip(sizes.index, positions):
    mask = (games["cluster"] == cluster).to_numpy()
    weights = tfidf[mask].mean(axis=0).A1
    label = ", ".join(terms[weights.argsort()[::-1][:3]])
    ax.annotate(f"{label}\n({sizes[cluster]:,})", (x, y),
                ha="center", va="center", fontsize=8)

ax.set_title(f"Title clusters of {len(games):,} video games (bubble area = number of games)")
ax.axis("off")
ax.margins(0.1)
plt.show()
```

- **Fichier requis** : `product_features.csv`, généré par `src/features/product_table.py`.
- **À vérifier au résultat** : K-Means sur des titres produit souvent un gros cluster « fourre-tout ». Il faudra le dire, pas le masquer.
- **Lecture** : les clusters reflètent des mots communs (franchises, séries), pas des genres. Le nombre 15 est un choix à ajuster, et la position des bulles reste approximative.
# Raphael
>donc tu calcule la similarité avec des vecteur mais comment ensuite tu va pouvoir retourver le nom a partir des vectuer ? Je ne comrpend pas comment tu va nommer les cluster

# LLM :
On ne reconvertit pas les vecteurs en texte. On garde simplement **l'ordre des lignes** : la ligne 12 de la matrice correspond au jeu 12, donc quand K-Means range la ligne 12 dans le cluster 3, on sait quel titre est dans ce cluster.

Dans la matrice TF-IDF, **chaque colonne est un mot**. Pour nommer un cluster, on prend ses titres, on fait la moyenne de chaque colonne et on garde les 3 mots les plus forts.

Exemple inventé pour un cluster de 3 titres :

|Titre|mario|kart|party|zelda|
|---|---|---|---|---|
|Mario Kart 8|0,6|0,8|0|0|
|Mario Party|0,6|0|0,8|0|
|Mario Kart Wii|0,6|0,8|0|0|
|**Moyenne**|**0,60**|**0,53**|**0,27**|**0**|

Le cluster s'appelle donc « mario, kart, party ».

Dans le code, c'est cette partie :

python

```python
mask = (games["cluster"] == cluster).to_numpy()           # titres du cluster
weights = tfidf[mask].mean(axis=0).A1                     # moyenne par mot
label = ", ".join(terms[weights.argsort()[::-1][:3]])     # 3 mots les plus forts
```

`terms` est la liste des mots, dans le même ordre que les colonnes.

Les clusters sont calculés sur les vecteurs réduits (SVD), dont les colonnes ne correspondent plus à des mots. C'est pourquoi on revient à la matrice `tfidf` pour les nommer.

Ce nom est un **résumé automatique**, pas une catégorie : pour un cluster hétérogène, les 3 mots peuvent ne représenter qu'une petite partie des jeux. Affiche quelques titres de chaque cluster pour le vérifier.

# Raphael
>on va essayer une autre apporche je voudrais toujours une carte 2D mais fait des cluster en prenant la similarité des titre sans les vectoriser , prend les mot directement , avant de passer au code dis moi ce que tu en pense et quelles approche différente tu ferais

# LLM :
C'est faisable, et plus facile à expliquer. Une nuance : comparer des mots revient quand même à une représentation binaire (mot présent ou absent), mais sans pondération ni réduction. Tu perds surtout le poids des mots rares : « the » ou « of » compteront autant que « zelda », il faut donc les retirer.

|Approche|Principe|Pour|Contre|
|---|---|---|---|
|**Jaccard**|Mots communs divisés par le total des mots distincts des deux titres|Simple, lisible|Titres courts : similarités souvent nulles|
|**Graphe de mots communs**|Relier les jeux assez similaires, puis détecter des communautés|Très visuel, franchises bien visibles|Beaucoup de jeux isolés, seuil à choisir|
|**Distance d'édition**|Nombre de caractères à changer d'un titre à l'autre|Repère les variantes (« FIFA 14 », « FIFA 15 »)|Rapproche des orthographes, pas des sujets|
|**Franchise par premiers mots**|Grouper les titres qui commencent pareil|Noms de groupes évidents, pas de K|Règle grossière, ce n'est pas vraiment de la similarité|

**Mon choix : Jaccard avec un graphe.**

1. Nettoyer les titres (minuscules, sans mots vides ni noms de consoles).
2. Relier deux jeux si leur Jaccard dépasse un seuil, par exemple 0,4.
3. Prendre les communautés du graphe comme clusters.
4. Afficher une bulle par grand cluster, avec une taille proportionnelle au nombre de jeux et ses mots les plus fréquents comme nom.

Les jeux sans voisin iraient dans un groupe « titres uniques », dont la taille est en soi une **mesure de diversité**.

La limite reste la même qu'avant : on regroupe surtout des franchises, pas des genres.

Ça te convient, ou tu préfères une autre approche avant le code ?

# Raphael
>on part sur Graphe de mots communs, donne moi le code , commenté en anglais

# LLM :
Voici la cellule (non exécutée) :

python

```python
import re
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

THRESHOLD = 0.4   # minimum Jaccard similarity to link two games
TOP_N = 30        # number of clusters shown on the map

# --- 1. Load the games that appear in our interactions ---
root = Path.cwd()
if root.name == "notebooks":
    root = root.parent

products = pd.read_csv(root / "data/processed/Video_Games/product_features.csv",
                       dtype={"parent_asin": "string"})
ratings = pd.read_csv(root / "data/raw/Video_Games/Video_Games.csv",
                      usecols=["parent_asin"], dtype="string")
games = products[
    (products["product_type"] == "game")
    & products["parent_asin"].isin(ratings["parent_asin"])
].dropna(subset=["title"])

# --- 2. Turn each title into a set of meaningful words ---
# Platform and generic words are removed so they do not create links
ignored = set(ENGLISH_STOP_WORDS) | {
    "playstation", "xbox", "nintendo", "switch", "wii", "ps2", "ps3", "ps4",
    "ps5", "ds", "3ds", "pc", "mac", "sega", "gamecube", "psp", "vita",
    "advance", "boy", "game", "games", "video", "edition", "360", "one",
}

def title_words(title):
    """Lowercase words of a title, without ignored words and pure numbers."""
    words = re.findall(r"[a-z0-9]+", title.lower().replace("'", ""))
    return {w for w in words if len(w) > 1 and not w.isdigit() and w not in ignored}

word_sets = [title_words(t) for t in games["title"]]

# --- 3. Build the graph: one node per game ---
graph = nx.Graph()
graph.add_nodes_from(range(len(word_sets)))

# Inverted index (word -> games) to only compare titles sharing a word
index = defaultdict(list)
for i, words in enumerate(word_sets):
    shared = Counter()
    for word in sorted(words):
        shared.update(index[word])      # only games already indexed
        index[word].append(i)
    for j, n_common in sorted(shared.items()):
        jaccard = n_common / (len(words) + len(word_sets[j]) - n_common)
        if jaccard >= THRESHOLD:
            graph.add_edge(i, j, weight=jaccard)

# --- 4. Detect communities (Louvain) ---
communities = nx.community.louvain_communities(graph, weight="weight", seed=42)
communities = sorted(communities, key=len, reverse=True)
shown = [c for c in communities[:TOP_N] if len(c) > 1]

n_isolated = nx.number_of_isolates(graph)
coverage = sum(len(c) for c in shown) / len(word_sets)

# --- 5. Name each cluster with its most frequent words ---
def cluster_name(members):
    counts = Counter(w for i in sorted(members) for w in sorted(word_sets[i]))
    return ", ".join(word for word, _ in counts.most_common(2))

# --- 6. Build a smaller graph of clusters to compute the 2D positions ---
cluster_of = {game: c for c, members in enumerate(shown) for game in members}
links = Counter()
for i, j in graph.edges():
    a, b = cluster_of.get(i), cluster_of.get(j)
    if a is not None and b is not None and a != b:
        links[tuple(sorted((a, b)))] += 1

overview = nx.Graph()
overview.add_nodes_from(range(len(shown)))
for (a, b), n_links in links.items():
    # Normalize so that large clusters do not dominate the layout
    overview.add_edge(a, b, weight=n_links / (len(shown[a]) * len(shown[b])) ** 0.5)
pos = nx.spring_layout(overview, weight="weight", k=1.5, seed=42)

# --- 7. Plot: bubble area is proportional to the number of games ---
sizes = [len(c) for c in shown]
fig, ax = plt.subplots(figsize=(14, 10))
nx.draw_networkx_edges(overview, pos, ax=ax, alpha=0.2)
nx.draw_networkx_nodes(overview, pos, ax=ax, alpha=0.6,
                       node_size=[3000 * s / max(sizes) for s in sizes],
                       node_color=range(len(shown)), cmap="tab20")
for c, members in enumerate(shown):
    ax.annotate(f"{cluster_name(members)}\n({len(members)})", pos[c],
                ha="center", va="center", fontsize=8)

ax.set_title(
    f"Top {len(shown)} title clusters: {coverage:.1%} of {len(word_sets):,} games\n"
    f"{n_isolated:,} games ({n_isolated / len(word_sets):.1%}) have no similar title"
)
ax.axis("off")
ax.margins(0.1)
plt.show()
```

- **Dépendance** : il faut `networkx`. Si tu gardes ce graphique, demande à Florentin de l'ajouter à `requirements.txt`.
- **Seuil** : teste 0,3, 0,4 et 0,5. Le résultat peut beaucoup changer.
- **Positions** : elles sont indicatives, surtout pour les clusters sans lien entre eux, et des bulles peuvent se chevaucher.

# Raphael
>c'est quoi `louvain_communities` que tu a utilisé?  
>explique l'algirthem de clustering utilisé

# LLM :
`louvain_communities` est la fonction de NetworkX qui applique l'**algorithme de Louvain** : il détecte des « communautés » dans un graphe, c'est-à-dire des groupes de nœuds beaucoup plus reliés entre eux qu'avec le reste.

**Ce qu'il cherche à maximiser : la modularité.** Elle compare le poids des liens à l'intérieur des groupes à celui qu'on attendrait si les liens étaient distribués au hasard, en gardant le même poids total par nœud. Plus elle est élevée, plus les groupes sont nets.

**Comment il procède :**

1. Au départ, chaque jeu forme sa propre communauté.
2. **Déplacements** : on prend les jeux un par un et on les place dans la communauté voisine qui augmente le plus la modularité. On recommence tant que ça progresse.
3. **Compression** : chaque communauté devient un seul nœud.
4. On répète les étapes 2 et 3 jusqu'à ne plus rien gagner.

Par exemple, des titres « Lego Star Wars » reliés à la fois à des « Lego » et à des « Star Wars » iront du côté où leurs liens sont les plus forts proportionnellement.

**Différences avec K-Means :**

||K-Means|Louvain|
|---|---|---|
|Données|Points (vecteurs)|Graphe|
|Nombre de groupes|Choisi à l'avance|Trouvé par l'algorithme|
|Critère|Distance aux centres|Modularité|

**Limites :**

- Le résultat dépend de l'ordre de parcours, d'où `seed=42`.
- C'est une méthode gloutonne : elle ne garantit pas le meilleur découpage.
- Elle peut fusionner de petits groupes dans un grand graphe. Le paramètre `resolution` permet d'ajuster : au-dessus de 1, les communautés sont plus petites.
- Un jeu sans lien reste seul.

Dans le code, `weight="weight"` fait compter davantage les titres très similaires (Jaccard élevé).

# Raphael
>je ne suis pas satisfait de ce clustering , que proposerait tu d'autre pour faire des cluster de produit sur leur siilarité ? en utilisant TF-IDF

# LLM :
Voici ce que je tenterais, toujours avec TF-IDF :

|Approche|Principe|Pour|Contre|
|---|---|---|---|
|**NMF**|Décompose la matrice TF-IDF en thèmes ; chaque produit va dans son thème dominant|Les mots de chaque thème donnent directement son nom|Nombre de thèmes à choisir|
|**HDBSCAN** (après SVD)|Cherche les zones denses|Pas de K, laisse les inclassables à part|Peut en rejeter beaucoup|
|**Agglomératif**|Fusionne progressivement les produits les plus proches (cosinus)|Hiérarchie lisible : série, puis franchise|Gourmand en mémoire|
|**Graphe des k plus proches voisins + Louvain**|Chaque produit est relié à ses 10 voisins les plus proches|Moins de produits isolés qu'avec un seuil|Reste un Louvain|

**Mon choix : NMF.** Les titres sont courts et parlent souvent de peu de choses, et les noms de clusters sortent directement du modèle. Pour la carte : t-SNE sur les produits, coloré par thème, avec le nom au centre de chaque groupe. Un produit sans thème net doit aller dans « non classé ».

**Le levier le plus important est sans doute le texte, plus que l'algorithme.** Un titre ne contient que quelques mots. Ajouter la **description** et les **features** des métadonnées donnerait à TF-IDF bien plus de matière, et permettrait peut-être de voir apparaître des thèmes proches de genres. Ce n'est pas garanti : le texte marketing peut aussi créer du bruit.

Qu'est-ce qui te gêne dans le résultat actuel : trop de jeux isolés, des clusters qui ne sont que des franchises, ou la lisibilité de la carte ?

on part sur NMF donne moi le code de la cellule

Voici la cellule (non exécutée). Elle utilise le titre, les features et la description ; mets `USE_FULL_TEXT = False` pour comparer avec les titres seuls.

python

```python
import gzip
import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import NMF, TruncatedSVD
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.manifold import TSNE
from sklearn.preprocessing import normalize

USE_FULL_TEXT = True   # False = titles only
N_TOPICS = 15
MIN_SHARE = 0.35       # below this dominant-topic share, a game is unclassified

# --- 1. Load the games that appear in our interactions ---
root = Path.cwd()
if root.name == "notebooks":
    root = root.parent

products = pd.read_csv(root / "data/processed/Video_Games/product_features.csv",
                       dtype={"parent_asin": "string"})
ratings = pd.read_csv(root / "data/raw/Video_Games/Video_Games.csv",
                      usecols=["parent_asin"], dtype="string")
games = products[
    (products["product_type"] == "game")
    & products["parent_asin"].isin(ratings["parent_asin"])
].dropna(subset=["title"]).reset_index(drop=True)

# --- 2. Build the text of each game ---
if USE_FULL_TEXT:
    wanted = set(games["parent_asin"])
    extra = {}
    with gzip.open(root / "data/raw/Video_Games/meta_Video_Games.jsonl.gz",
                   "rt", encoding="utf-8") as file:
        for line in file:
            record = json.loads(line)
            if record.get("parent_asin") in wanted:
                parts = (record.get("features") or []) + (record.get("description") or [])
                extra[record["parent_asin"]] = " ".join(str(p) for p in parts)
    text = games["title"] + " " + games["parent_asin"].map(extra).fillna("")
else:
    text = games["title"]
text = text.str.replace(r"<[^>]+>", " ", regex=True)   # remove HTML tags

# --- 3. TF-IDF ---
# Platform and marketing words are removed so they do not become topics
ignored = list(ENGLISH_STOP_WORDS.union([
    "playstation", "xbox", "nintendo", "switch", "wii", "ds", "pc", "mac",
    "sega", "gamecube", "psp", "vita", "windows", "game", "games", "video",
    "edition", "new", "play", "player", "players", "features",
]))
vectorizer = TfidfVectorizer(
    stop_words=ignored, token_pattern=r"(?u)\b[a-zA-Z]{2,}\b",
    min_df=5, max_df=0.3, max_features=20000, sublinear_tf=True,
)
tfidf = vectorizer.fit_transform(text)
terms = vectorizer.get_feature_names_out()

# --- 4. NMF: tfidf ~ W (game-topic weights) x H (topic-word weights) ---
nmf = NMF(n_components=N_TOPICS, init="nndsvda", max_iter=500, random_state=42)
W = nmf.fit_transform(tfidf)
H = nmf.components_
W = W * np.linalg.norm(H, axis=1)   # put all topics on a comparable scale

share = W / np.maximum(W.sum(axis=1, keepdims=True), 1e-12)
games["topic"] = np.where(share.max(axis=1) >= MIN_SHARE, share.argmax(axis=1), -1)

# Name each topic with its three strongest words
names = [", ".join(terms[row.argsort()[::-1][:3]]) for row in H]

# --- 5. 2D positions, computed from the text and not from the topics ---
reduced = normalize(TruncatedSVD(n_components=50, random_state=42).fit_transform(tfidf))
xy = TSNE(n_components=2, perplexity=30, init="pca",
          random_state=42).fit_transform(reduced)

# --- 6. Plot ---
fig, ax = plt.subplots(figsize=(14, 10))
unclassified = (games["topic"] == -1).to_numpy()
ax.scatter(*xy[unclassified].T, s=4, color="lightgray",
           label=f"Unclassified ({unclassified.mean():.1%})")

colors = plt.get_cmap("tab20")
for topic in range(N_TOPICS):
    mask = (games["topic"] == topic).to_numpy()
    if not mask.any():
        continue
    ax.scatter(*xy[mask].T, s=4, color=colors(topic),
               label=f"{topic}: {names[topic]} ({mask.sum():,})")
    ax.annotate(str(topic), np.median(xy[mask], axis=0), fontsize=12,
                fontweight="bold", ha="center",
                bbox={"facecolor": "white", "alpha": 0.7, "edgecolor": "none"})

ax.set_title(f"NMF topics of {len(games):,} video games (t-SNE map)")
ax.legend(loc="center left", bbox_to_anchor=(1, 0.5), markerscale=3, fontsize=9)
ax.axis("off")
plt.tight_layout()
plt.show()

# --- 7. Sanity check: a few titles per topic ---
for topic in range(N_TOPICS):
    members = games.loc[games["topic"] == topic, "title"]
    print(f"\n[{topic}] {names[topic]}")
    print(members.sample(min(5, len(members)), random_state=42).to_string(index=False))
```

- **À régler** : `N_TOPICS` (essaie 10, 15, 20) et `MIN_SHARE`, qui change beaucoup la part de gris.
- **Lecture** : les positions viennent de t-SNE et les couleurs de NMF. Des couleurs mélangées sont donc possibles, et les distances entre groupes éloignés ne s'interprètent pas.
- **Contrôle** : lis les titres affichés à la fin avant de qualifier un thème de « genre ».

# Raphael
>donc si je comrpend bien tu prend les titres des jeux tu applique TF-IDF qui donne un score haut pour les mot qui sont rares, mais comment fait il
>un lien d esimilarité ?

# LLM :
Presque. Une précision : la cellule NMF utilise par défaut le titre **et** la description (`USE_FULL_TEXT = True`). Et TF-IDF donne un score élevé à un mot fréquent **dans ce texte** mais rare **dans les autres**.

**TF-IDF seul ne fait aucun lien.** Il transforme chaque jeu en une liste de poids, un par mot. Le lien vient quand on compare deux listes : si elles ont des mots en commun, les jeux se ressemblent.

La mesure habituelle est la **similarité cosinus** : on multiplie les poids mot par mot, puis on additionne (les vecteurs étant de longueur 1). Exemple avec des valeurs illustratives :

|Titre|mario|kart|party|zelda|
|---|---|---|---|---|
|Mario Kart|0,6|0,8|0|0|
|Mario Party|0,6|0|0,8|0|
|Zelda|0|0|0|1|

- Mario Kart et Mario Party : 0,6 × 0,6 = **0,36**
- Mario Kart et Zelda : aucun mot commun, donc **0**

**Dans la cellule, NMF ne compare pas les jeux deux par deux.** Il cherche des groupes de mots qui apparaissent souvent ensemble (les thèmes), puis décrit chaque jeu comme un mélange de ces thèmes. Deux jeux qui utilisent des mots liés au même thème se retrouvent dans le même cluster, parfois **sans partager exactement les mêmes mots**.

La limite : tout repose sur les mots. « Football » et « soccer » ne sont rapprochés que s'ils apparaissent avec d'autres mots communs. TF-IDF ne comprend pas le sens.

# Raphael
> et le mot le plus rare aura un chiffre (identifant) proche de 0 ?

# LLM :
Non, il y a deux nombres différents à ne pas confondre :

- **L'identifiant** (numéro de colonne) : avec `TfidfVectorizer`, il suit l'**ordre alphabétique**. Il ne dit rien sur la rareté et n'intervient pas dans la similarité.
- **Le poids** (valeur dans la case) : c'est lui qui reflète l'importance. Plus un mot est rare dans l'ensemble des jeux, plus son poids est **élevé**.

|Mot|Numéro de colonne|Présent dans|Poids|
|---|---|---|---|
|adventure|0|beaucoup de jeux|faible|
|mario|1|peu de jeux|plus élevé|
|zelda|2|très peu de jeux|encore plus élevé|

Un poids de **0** signifie simplement que le mot est **absent** du texte du jeu.

Dans la cellule, les mots extrêmes sont aussi supprimés :

- `min_df=5` retire ceux présents dans moins de 5 jeux (le mot le plus rare n'est donc pas gardé) ;
- `max_df=0.3` retire ceux présents dans plus de 30 % des jeux.