# Discussion avec l'IA : le choix de k et la grid search (K-Means clients)

Auteur : Pierre-Louis LACORDE. Outil : Claude Code. Les prompts sont reformulés à partir de mes messages (originaux en bas de page), et les réponses de l'IA sont résumées.

---

## 1. Comment a-t-on choisi k ? (10 décembre)

> Explique-moi comment tu a trouver le k du K-Means (100), comment tu as réglé les hyperparamètres, si tu as fait une cross validation et quel métrique tu as utilisée.

**Réponse de l'IA.** Le K-Means clients utilise **k = 50**, pas 100. Avec les plateformes détaillées :

| k | 2 | 5 | 10 | 20 | **50** | 100 | 200 |
|---|---:|---:|---:|---:|---:|---:|---:|
| HitRate@10 (%) | 2,71 | 2,80 | 3,24 | 3,70 | **4,07** | 4,04 | 4,03 |
| NDCG@10 (%) | 1,47 | 1,47 | 1,67 | 1,89 | **2,13** | 2,10 | 2,11 |

- Le score monte jusqu'à 50, puis stagne. À score proche, on prend le plus petit k.
- La silhouette préfère k = 2, qui ne bat presque pas la popularité. On ne l'a donc pas utilisée pour choisir.
- Pas de validation croisée : on découpe dans le temps (entraînement, validation, test).

---

## 2. La grid search (10 décembre)

> Fais une grid search sur les poids du modèle hybride, entre les produit et les clients, pour avoir les meilleur resultats.

**Réponse de l'IA.** Elle a testé **270 combinaisons** sur le modèle hybride :

| Réglage | Valeurs testées | Meilleur |
|---|---|---:|
| Poids du modèle client | 15 valeurs, de 0 à 1 | 0,60 |
| Groupes du K-Means clients | 50, 100 | 100 |
| Groupes du K-Means produits | 10, 20, 40 | 10 |
| Produits pris dans chaque liste | 20, 50, 100 | 50 |

Résultat sur la validation : **4,26 %** contre 4,07 % pour le K-Means clients seul. Les réglages ont été choisis sur une moitié des clients et vérifiés sur l'autre : le gain est de +0,17 point.

---

## Une grid search serait-elle pertinente pour le K-Means clients seul ?

**Oui, mais le gain attendu est petit.**

- Ce qu'on a testé : le nombre de groupes, et famille contre détail.
- Ce qu'on n'a jamais réglé : le nombre de plateformes gardées (15) et le poids du prix et du nombre d'avis (1).
- Une grid search croiserait ces quatre réglages et pourrait trouver une meilleure combinaison.
- Mais entre k = 50 et k = 200 le score ne bouge presque pas : il ne faut pas attendre un grand bond.

---

## Les erreurs repérées

| Erreur | De qui | Correction |
|---|---|---|
| Dans mon prompt, je parlais de k = 100 | Moi | Le K-Means clients utilise 50 ; le 100 vient de l'hybride après la grid search |
| L'IA avait cité la PS5 en exemple de plateforme | L'IA | La PS5 n'est pas dans les 15 plateformes retenues |

---

## Prompts originaux (copiés tels quels, 10 décembre)

1. > explique moi coment t'as trouvel e k du kmeans 100 et comment l'hyperarpamtage,el parametrage t'a sfiat cross val quelle mertique […]

2. > GRID searhc sur les weight du hybridie modele, sur produit et cleint pour avori ez meilerus resultats

---

## À dire à l'oral

> « J'ai demandé à l'IA comment choisir le nombre de groupes. On a testé de 2 à 200 sur la validation : le score monte jusqu'à 50 puis stagne, donc on a gardé 50. La grid search, on l'a faite sur l'hybride, avec 270 combinaisons. Sur le K-Means clients seul, elle serait utile pour régler le poids du prix et le nombre de plateformes, qu'on n'a jamais testés. »
