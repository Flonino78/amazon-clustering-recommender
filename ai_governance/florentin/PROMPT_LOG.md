# Prompt log — Florentin Léon

Individual working notes for the Amazon Video Games project, 9–10 December 2026. ChatGPT/Codex assisted with implementation, execution, interpretation and drafting these notes. Quoted French messages below are the student's actual words. The surrounding constraints came from the team's integration guide or subsequent discussion; they were not all present in the short prompts.

### 1. Product K-Means and integration — 9 December

> aide moi à faire ma partie pour le week 3, à push sur le repo et à vérifier que mon travail de la week 2 est bien merged

Context: Florentin had supplied Raphaël's evaluation guide. Fit on training data, align matrix rows by parent ASIN, rank the shared candidates, exclude seen items and compare against popularity on validation using a paired user bootstrap.

AI contribution: implemented product clustering and the ranking rule, ran the evaluator and proposed comparing 10, 20 and 40 clusters plus a 20-cluster ablation without popularity in the clustering distance. The grid was an implementation choice by the assistant. The ranking still uses training popularity in the ablation.

Checks performed: reproduced the reference (2.6783% HitRate@10), checked that all 94,762 validation users received ten recommendations, and tested alignment on reordered product IDs. With 20 clusters, HitRate increased by 0.0475 percentage points; the NDCG difference interval included zero. These were validation runs on Python 3.14.6. A separate model regression passed on Python 3.11.

Evidence: [model, configurations and validation report](https://github.com/Flonino78/amazon-clustering-recommender/blob/cb53995/results/product_clusters/README.md).

### 2. Title TF-IDF — 9 December

> je fais le tf idf

Context: the team was dividing responsibility for a lexical recommender and a neural comparator. The immediate task was a title-based recommender. The original processed CSV contained product attributes but omitted the title.

AI contribution: extended the catalogue builder to retain titles, implemented unigram and unigram-plus-bigram profiles, and ranked unseen candidates by cosine similarity. Vocabulary was fitted on training-product titles. Training popularity and then item ID break ties.

Checks performed: a test uses a metadata-only item with its own term and verifies that the term is absent from the fitted vocabulary. It also checks seen-item exclusion and cold-start ranking. Unigram coverage was 84.42% versus 0.08% for popularity, while its HitRate was 2.6287% versus 2.6783%. Coverage measures catalogue reach; these scores do not establish greater accuracy.

Evidence: [implementation](https://github.com/Flonino78/amazon-clustering-recommender/blob/2975615/src/models/title_tfidf.py) and [validation](https://github.com/Flonino78/amazon-clustering-recommender/blob/2975615/results/product_clusters/title_tfidf.md).

### 3. Review-text comparator — 10 December

> peut on faire un tf idf sur les reviews aussi ?

The initial AI suggestion included comparing reviews to reviews. Raphaël subsequently specified the controlled comparison in a message forwarded by Florentin: “produits = titre (comme title_tfidf), utilisateur = ses reviews du train uniquement.” The TF-IDF vocabulary/IDF uses training-product titles and training reviews. The reference model and shared ranking code were supplied by Raphaël.

AI contribution for Florentin: reviewed the supplied implementation, reproduced the evaluation independently and added a held-out-text regression test. Verified exact train/validation user–item pair sets in the supplied parquet. Changing validation text in the test left vocabulary, IDF, ranks and scores identical. The file had no timestamps, so timestamp matching could not be independently checked from that file.

Outcome: reproduced 1.0057% HitRate@10 and 0.5259% NDCG@10 for review profiles. The final test was not used. No review text or user IDs are included in these notes.

Evidence: [validation audit and paired comparison](https://github.com/Flonino78/amazon-clustering-recommender/blob/9c8e610/results/product_clusters/tfidf_reviews_validation.md).
