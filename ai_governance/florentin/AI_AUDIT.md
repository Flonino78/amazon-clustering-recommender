# AI output audit — Florentin Léon

Individual evidence for the group report. These incidents came from the assisted workflow. Where the assistant, a library warning or a teammate identified an issue, the attribution below says so. Student sign-off and oral defence are separate from automated verification.

### 1. The first proposed review experiment changed both sides of the comparison

**AI suggestion (10 December).** “Je commencerais par ‘avis → avis’.” The proposed user profile used reviews and each candidate product would also have been represented by its reviews.

**Why it mattered.** This is a legitimate different experiment, but it does not answer the team's question about the BLaIR review-profile model. If BLaIR ranks product titles while TF-IDF ranks product reviews, a difference in scores could come from the candidate text as well as the encoder. Raphaël's subsequent specification exposed the mismatch before this suggestion was implemented.

**Correction and verification.** Keep candidates as titles in both models. Build each user profile from the training reviews associated with their seen interactions. Use the same candidate set and ranking code. Verified all 625,062 train pairs and 94,762 validation pairs and reproduced the published TF-IDF score. A new regression changes held-out review text and checks that IDF, vocabulary, ranks and scores remain identical.

**Limit.** The title-versus-review TF-IDF comparison also changes the IDF fitting corpus. It measures the complete pipeline change; it does not isolate a causal effect of user text alone.

[Model and audit](https://github.com/Flonino78/amazon-clustering-recommender/blob/9c8e610/results/product_clusters/tfidf_reviews_validation.md) · [regression test](https://github.com/Flonino78/amazon-clustering-recommender/blob/9c8e610/tests/test_tfidf_reviews_validation.py).

### 2. A correct-looking README update retained the wrong data fingerprint

**AI output (4 December).** The first shell edit changed paths such as `data/raw/meta_Video_Games.jsonl.gz` to the actual local path. It left the existing metadata size and SHA-256 attached to that new path.

**Why it mattered.** Someone checking the exact input used to reproduce the experiment would reject the local archive against the published fingerprint. A successful script run or a clean `git diff --check` cannot establish data identity.

**Correction and verification.** Compared the actual file size and SHA-256 on disk. The README had 242,753 bytes and a hash beginning CED9696B. The local compressed archive used for the run was 103,609,585 bytes, SHA-256 `d873f4e2f30d235e6975e4a6a1d05bcd6ca5556953618225aceb550943557460`. Updated the table and kept the decompressed interaction CSV's provenance separate. This verifies the local file used, not equivalence to every possible gzip packaging.

[Correction commit](https://github.com/Flonino78/amazon-clustering-recommender/commit/fa1ed41).

### 3. The first validation runbook could contaminate its own Git provenance

**AI workflow (9 December).** The assistant ran two TF-IDF configurations consecutively with the default shared output table. The first evaluation rewrote the already tracked `results/validation_results.csv`. The runner reads Git status when recording a run, so the second result could have been labeled as coming from a dirty working tree even though model code was unchanged.

**Correction and verification.** Preserved the first result separately and restored the committed table before the second run captured its revision. Consolidated the two output rows afterward. An assertion checked all seven aggregate rows had `uncommitted_changes=False`. The local clean source tree `61586b96` was also checked against the tree of published code commit `54a2310`.

**Remaining reproducibility detail.** For future runs use a fresh, ignored results directory with the explicit popularity reference, then consolidate the aggregates after evaluation. Full Python 3.11 results cannot be inferred from a passing model-only regression under 3.11.

[Published validation table](https://github.com/Flonino78/amazon-clustering-recommender/blob/2975615/results/validation_results.csv) · [source-tree provenance](https://github.com/Flonino78/amazon-clustering-recommender/blob/2975615/results/product_clusters/title_tfidf.md).
