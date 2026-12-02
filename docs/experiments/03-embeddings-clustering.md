# Experiment 03 — Embeddings, clustering and transcript matching

**Data:** synthetic and controlled, in Portuguese: 5 transcript excerpts (AI,
finance, health, childhood, football), 24 topical comments that do *not* repeat
the excerpt word for word, 6 generic comments ("melhor episódio!").

## 3a — Models (`exp03_embeddings_clustering.py`)

| Model | Comment→excerpt accuracy | Correct sim. (centroid, min.) | Generic sim. (centroid) | Min. margin (correct) | Generic margin |
|---|---|---|---|---|---|
| paraphrase-multilingual-mpnet-base-v2 | 0.958 | 0.644 | 0.385 | **0.373** | 0.161 |
| multilingual-e5-base | 0.917 | 0.860 | 0.840 | 0.009 | 0.000 |
| BAAI/bge-m3 | 0.958 | 0.664 | 0.541 | 0.155 | 0.023 |

* E5 squeezes every similarity into 0.80–0.86: no threshold can separate real
  matches from forced ones.
* **mpnet** has the widest separation (correct ≥ 0.64 vs generic 0.39; margin
  ≥ 0.37 vs 0.16) → the thresholds `min_similarity=0.45`, `min_margin=0.05` have
  room to spare.
* bge-m3 is competitive and accepts long texts (8k tokens); it remains a
  configurable alternative for transcripts with larger windows.

**Decision:** `paraphrase-multilingual-mpnet-base-v2` by default; `max_seq_length=256`.

## 3b — Clustering (`exp03b_clustering_variants.py`, mpnet embeddings)

| Variant | Clusters | ARI | Generic as noise |
|---|---|---|---|
| HDBSCAN (euclidean, normalized vectors) | 2 | 0.141 | 0% |
| HDBSCAN (precomputed cosine) | 2 | 0.141 | 0% |
| PCA-15 + HDBSCAN | 4 | 0.190 | 67% |
| Cosine agglomerative, threshold 0.70 | 6 | 0.395 | 50% |
| Cosine agglomerative, threshold 0.75 | 5 | **0.420** | 0% |

* Comments are short and the space has 768 dimensions: densities flatten out and
  HDBSCAN lumps almost everything into a few groups.
* No variant is excellent — unsupervised clustering of short comments is
  inherently noisy.

**Decisions:**
1. Agglomerative (cosine, average linkage, threshold 0.7) by default; HDBSCAN
   available through configuration (`semantic.algorithm`).
2. Match confidence includes **support**: the share of members whose own best
   window agrees with the centroid's. Since per-comment retrieval is 96% right,
   this penalizes mixed clusters.
3. Clusters of generic comments fail the margin and end up as "no match".

## Limitations

* Small synthetic data: thresholds must be revisited with real episodes during
  calibration (phase 10).
* 45 s transcript windows; long excerpts can dilute similarity.
