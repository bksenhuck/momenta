"""Experiment 03b - Clustering variants over comment embeddings.

exp03 showed HDBSCAN directly on 768 dimensions with a low ARI (0.14). Hypothesis:
the curse of dimensionality with few points flattens the densities. Variants:

* hdbscan_euclid: baseline (normalized vectors).
* hdbscan_cosine_precomputed: precomputed cosine distance matrix.
* pca{k}_hdbscan: PCA reduction to k dimensions before HDBSCAN.
* agglo_cos_{t}: agglomerative (average linkage, cosine) with distance threshold t,
  dropping clusters < min_size as noise.

Usage:
    .venv/bin/python experiments/exp03b_clustering_variants.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from exp03_embeddings_clustering import COMMENTS  # type: ignore[import-not-found]
from sentence_transformers import SentenceTransformer
from sklearn.cluster import HDBSCAN, AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score

MODEL = "sentence-transformers/paraphrase-multilingual-mpnet-base-v2"
MIN_SIZE = 3
OUT = Path(__file__).parent / "output"


def drop_small(labels: np.ndarray, min_size: int) -> np.ndarray:
    out = labels.copy()
    for lab in set(labels):
        if lab >= 0 and (labels == lab).sum() < min_size:
            out[labels == lab] = -1
    return out


def main() -> None:
    texts, labels = [], []
    for label, cs in COMMENTS.items():
        texts += cs
        labels += [label] * len(cs)
    generic = [i for i, lab in enumerate(labels) if lab == "_generico"]
    emb = SentenceTransformer(MODEL, device="cuda").encode(texts, normalize_embeddings=True)
    dist = np.clip(1 - emb @ emb.T, 0, 2)

    variants: dict[str, np.ndarray] = {
        "hdbscan_euclid": HDBSCAN(min_cluster_size=MIN_SIZE).fit(emb).labels_,
        "hdbscan_cosine_precomputed": HDBSCAN(min_cluster_size=MIN_SIZE, metric="precomputed")
        .fit(dist.astype(np.float64))
        .labels_,
    }
    for k in (5, 10, 15):
        red = PCA(n_components=k, random_state=0).fit_transform(emb)
        variants[f"pca{k}_hdbscan"] = HDBSCAN(min_cluster_size=MIN_SIZE).fit(red).labels_
    for t in (0.5, 0.6, 0.7, 0.75):
        lab = (
            AgglomerativeClustering(
                n_clusters=None, metric="cosine", linkage="average", distance_threshold=t
            )
            .fit(emb)
            .labels_
        )
        variants[f"agglo_cos_{t}"] = drop_small(lab, MIN_SIZE)

    results = []
    for name, lab in variants.items():
        r = {
            "variant": name,
            "clusters": len({x for x in lab if x >= 0}),
            "ari": round(float(adjusted_rand_score(labels, lab)), 3),
            "generic_as_noise": round(float(np.mean([lab[i] == -1 for i in generic])), 3),
            "noise_total": int((lab == -1).sum()),
        }
        results.append(r)
        print(json.dumps(r))
    (OUT / "exp03b_results.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
