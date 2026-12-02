"""Embedding clustering and textual representation of topics.

Default algorithm: average-linkage agglomerative with cosine distance and a fixed
threshold (no need to choose k). In a controlled test (exp03b) it beat HDBSCAN on
short, high-dimensional comments (ARI 0.40 vs 0.14). HDBSCAN remains available
through configuration for larger volumes.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import numpy.typing as npt

_STOPWORDS_TEXT = """
a o e é de da do das dos em no na nos nas um uma uns umas que se por para pra pro com
sem como mais mas muito muita muitos muitas ele ela eles elas eu você vc voce vcs nós
isso esse essa este esta aquele aquela aqui ali lá já não nao sim também tambem
foi ser ter tem tá ta to tô está estão era são sao fica ficou vai vou ao aos às
me te lhe meu minha seu sua nosso nossa dele dela quando onde porque pq quem qual
então entao só so até ate sobre depois antes ainda bem tudo todo toda todos todas
the and of to in is it that this for on with was are you be as at have not but
kkk kkkk kkkkk rs hahaha haha episódio episodio video vídeo podcast parte cara gente
"""
STOPWORDS = frozenset(_STOPWORDS_TEXT.split())


def cluster_embeddings(
    embeddings: npt.NDArray[np.float32],
    *,
    algorithm: str,
    distance_threshold: float,
    min_cluster_size: int,
) -> npt.NDArray[np.int64]:
    """Label per point; -1 = noise (cluster smaller than ``min_cluster_size``)."""
    n = len(embeddings)
    if n < min_cluster_size:
        return np.full(n, -1, dtype=np.int64)
    if algorithm == "hdbscan":
        from sklearn.cluster import HDBSCAN

        labels = HDBSCAN(min_cluster_size=min_cluster_size).fit(embeddings).labels_
    else:
        from sklearn.cluster import AgglomerativeClustering

        labels = (
            AgglomerativeClustering(
                n_clusters=None,
                metric="cosine",
                linkage="average",
                distance_threshold=distance_threshold,
            )
            .fit(embeddings)
            .labels_
        )
    labels = np.asarray(labels, dtype=np.int64)
    out = np.full(n, -1, dtype=np.int64)
    next_id = 0
    for lab in sorted(set(labels.tolist())):
        mask = labels == lab
        if lab >= 0 and mask.sum() >= min_cluster_size:
            out[mask] = next_id
            next_id += 1
    return out


def centroid(vectors: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
    c = vectors.mean(axis=0)
    norm = float(np.linalg.norm(c))
    out: npt.NDArray[np.float32] = (c / norm if norm > 0 else c).astype(np.float32)
    return out


def cluster_keywords(cluster_texts: Sequence[str], top_k: int) -> list[list[str]]:
    """c-TF-IDF: each cluster is a document; distinctive terms per cluster."""
    from sklearn.feature_extraction.text import TfidfVectorizer

    if not cluster_texts:
        return []
    vec = TfidfVectorizer(
        stop_words=list(STOPWORDS),
        ngram_range=(1, 2),
        token_pattern=r"(?u)\b[^\W\d_]{3,}\b",
        sublinear_tf=True,
    )
    try:
        m = vec.fit_transform(cluster_texts)
    except ValueError:  # empty vocabulary
        return [[] for _ in cluster_texts]
    terms = np.array(vec.get_feature_names_out())
    out: list[list[str]] = []
    for i in range(m.shape[0]):
        row = m.getrow(i).toarray()[0]
        order = np.argsort(-row)
        words: list[str] = []
        for j in order:
            if row[j] <= 0 or len(words) >= top_k:
                break
            term = str(terms[j])
            if any(term in w or w in term for w in words):
                continue  # avoids 'inteligência' + 'inteligência artificial'
            words.append(term)
        out.append(words)
    return out
