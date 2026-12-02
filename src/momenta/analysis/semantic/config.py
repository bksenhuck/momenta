from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from momenta.analysis.text_filters import default_meta_patterns, default_navigation_patterns
from momenta.core.scoring import NormalizationMethod
from momenta.matching.config import MatchingConfig


class SemanticConfig(BaseModel):
    """Parameters calibrated in docs/experiments/03-embeddings-clustering.md."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    embedder: Literal["sentence-transformers", "hashing"] = "sentence-transformers"
    model: str = "sentence-transformers/paraphrase-multilingual-mpnet-base-v2"
    device: Literal["auto", "cuda", "cpu"] = "auto"
    batch_size: int = Field(default=64, ge=1)
    max_seq_length: int | None = 256
    query_prefix: str = ""  # e.g. "query: " for E5 models
    passage_prefix: str = ""  # e.g. "passage: " for E5 models

    # Preprocessing
    include_replies: bool = True
    min_comment_words: int = Field(default=3, ge=1)
    max_comments: int = Field(default=3000, ge=1)  # most-liked comments first
    # Comments about something outside the episode (suggestions, "faltou X") or
    # navigation cannot be located in the transcript - see analysis/text_filters.py.
    meta_patterns: list[str] = Field(default_factory=default_meta_patterns)
    navigation_patterns: list[str] = Field(default_factory=default_navigation_patterns)

    # Clustering
    algorithm: Literal["agglomerative", "hdbscan"] = "agglomerative"
    distance_threshold: float = Field(default=0.7, gt=0, lt=2)  # aglomerativo (cosseno)
    min_cluster_size: int = Field(default=3, ge=2)
    min_unique_authors: int = Field(default=3, ge=1)
    representative_count: int = Field(default=3, ge=1)
    keyword_count: int = Field(default=5, ge=1)

    matching: MatchingConfig = Field(default_factory=MatchingConfig)
    normalization: NormalizationMethod = NormalizationMethod.LOG_ROBUST
