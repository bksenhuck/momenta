"""Criterion 2 - semantic clustering of comments."""

from momenta.analysis.semantic.analyzer import SemanticAnalyzer
from momenta.analysis.semantic.config import SemanticConfig
from momenta.analysis.semantic.embedders import HashingEmbedder, SentenceTransformerEmbedder

__all__ = ["HashingEmbedder", "SemanticAnalyzer", "SemanticConfig", "SentenceTransformerEmbedder"]
