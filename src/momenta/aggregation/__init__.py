"""Criteria consolidation, final scoring and ranking."""

from momenta.aggregation.config import AggregationConfig
from momenta.aggregation.consolidation import Consolidator, MomentGroup
from momenta.aggregation.ranker import MomentRanker

__all__ = ["AggregationConfig", "Consolidator", "MomentGroup", "MomentRanker"]
