"""Matching between evidence (semantic clusters) and transcript excerpts."""

from momenta.matching.config import MatchingConfig
from momenta.matching.transcript_matcher import (
    MatchOutcome,
    TranscriptMatcher,
    TranscriptWindow,
    build_windows,
)

__all__ = [
    "MatchOutcome",
    "MatchingConfig",
    "TranscriptMatcher",
    "TranscriptWindow",
    "build_windows",
]
