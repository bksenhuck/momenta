# ADR 0006 — Agglomerative clustering and confidence with support

**Status:** accepted · 2026-12-01

## Context
Experiment 03b: HDBSCAN on embeddings of short comments (768 dims) reached an ARI
of 0.14; cosine agglomerative clustering, 0.40.

## Decision
* `semantic.algorithm: agglomerative` (cosine, average linkage, threshold 0.7);
  HDBSCAN remains available.
* Match confidence = 0.4·similarity + 0.3·margin + 0.3·support.
* Matches below `min_similarity` or `min_margin` are never forced.
* No LLM in this version. Extension point to validate ambiguous matches
  (intermediate confidence): `TranscriptMatcher`.

## Consequences
Imperfect clusters still produce useful matches when most members agree; generic
or mixed clusters fall into "no match".
