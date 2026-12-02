# ADR 0001 — Ports and Adapters with an explicit application layer

**Status:** accepted · 2026-12-01

## Context
Unstable external integrations (YouTube, yt-dlp, ML models) and four criteria
that need to evolve independently.

## Decision
* `core` holds immutable models, ports (`Protocol`) and scoring rules, with no
  infrastructure dependencies.
* Every analyzer produces the same contract (`CriterionResult`/`CandidateMoment`).
* `extraction/` runs a video's steps, saving and reusing their results;
  `pipeline/` selects videos and wires everything together. `PipelineContext` is
  the *composition root* and accepts injected test doubles.

## Alternatives
* Independent scripts per step — rejected (duplication, no contracts).
* An orchestration framework (Prefect/Dagster) — excessive for a local MVP.

## Consequences
Analyzers and adapters are replaceable and testable in isolation; ranking knows
nothing about the details of any criterion.
