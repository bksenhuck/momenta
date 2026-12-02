# ADR 0002 — SQLite + artifacts versioned by fingerprint

**Status:** superseded by [ADR 0007](0007-step-results-as-json-files.md) · 2026-12-01

## Decision (original)
* Source data (videos, comments, transcripts) in relational tables.
* Step outputs as JSON artifacts (`artifacts` table) with `fingerprint` =
  hash(algorithm version + parameters + fingerprints of the inputs).
* A step runs only if the fingerprint changed (or with `--force`). Failures are
  not cached.
* Collection/transcription are redone only explicitly (`--refresh`,
  `transcribe --force`).
* Alembic for migrations; a test makes sure `schema.py` and the migrations match.

## What was kept
Fingerprint-based invalidation, explicit refetching of external data, Alembic,
and SQLite for the channel/video index and the run history.

## What changed
Step results moved from SQLite tables to one JSON file per step and video
(ADR 0007).
