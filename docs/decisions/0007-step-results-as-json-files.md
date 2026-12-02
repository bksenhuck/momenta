# ADR 0007 — Step results as JSON files per video

**Status:** accepted · 2026-12-01 · supersedes ADR 0002 (partially)

## Context
Every step of a video (metadata, comments, transcript, Most Replayed, each
criterion, the final ranking) must be saved locally so that the YouTube API is
called only once per piece of data, and so that a separate process (the
cross-episode compilation) can read each video's individual results.

## Decision
* Each step is a class (`extraction/steps.py`) run by `VideoExtractor`.
* Its result is saved to `data/videos/<video_id>/<step>.json` as an envelope
  `{step, version, fingerprint, saved_at, data}`, written atomically (temporary
  file + rename).
* **External** steps are fetched once and refetched only on `--refresh` or when
  their staleness rule says so. **Derived** steps are recomputed when the
  fingerprint changes or with `--force`.
* SQLite keeps only `channels`, `videos` and `stage_runs`. Migration 0002 dropped
  the comment, transcript and artifact tables.

## Alternatives
* Keep everything in SQLite — results are harder to inspect and to reuse from
  other processes, and every model change needs a migration.

## Consequences
Results are human-readable and easy to diff, back up or delete per video
(deleting a file reruns only that step and its dependents). Unreadable or
incompatible files are treated as missing and recomputed.
