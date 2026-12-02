# Momenta architecture

## Overview

A modular architecture inspired by *Ports and Adapters*: the domain (`core`)
defines models and ports; concrete adapters (YouTube Data API, SQLite, JSON
files, faster-whisper, yt-dlp, sentence-transformers) implement the ports; the
application layer (`extraction` + `pipeline`) runs the steps.

```
                 ┌──────────────────── cli (Typer) ────────────────────┐
                 │ analyze · collect · transcribe · analyze-* · status │
                 │ aggregate · report · consolidate · evaluate · doctor│
                 └───────────────────────────┬─────────────────────────┘
                                             │
                 ┌────────────── pipeline (application) ───────────────┐
                 │ Pipeline: video selection (channel / ids), loaders  │
                 │ PipelineContext (composition root)                  │
                 └───────────────────────────┬─────────────────────────┘
                                             │
                 ┌──────────────────── extraction ─────────────────────┐
                 │ VideoExtractor: runs the Steps of one video         │
                 │ Step classes · VideoStore (data/videos/<id>/*.json) │
                 └──┬──────────┬──────────┬──────────┬──────────┬──────┘
                    │          │          │          │          │
   ingestion   transcription  analysis  matching  aggregation  compilation ──► reporting
   (YouTube    (file/audio/   (4 crit.)            (moments of  (best moments   (HTML/JSON/CSV)
    API)        captions)                           one video)   across videos)

   storage (SQLAlchemy + Alembic): channel/video index and run history
                                             │
                 ┌──────────────────── core (domain) ──────────────────┐
                 │ models · interfaces (ports) · scoring · exceptions  │
                 │ — no infrastructure dependencies                    │
                 └─────────────────────────────────────────────────────┘
```

## Steps of one video

Each step is a class in `extraction/steps.py` and saves its result to
`data/videos/<video_id>/<step>.json`:

```
metadata -+- comments ---+- timestamps -+
          +- transcript -+- semantic ---+- engagement -+
          +- heatmap ------ replay ---------------------+- moments
```

* **metadata, comments** — YouTube Data API v3: channel → uploads playlist →
  videos → `commentThreads` → `comments` (replies beyond the 5 embedded ones).
* **transcript** — first provider that returns data: user file → local audio
  (faster-whisper) → public captions (opt-in).
* **heatmap** — Most Replayed curve (opt-in, yt-dlp).
* **timestamps / semantic / replay** — independent of each other.
* **engagement** — intensity over the comment groups that timestamps and
  semantic located in time (consumes only `CandidateMoment.comment_ids`).
* **moments** — merges overlapping candidates into moments and ranks them
  (`AnalysisResult`).

`VideoExtractor.extract(video, until=..., offline=...)` runs only the
dependency closure of `until`. `offline=True` (single-criterion commands) never
contacts an external source; it only reads saved files.

After the per-video extraction, **compilation** (`momenta consolidate`) reads the
`moments` results of N videos and builds the cross-episode ranking with a
duration budget (see `scoring.md` §6).

## Contracts

Every analyzer returns a `CriterionResult` (status + `CandidateMoment`s). A
`CandidateMoment` has: video, criterion, interval, raw score, normalized score
[0,1], confidence, evidence count, supporting comment ids, justification,
algorithm version and the typed evidence (discriminated union
`TimestampEvidence | SemanticCluster | EngagementEvidence | ReplayEvidence`).

Ranking consumes only that contract. The tests in `tests/contract/` make sure
every analyzer and every implementation of each port honors it.

Models are immutable (`frozen=True`, collections as `tuple`), validated by
Pydantic and JSON-serializable (step files and JSON reports).

## Ports (core/interfaces)

| Port | Implementations |
|---|---|
| `YouTubeGateway` | `YouTubeDataApiClient` (httpx) · `FakeGateway` (tests) |
| `TranscriptProvider` | `FileTranscriptProvider` · `AudioFileTranscriptProvider` · `YouTubeCaptionsProvider` |
| `SpeechToText` | `FasterWhisperSTT` |
| `Embedder` | `SentenceTransformerEmbedder` · `HashingEmbedder` (tests) |
| `ReplayProvider` | `YtDlpReplayProvider` · `FakeReplayProvider` (tests) |
| Repositories (`Channel/Video/Run`) | `SqlRepository` |

## Persistence and reprocessing

* **Step results**: one JSON file per step and video (`VideoStore`), an envelope
  `{step, version, fingerprint, saved_at, data}` written atomically
  (temporary file + rename). See ADR 0007.
* **SQLite** (SQLAlchemy 2.0, schema versioned by Alembic, migrations applied
  automatically): `channels`, `videos` (the index used to select episodes) and
  `stage_runs` (run history: status, duration, records, error).

Two kinds of steps:

* **External** (metadata, comments, transcript, heatmap): fetched **once**. The
  source is contacted again only with `--refresh` (transcript: `transcribe
  --force`), when `collection.refresh_after_hours` expires (comments), or when a
  saved "no curve yet" heatmap is older than `replay.retry_missing_after_hours`.
* **Derived** (timestamps, semantic, engagement, replay, moments): recomputed only
  when the **fingerprint** changes or with `--force`. Fingerprint = hash of
  (algorithm version + step parameters + fingerprints of the inputs).

| Change | Steps rerun |
|---|---|
| a criterion weight | only `moments` |
| a timestamps parameter | `timestamps` (+ `engagement`/`moments` if candidates change) |
| embedding model | `semantic` → `engagement` → `moments` |
| new collection (`--refresh`) | everything that depends on comments |
| algorithm version (`VERSION`) | the step and its dependents |

Failures are not saved.

## Resilience

* An analyzer fails → criterion `FAILED`; weights are redistributed and the
  video is still ranked.
* A video fails → the others go on.
* Quota exhausted → collection stops; videos with saved comments go on.
* An external source fails → the previously saved file is used, if any.
* Transient errors (429/5xx/network) → retry with exponential backoff + jitter.
* `momenta status` shows the latest run of each step per video.

## Deviations from the suggested structure

* `pipeline/` and `extraction/` (new): the application layer. Without them,
  orchestration/caching would leak into the CLI or the domain.
* `compilation/` (new): cross-episode ranking.
* `evaluation/` (new): phase 10 calibration (`momenta evaluate`).
* `ingestion/comments` and `ingestion/metadata` were merged into
  `ingestion/youtube` — both are the same adapter for the same API.
* No Pandas/Polars: CSV via the stdlib `csv` module; the volume does not justify
  the dependency.
* `storage/schema.py` holds the ORM models; `storage/migrations/` the migrations.
