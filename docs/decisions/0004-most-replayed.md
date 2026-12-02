# ADR 0004 — Most Replayed (and public captions) as an opt-in unofficial source

**Status:** accepted · 2026-12-01

## Context
Experiment 01 showed that the Most Replayed curve is available on the public
page via yt-dlp (100 points, no authentication). It does not exist in the
official API.

## Decision
* Implement the criterion, but **off by default** (`replay.enabled: false`).
  Turn it on with `replay.enabled: true` in the config or `--heatmap` on the CLI.
* The provider (`analysis/replay/provider.py`) is isolated from the analyzer: if
  extraction breaks, only it changes; failures become a `failed` criterion and
  the weights are redistributed.
* One request per video, saved locally; no media download; no circumvention of
  authentication, DRM or access controls.
* A saved "no curve yet" answer expires after `retry_missing_after_hours`
  (default 24 h), because YouTube only shows the curve once a video has enough
  views. A saved curve never expires (only `--refresh`).

## Risks
* YouTube's Terms of Service restrict automated access outside the API. Turning
  this on is up to the operator, aware of that.
* Site changes can break the source without notice.
* Resolution of ~duration/100: a signal for regions, not precise peaks.
* The curve is normalized per video (peak = 1): it gives the shape of the
  audience's attention, not replay counts. Cross-episode comparisons rely on an
  estimate (views × share of the curve), see `scoring.md` §6.
