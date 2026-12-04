# ADR 0003 — Transcript sources

**Status:** accepted · 2026-12-01

## Context
The official API (`captions.download`) requires OAuth from the video owner — not
viable for third-party channels. Downloading audio from YouTube violates its
Terms of Service.

## Decision
A provider chain (`transcription.providers`); the first one with data wins:
1. `file` — a user-provided transcript (`data/transcripts/<id>.json|vtt|srt`).
2. `audio` — user-provided audio (`data/audio/<id>.*`) → faster-whisper.
3. `youtube_captions` — public captions via yt-dlp, **opt-in**
   (`enable_youtube_captions: false` by default), with the same caveats as ADR 0004.

Momenta **does not download audio from YouTube** by default.

### Amendment · 2026-12-04 — opt-in audio download
Public captions turned out to be a poor transcript for the reports: automatic
tracks have no punctuation and mask profanity as `[ __ ]`, which leaks into the
excerpts and titles. The owner chose to allow, **opt-in**, downloading the
audio-only stream with yt-dlp so the `audio` provider can run Whisper:

* `transcription.download_audio: false` by default; turned on only in
  `configs/local.yaml`.
* Only when no user-provided file exists; best audio-only stream, no re-encoding.
* The file is deleted after transcription unless `keep_audio: true`.
* A download failure is not fatal: the chain falls through to captions.

This **conflicts with YouTube's Terms of Service**; the risk is accepted by the
project owner for local use and must be reconsidered before any shared/production use.

## Consequences
Without a transcript, the semantic criterion is `unavailable`, the weights are
redistributed and the report records what was compromised.
