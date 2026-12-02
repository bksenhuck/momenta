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

Momenta **does not download audio from YouTube**.

## Consequences
Without a transcript, the semantic criterion is `unavailable`, the weights are
redistributed and the report records what was compromised.
