# ADR 0005 — Decoding via ffmpeg and CUDA 12 libraries via pip

**Status:** accepted · 2026-12-01

## Context
Experiment 02: faster-whisper 1.2.1 is incompatible with PyAV 19
(`metadata_errors`), and CTranslate2 4.9.1 requires `libcublas.so.12`, while the
current torch ships only CUDA 13.

## Decision
* Decode audio with `ffmpeg` to float32 16 kHz PCM and hand the array to the model.
* Preload `nvidia-cublas-cu12`/`nvidia-cudnn-cu12` (pip) with `RTLD_GLOBAL`.

## Consequences
`ffmpeg` becomes a system requirement for the audio provider (checked by
`momenta doctor`). Revisit when CTranslate2 publishes CUDA 13 wheels.
