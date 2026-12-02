# Experiment 02 — faster-whisper on the local GPU

**Environment:** RTX 5070 (12 GB, Blackwell), driver 620.73, Python 3.14,
faster-whisper 1.2.1, ctranslate2 4.9.1, torch 2.15 (CUDA 13).

**Audio:** J. F. Kennedy's inaugural address (public domain, a sample from
faster-whisper's tests), repeated 27× → 297 s.

## Problems found (and solved)

1. **`TypeError: open() got an unexpected keyword argument 'metadata_errors'`** —
   faster-whisper 1.2.1 calls `av.open(..., metadata_errors=...)`, removed in
   PyAV 19. *Fix:* decode with `ffmpeg` (16 kHz mono PCM) and hand a numpy array
   to the model (`transcription/providers/whisper.py::decode_audio`). This also
   removes the dependency on PyAV's codecs.
2. **`Library libcublas.so.12 is not found`** — CTranslate2 4.9.1 is built
   against CUDA 12, but torch 2.15 installs only CUDA 13 libraries.
   *Fix:* install `nvidia-cublas-cu12` and `nvidia-cudnn-cu12` via pip and
   preload them with `RTLD_GLOBAL` (`transcription/providers/cuda_libs.py`),
   without `LD_LIBRARY_PATH`.

## Results

| Model | Load | Processing (297 s of audio) | RTF |
|---|---|---|---|
| small (float16) | 0.5 s | 21.5 s | 0.072 |
| large-v3 (float16) | 1.1 s* | 39.3 s | **0.132** |

\* model already cached locally; the first large-v3 download (~3 GB) takes minutes.

* A 1 h episode → ~8 min; a 2.5 h one → ~20 min with large-v3.
* Per-segment timestamps are consistent (~10 s segments aligned to sentences).

## Decision

`large-v3` in float16 on the GPU by default (configurable). On CPU, fall back to
`int8` automatically (`compute_type: auto`); for machines without a GPU,
`whisper.model: small` is recommended.
