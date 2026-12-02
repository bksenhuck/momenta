# Phase 0 — Technical validation

Each experiment is an isolated script in `experiments/`, reproducible with
`.venv/bin/python experiments/<script>.py`. Outputs go to `experiments/output/`
(not committed). Environment: Linux, Python 3.14, RTX 5070 12 GB, 2026-12-01.

| # | Risk | Script | Result | Decision |
|---|---|---|---|---|
| 1 | Public channel metadata | — (needs a key) | ✅ Exercised in real runs with a key (2026-12-01); the `network` test suite was not run | `tests/integration/test_youtube_live.py` (`network` marker) |
| 2 | Comment collection/pagination | — (needs a key) | ✅ Exercised in real runs (same) | same |
| 3 | Fetching replies | — (needs a key) | ✅ Exercised in real runs (same) | same |
| 4 | Most Replayed | `exp01_most_replayed.py` | ✅ Feasible via the public page (yt-dlp), 100 points/video, ~1.4 s | Implemented, **opt-in** ([01](01-most-replayed.md), ADR 0004) |
| 5 | Transcripts / allowed audio | `exp01`, `exp04` | ✅ Automatic captions available via the public page; official API not viable | User file/audio + opt-in captions (ADR 0003) |
| 6 | faster-whisper on the GPU | `exp02_faster_whisper_gpu.py` | ✅ large-v3 RTF 0.13 (after 2 environment fixes) | Default `large-v3`/float16 ([02](02-faster-whisper-gpu.md), ADR 0005) |
| 7 | Multilingual embeddings | `exp03_embeddings_clustering.py` | ✅ mpnet-multilingual best separates real matches from forced ones | Default model ([03](03-embeddings-clustering.md)) |
| 8 | Comment clustering | `exp03b_clustering_variants.py` | ⚠ HDBSCAN weak on short texts (ARI 0.14); cosine agglomerative 0.40 | Agglomerative by default + confidence with support (ADR 0006) |
| — | Partial integration on a real video | `exp04_real_video_partial.py` | ✅ captions + replay + ranking with missing criteria + reports | — |
