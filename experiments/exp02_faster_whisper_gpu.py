"""Experiment 02 - faster-whisper on the local GPU.

Question: does faster-whisper (CTranslate2) run on this machine's GPU? What is the
real-time factor (RTF = processing time / audio duration) per model?

Audio: a public-domain clip (J. F. Kennedy's inaugural address, 11 s) used in
faster-whisper's own tests, repeated N times with ffmpeg to measure
throughput over ~5 minutes of speech.

Usage:
    .venv/bin/python experiments/exp02_faster_whisper_gpu.py [model ...]
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

OUT = Path(__file__).parent / "output"
SAMPLE_URL = "https://github.com/SYSTRAN/faster-whisper/raw/master/tests/data/jfk.flac"


def prepare_audio() -> Path:
    OUT.mkdir(exist_ok=True)
    clip = OUT / "jfk.flac"
    long = OUT / "jfk_x27.wav"
    if not clip.exists():
        urllib.request.urlretrieve(SAMPLE_URL, clip)
    if not long.exists():
        subprocess.run(
            ["ffmpeg", "-loglevel", "error", "-stream_loop", "26", "-i", str(clip), str(long)],
            check=True,
        )
    return long


def audio_duration(path: Path) -> float:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
        capture_output=True,
        text=True,
        check=True,
    )
    return float(out.stdout.strip())


def decode(path: Path) -> np.ndarray:
    """Decode via ffmpeg -> float32 16 kHz mono PCM (avoids PyAV; see ADR 0005)."""
    raw = subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-loglevel",
            "error",
            "-i",
            str(path),
            "-f",
            "s16le",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-",
        ],
        capture_output=True,
        check=True,
    ).stdout
    return np.frombuffer(raw, np.int16).astype(np.float32) / 32768.0


def run(model_name: str, audio: Path) -> dict[str, object]:
    from faster_whisper import WhisperModel

    from momenta.transcription.providers.cuda_libs import preload_cuda12_libraries

    preload_cuda12_libraries()
    t0 = time.perf_counter()
    model = WhisperModel(model_name, device="cuda", compute_type="float16")
    load_s = time.perf_counter() - t0
    t1 = time.perf_counter()
    segments, info = model.transcribe(decode(audio), language="en", vad_filter=True)
    segs = list(segments)
    proc_s = time.perf_counter() - t1
    dur = audio_duration(audio)
    return {
        "model": model_name,
        "load_s": round(load_s, 1),
        "audio_s": round(dur, 1),
        "process_s": round(proc_s, 1),
        "rtf": round(proc_s / dur, 4),
        "segments": len(segs),
        "first_segments": [(round(s.start, 2), round(s.end, 2), s.text) for s in segs[:3]],
        "language": info.language,
    }


def main() -> None:
    audio = prepare_audio()
    models = sys.argv[1:] or ["small", "large-v3"]
    results = []
    for m in models:
        try:
            r = run(m, audio)
        except Exception as exc:
            r = {"model": m, "error": repr(exc)}
        results.append(r)
        print(json.dumps(r, indent=2, ensure_ascii=False), flush=True)
    (OUT / "exp02_results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
