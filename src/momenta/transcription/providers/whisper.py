"""Local speech recognition with faster-whisper (implements ``SpeechToText``).

Decisions (docs/experiments/02-faster-whisper-gpu.md):
* Audio is decoded with ``ffmpeg`` to 16 kHz mono PCM and handed over as a
  numpy array. This avoids the PyAV path, which is incompatible between faster-whisper
  1.2.1 e PyAV >= 15 (``metadata_errors``).
* CUDA 12 libraries (cuBLAS/cuDNN) are preloaded from the pip packages.
* The model is loaded on demand and reused across videos.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import numpy.typing as npt

from momenta.core.exceptions import ConfigurationError, MomentaError
from momenta.core.interfaces import SpeechRecognition
from momenta.core.models import Transcript, TranscriptSegment, Video
from momenta.infrastructure.logging import get_logger
from momenta.transcription.config import WhisperConfig
from momenta.transcription.providers.cuda_libs import preload_cuda12_libraries

log = get_logger(__name__)
SAMPLE_RATE = 16000


def decode_audio(path: Path) -> npt.NDArray[np.float32]:
    if shutil.which("ffmpeg") is None:
        raise ConfigurationError("ffmpeg not found on PATH (required to decode audio)")
    proc = subprocess.run(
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
            str(SAMPLE_RATE),
            "-",
        ],
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        raise MomentaError(f"failed to decode {path.name}: {proc.stderr.decode()[:300]}")
    return np.frombuffer(proc.stdout, np.int16).astype(np.float32) / 32768.0


class FasterWhisperSTT:
    def __init__(self, config: WhisperConfig) -> None:
        self._cfg = config
        self._model: Any = None
        self._device = ""

    @property
    def name(self) -> str:
        return f"faster-whisper:{self._cfg.model}"

    def _load(self) -> Any:
        if self._model is not None:
            return self._model
        try:
            import ctranslate2
            from faster_whisper import WhisperModel
        except ImportError as exc:  # optional dependency
            raise ConfigurationError(
                "faster-whisper is not installed: pip install 'momenta[transcription]'"
            ) from exc
        preload_cuda12_libraries()
        device = self._cfg.device
        if device == "auto":
            device = "cuda" if ctranslate2.get_cuda_device_count() > 0 else "cpu"
        compute = self._cfg.compute_type
        if compute == "auto":
            compute = "float16" if device == "cuda" else "int8"
        log.info("loading whisper model", extra={"model": self._cfg.model, "device": device})
        self._model = WhisperModel(self._cfg.model, device=device, compute_type=compute)
        self._device = device
        return self._model

    def transcribe(self, audio_path: Path, language: str | None = None) -> SpeechRecognition:
        model = self._load()
        audio = decode_audio(audio_path)
        segments, info = model.transcribe(
            audio,
            language=language or self._cfg.language,
            vad_filter=self._cfg.vad_filter,
            beam_size=self._cfg.beam_size,
        )
        out = [
            TranscriptSegment(
                start=float(s.start), end=float(max(s.start, s.end)), text=s.text.strip()
            )
            for s in segments
        ]
        log.info(
            "transcription completed",
            extra={
                "segments": len(out),
                "language": info.language,
                "audio_s": round(len(audio) / SAMPLE_RATE),
            },
        )
        return SpeechRecognition(out, info.language or language or self._cfg.language)


class AudioDownloader(Protocol):
    def download(self, video: Video) -> Path: ...


class AudioFileTranscriptProvider:
    """Transcribe audio at ``<audio_dir>/<video_id>.<ext>``.

    The file is user-provided or, when a ``downloader`` is given (opt-in), fetched on
    demand; a downloaded file is deleted after transcription unless ``keep_audio``.
    """

    EXTENSIONS = (".wav", ".mp3", ".m4a", ".flac", ".ogg", ".opus", ".webm", ".aac", ".mp4", ".mkv")

    def __init__(
        self,
        directory: Path,
        stt: Any,
        language: str | None = None,
        downloader: AudioDownloader | None = None,
        keep_audio: bool = False,
    ) -> None:
        self._dir = directory
        self._stt = stt
        self._language = language
        self._downloader = downloader
        self._keep_audio = keep_audio

    @property
    def name(self) -> str:
        return "audio"

    def find_audio(self, video_id: str) -> Path | None:
        for ext in self.EXTENSIONS:
            p = self._dir / f"{video_id}{ext}"
            if p.is_file():
                return p
        return None

    def fetch(self, video: Video) -> Transcript | None:
        path = self.find_audio(video.id)
        downloaded = False
        if path is None:
            if self._downloader is None:
                return None
            path = self._downloader.download(video)
            downloaded = True
        try:
            result = self._stt.transcribe(path, self._language)
        finally:
            if downloaded and not self._keep_audio:
                path.unlink(missing_ok=True)
        return Transcript(
            video_id=video.id,
            source="audio",
            language=result.language or self._language,
            model=self._stt.name,
            segments=tuple(sorted(result.segments, key=lambda s: s.start)),
        )
