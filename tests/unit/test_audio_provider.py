from __future__ import annotations

from pathlib import Path

import pytest

import factories as f
from momenta.core.exceptions import TransientServiceError
from momenta.core.interfaces import SpeechRecognition
from momenta.core.models import TranscriptSegment, Video
from momenta.transcription.config import TranscriptionConfig
from momenta.transcription.providers.whisper import AudioFileTranscriptProvider
from momenta.transcription.service import build_transcription_service


class _FakeSTT:
    name = "fake-stt"

    def __init__(self) -> None:
        self.seen: list[Path] = []

    def transcribe(self, path: Path, language: str | None = None) -> SpeechRecognition:
        assert path.is_file()
        self.seen.append(path)
        return SpeechRecognition([TranscriptSegment(start=0, end=2, text="olá")], "pt")


class _FakeDownloader:
    def __init__(self, directory: Path, fail: bool = False) -> None:
        self.dir, self.fail, self.calls = directory, fail, 0

    def download(self, video: Video) -> Path:
        self.calls += 1
        if self.fail:
            raise TransientServiceError("yt-dlp: unavailable")
        self.dir.mkdir(parents=True, exist_ok=True)
        path = self.dir / f"{video.id}.webm"
        path.write_bytes(b"audio")
        return path


def test_downloads_when_missing_and_deletes_afterwards(tmp_path: Path) -> None:
    dl, stt = _FakeDownloader(tmp_path), _FakeSTT()
    t = AudioFileTranscriptProvider(tmp_path, stt, downloader=dl).fetch(f.video())
    assert t is not None and t.source == "audio" and t.model == "fake-stt"
    assert t.language == "pt"  # the detected language is saved
    assert dl.calls == 1 and not stt.seen[0].exists()


def test_keep_audio_keeps_the_download(tmp_path: Path) -> None:
    stt = _FakeSTT()
    AudioFileTranscriptProvider(
        tmp_path, stt, downloader=_FakeDownloader(tmp_path), keep_audio=True
    ).fetch(f.video())
    assert stt.seen[0].exists()


def test_user_file_wins_and_is_never_deleted(tmp_path: Path) -> None:
    video = f.video()
    own = tmp_path / f"{video.id}.mp3"
    own.write_bytes(b"mine")
    dl = _FakeDownloader(tmp_path)
    AudioFileTranscriptProvider(tmp_path, _FakeSTT(), downloader=dl).fetch(video)
    assert dl.calls == 0 and own.exists()


def test_without_downloader_missing_audio_is_no_data(tmp_path: Path) -> None:
    assert AudioFileTranscriptProvider(tmp_path, _FakeSTT()).fetch(f.video()) is None


def test_download_failure_falls_through_to_next_provider(tmp_path: Path) -> None:
    from fakes import FakeTranscriptProvider
    from momenta.transcription.service import TranscriptionService

    video = f.video()
    audio = AudioFileTranscriptProvider(
        tmp_path, _FakeSTT(), downloader=_FakeDownloader(tmp_path, fail=True)
    )
    captions = FakeTranscriptProvider({video.id: f.transcript([(0, 1, "x")], video_id=video.id)})
    out = TranscriptionService([audio, captions]).transcribe(video)
    assert out.transcript is not None and out.attempts[0].startswith("audio: error")


@pytest.mark.parametrize("enabled", [False, True])
def test_download_is_opt_in(tmp_path: Path, enabled: bool) -> None:
    svc = build_transcription_service(TranscriptionConfig(download_audio=enabled), tmp_path)
    audio = next(p for p in svc._providers if p.name == "audio")
    assert (audio._downloader is not None) is enabled
