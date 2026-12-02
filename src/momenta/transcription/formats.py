"""Transcript/subtitle format parsers -> ``TranscriptSegment``.

Supports JSON (a list of ``{start, end, text}`` or ``{"segments": [...]}``),
WebVTT, SRT and json3 (YouTube's caption format).
"""

from __future__ import annotations

import html
import json
import re
from typing import Any

from momenta.core.models import TranscriptSegment

_TS = r"(?:(\d+):)?(\d{1,2}):(\d{2})[.,](\d{1,3})"
_CUE = re.compile(rf"{_TS}\s*-->\s*{_TS}")
_TAG = re.compile(r"<[^>]+>")


def _secs(h: str | None, m: str, s: str, ms: str) -> float:
    return int(h or 0) * 3600 + int(m) * 60 + int(s) + int(ms.ljust(3, "0")) / 1000


def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", html.unescape(_TAG.sub("", text))).strip()


def _finalize(segments: list[TranscriptSegment]) -> list[TranscriptSegment]:
    """Sort, drop empty segments and consecutive repetitions ('rolling' captions)."""
    out: list[TranscriptSegment] = []
    for seg in sorted(segments, key=lambda s: s.start):
        if not seg.text:
            continue
        if out and seg.text == out[-1].text:
            prev = out[-1]
            out[-1] = TranscriptSegment(
                start=prev.start, end=max(prev.end, seg.end), text=prev.text
            )
            continue
        if out and seg.text.startswith(out[-1].text) and seg.start - out[-1].start < 10:
            # rolling cue that accumulates the previous line: keep only the addition
            novel = seg.text[len(out[-1].text) :].strip()
            if not novel:
                continue
            out.append(TranscriptSegment(start=seg.start, end=seg.end, text=novel))
            continue
        out.append(seg)
    return out


def parse_cues(content: str) -> list[TranscriptSegment]:
    """WebVTT or SRT."""
    segments: list[TranscriptSegment] = []
    blocks = re.split(r"\n\s*\n", content.replace("\r\n", "\n").strip())
    for block in blocks:
        lines = block.split("\n")
        for i, line in enumerate(lines):
            m = _CUE.search(line)
            if m:
                g = m.groups()
                start, end = _secs(*g[:4]), _secs(*g[4:])
                text = _clean(" ".join(lines[i + 1 :]))
                segments.append(TranscriptSegment(start=start, end=max(start, end), text=text))
                break
    return _finalize(segments)


def parse_json_segments(content: str) -> list[TranscriptSegment]:
    data: Any = json.loads(content)
    items = data.get("segments", []) if isinstance(data, dict) else data
    return _finalize(
        [
            TranscriptSegment(
                start=float(it["start"]), end=float(it["end"]), text=str(it["text"]).strip()
            )
            for it in items
        ]
    )


def parse_json3(content: str) -> list[TranscriptSegment]:
    """YouTube's json3 caption format (events with ``tStartMs``/``segs``)."""
    data = json.loads(content)
    raw: list[tuple[float, float, str]] = []
    for ev in data.get("events", []):
        segs = ev.get("segs")
        if not segs or ev.get("aAppend"):
            continue
        text = _clean("".join(s.get("utf8", "") for s in segs))
        if not text:
            continue
        start = ev.get("tStartMs", 0) / 1000
        raw.append((start, start + ev.get("dDurationMs", 0) / 1000, text))
    raw.sort()
    segments: list[TranscriptSegment] = []
    for i, (start, end, text) in enumerate(raw):
        # automatic caption events overlap; cut at the start of the next one
        nxt = raw[i + 1][0] if i + 1 < len(raw) else end
        segments.append(TranscriptSegment(start=start, end=max(start, min(end, nxt)), text=text))
    return _finalize(segments)


def merge_short_segments(
    segments: list[TranscriptSegment], min_duration: float = 4.0, max_duration: float = 15.0
) -> list[TranscriptSegment]:
    """Merge very short segments (1-2 s captions) into readable blocks.

    Keeps temporal granularity (never exceeds ``max_duration``).
    """
    out: list[TranscriptSegment] = []
    for seg in segments:
        if out:
            prev = out[-1]
            if prev.end - prev.start < min_duration and seg.end - prev.start <= max_duration:
                out[-1] = TranscriptSegment(
                    start=prev.start, end=max(prev.end, seg.end), text=f"{prev.text} {seg.text}"
                )
                continue
        out.append(seg)
    return out
