from __future__ import annotations

import json

from momenta.transcription.formats import (
    merge_short_segments,
    parse_cues,
    parse_json3,
    parse_json_segments,
)

VTT = """WEBVTT

00:00:01.000 --> 00:00:04.000
Olá <c>pessoal</c>

00:00:04.000 --> 00:00:07.500
bem-vindos ao programa

00:00:07.500 --> 00:00:09.000
bem-vindos ao programa
"""

SRT = """1
00:00:01,000 --> 00:00:03,000
Primeira fala

2
01:02:03,500 --> 01:02:05,000
Fala depois de uma hora
"""


def test_vtt_strips_tags_and_dedups() -> None:
    segs = parse_cues(VTT)
    assert [s.text for s in segs] == ["Olá pessoal", "bem-vindos ao programa"]
    assert segs[1].end == 9.0


def test_srt_hours() -> None:
    segs = parse_cues(SRT)
    assert segs[1].start == 3723.5


def test_json_formats() -> None:
    a = parse_json_segments(json.dumps([{"start": 0, "end": 2, "text": " oi "}]))
    b = parse_json_segments(json.dumps({"segments": [{"start": 0, "end": 2, "text": "oi"}]}))
    assert a == b and a[0].text == "oi"


def test_json3_overlapping_events_are_trimmed() -> None:
    data = {
        "events": [
            {"tStartMs": 0, "dDurationMs": 5000, "segs": [{"utf8": "primeira"}]},
            {"tStartMs": 2000, "dDurationMs": 5000, "aAppend": 1, "segs": [{"utf8": "\n"}]},
            {
                "tStartMs": 3000,
                "dDurationMs": 4000,
                "segs": [{"utf8": "segunda "}, {"utf8": "linha"}],
            },
            {"tStartMs": 9000, "dDurationMs": 1000},
        ]
    }
    segs = parse_json3(json.dumps(data))
    assert [(s.start, s.end, s.text) for s in segs] == [(0, 3, "primeira"), (3, 7, "segunda linha")]


def test_merge_short_segments_keeps_bounds() -> None:
    from momenta.core.models import TranscriptSegment as S

    segs = [S(start=i, end=i + 1, text=f"w{i}") for i in range(20)]
    merged = merge_short_segments(segs, min_duration=4, max_duration=6)
    assert all(m.end - m.start <= 6 for m in merged)
    assert merged[0].text.startswith("w0 w1")
    assert merged[-1].end == 20
