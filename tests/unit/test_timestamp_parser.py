from __future__ import annotations

import pytest

from momenta.analysis.timestamps.parser import parse_timestamps, to_seconds


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Esse trecho aos 12:45 foi sensacional.", [765]),
        ("Voltei para assistir de novo em 01:23:15.", [4995]),
        ("A partir de 35:20 a conversa fica muito boa.", [2120]),
        ("1:02:03 e depois 5:00", [3723, 300]),
        ("começo 0:05", [5]),
        ("episódio longo 125:30", [7530]),  # MM:SS with minutes > 59 (no hour)
        ("12:45, 12:50 e 13:00", [765, 770, 780]),
    ],
)
def test_extracts_and_normalizes(text: str, expected: list[int]) -> None:
    assert [p.seconds for p in parse_timestamps(text)] == expected


@pytest.mark.parametrize(
    "text",
    ["placar 3:2", "1:23:45:67", "versão 12:345", "nenhum aqui", "ratio 16:9", "2026-01-01"],
)
def test_ignores_non_timestamps(text: str) -> None:
    assert [p for p in parse_timestamps(text) if p.valid] == []


def test_flags_invalid_seconds_or_minutes() -> None:
    parsed = parse_timestamps("12:75 e 1:75:00")
    assert [p.raw for p in parsed] == ["12:75", "1:75:00"]
    assert all(not p.valid for p in parsed)


def test_to_seconds() -> None:
    assert to_seconds("1:00:00") == 3600
    assert to_seconds("02:30") == 150
    with pytest.raises(ValueError):
        to_seconds("abc")
    with pytest.raises(ValueError):
        to_seconds("10:99")
