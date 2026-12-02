"""Timestamp extraction (MM:SS and H:MM:SS) from free text."""

from __future__ import annotations

import re
from dataclasses import dataclass

# Must not touch digits or ':' (avoids '1:23:45:67', '12:345').
_PATTERN = re.compile(
    r"(?<![\d:])(?:(?P<h>\d{1,2}):(?P<hm>\d{2}):(?P<hs>\d{2})|(?P<m>\d{1,3}):(?P<s>\d{2}))(?![\d:])"
)


@dataclass(frozen=True, slots=True)
class ParsedTimestamp:
    raw: str
    seconds: int | None  # None => recognized format, but invalid (e.g. 12:75)
    position: int

    @property
    def valid(self) -> bool:
        return self.seconds is not None


def parse_timestamps(text: str) -> list[ParsedTimestamp]:
    """All timestamps in the text, in order of occurrence (invalid ones included)."""
    out: list[ParsedTimestamp] = []
    for m in _PATTERN.finditer(text):
        if m.group("h") is not None:
            h, mi, s = int(m.group("h")), int(m.group("hm")), int(m.group("hs"))
            seconds = h * 3600 + mi * 60 + s if mi < 60 and s < 60 else None
        else:
            mi, s = int(m.group("m")), int(m.group("s"))
            seconds = mi * 60 + s if s < 60 else None
        out.append(ParsedTimestamp(raw=m.group(0), seconds=seconds, position=m.start()))
    return out


def to_seconds(raw: str) -> int:
    """Convert a single timestamp; raises ``ValueError`` when invalid."""
    parsed = parse_timestamps(raw.strip())
    if len(parsed) != 1 or parsed[0].raw != raw.strip() or parsed[0].seconds is None:
        raise ValueError(f"invalid timestamp: {raw!r}")
    return parsed[0].seconds
