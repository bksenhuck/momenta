"""Text filters for comments that do not express interest in an excerpt.

Heuristics for Portuguese, configurable (regex lists in ``configs/*.yaml``):

* **navigation** - "o programa começa aos 10:08", "pula pra 12:30": the timestamp
  marks where the content starts, not a memorable moment;
* **meta/suggestion** - "Sugestão de tema: …", "faz um react de …", "Faltou X":
  they talk about something that is *not* in the episode, so they cannot be
  located in the transcript.

Patterns are matched case- and accent-insensitively.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence


def default_navigation_patterns() -> list[str]:
    return [
        r"\b(o |a )?(programa|video|conteudo|episodio|podcast|papo|react|resenha|assunto)"
        r" (comeca|inicia|comecou)",
        # any form of "começar/iniciar", except "começou a rir/chorar…"
        r"\b(comeca|comecar|comecou|comeco|comecam|inicia|iniciar|iniciou)\b(?! a )",
        r"\bvinheta (aos|em|no|as)\b",
        r"\b(pul[ae]|pular|pulem|skip|avanc[ae]|avancar)\b",
        r"\bintro(ducao)?\b.{0,20}\b(acaba|termina)",
        r"\b(a partir d[eoa]s?|so depois d[eoa]s?)\s*\d",
    ]


def default_meta_patterns() -> list[str]:
    return [
        r"\bsugest(ao|oes)\b",
        r"\bsugiro\b",
        r"\btema\s*:",
        r"\bproximo (tema|episodio|react|video|programa)\b",
        r"\b(faz|facam|fazer|faca)( um| uma| o| a)? (react|episodio|video|programa|top)\b",
        r"\b(tinha|tem|teria|deveriam|devia|podiam|poderiam)( que| q)? fazer\b",
        # long enumeration after a colon: "Famílias famosas: A, B, C, D…"
        r":[^,:]{2,40}(,[^,:]{2,40}){3,}",
        r"\bideia (de|pra|para) (tema|react|episodio|video)\b",
        r"\bfaltou\b",
        r"\bficou de fora\b",
    ]


def fold(text: str) -> str:
    """Lowercase, accents stripped, whitespace normalized."""
    t = unicodedata.normalize("NFKD", text.lower())
    t = "".join(ch for ch in t if not unicodedata.combining(ch))
    return re.sub(r"\s+", " ", t)


class TextFilter:
    def __init__(self, patterns: Sequence[str]) -> None:
        self._regex = re.compile("|".join(f"(?:{p})" for p in patterns)) if patterns else None

    def matches(self, text: str) -> bool:
        return bool(self._regex and self._regex.search(fold(text)))
