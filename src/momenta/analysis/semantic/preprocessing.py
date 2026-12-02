"""Comment cleanup before embedding: spam, noise and duplicates."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

from momenta.analysis.common import CommentEntry, CommentIndex
from momenta.analysis.text_filters import TextFilter

_URL = re.compile(r"https?://\S+|www\.\S+")
_TIMESTAMP = re.compile(r"(?<![\d:])\d{1,2}(?::\d{2}){1,2}(?![\d:])")
_MENTION = re.compile(r"@[\w.-]+")
_REPEAT = re.compile(r"(.)\1{3,}")  # 'kkkkkk', 'aaaaa'
_WORD = re.compile(r"[^\W\d_]{2,}", re.UNICODE)


@dataclass(frozen=True, slots=True)
class CleanComment:
    entry: CommentEntry
    text: str  # cleaned text used for the embedding


@dataclass(frozen=True, slots=True)
class PreprocessReport:
    kept: list[CleanComment]
    dropped_short: int
    dropped_spam: int
    dropped_duplicates: int
    dropped_meta: int = 0


def normalize_for_dedup(text: str) -> str:
    t = unicodedata.normalize("NFKD", text.lower())
    t = "".join(ch for ch in t if not unicodedata.combining(ch))
    return re.sub(r"[^\w]+", " ", t).strip()


def clean_text(text: str) -> str:
    t = _URL.sub(" ", text)
    t = _TIMESTAMP.sub(" ", t)
    t = _MENTION.sub(" ", t)
    t = _REPEAT.sub(r"\1\1", t)
    return re.sub(r"\s+", " ", t).strip()


def looks_like_spam(raw: str) -> bool:
    lowered = raw.lower()
    links = len(_URL.findall(raw))
    if links >= 2 or (links == 1 and len(_WORD.findall(raw)) < 6):
        return True
    return any(k in lowered for k in ("whatsapp", "telegram", "+55 ", "wa.me", "ganhe dinheiro"))


def preprocess(
    index: CommentIndex,
    *,
    include_replies: bool,
    min_words: int,
    max_comments: int,
    exclude: TextFilter | None = None,
) -> PreprocessReport:
    entries = [e for e in index if include_replies or not e.is_reply]
    # most-liked comments first when the volume must be capped
    entries.sort(key=lambda e: (-e.like_count, e.id))
    kept: list[CleanComment] = []
    seen: set[str] = set()
    short = spam = dup = meta = 0
    for e in entries:
        if looks_like_spam(e.text):
            spam += 1
            continue
        if exclude is not None and exclude.matches(e.text):
            meta += 1
            continue
        text = clean_text(e.text)
        if len(_WORD.findall(text)) < min_words:
            short += 1
            continue
        key = normalize_for_dedup(text)
        if key in seen:
            dup += 1
            continue
        seen.add(key)
        kept.append(CleanComment(e, text))
        if len(kept) >= max_comments:
            break
    return PreprocessReport(kept, short, spam, dup, meta)
