"""``Embedder`` implementations.

* ``SentenceTransformerEmbedder``: production (multilingual model, GPU when available).
* ``HashingEmbedder``: deterministic, no model - for tests and ML-free environments.
  Captures lexical overlap only; do not use it for real results.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Sequence
from typing import Any

import numpy as np
import numpy.typing as npt

from momenta.core.exceptions import ConfigurationError
from momenta.core.interfaces.providers import EmbeddingRole
from momenta.infrastructure.logging import get_logger

log = get_logger(__name__)
_TOKEN = re.compile(r"[^\W\d_]{3,}", re.UNICODE)


def _normalize(m: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    out: npt.NDArray[np.float32] = (m / norms).astype(np.float32)
    return out


class HashingEmbedder:
    def __init__(self, dim: int = 1024) -> None:
        self._dim = dim

    @property
    def name(self) -> str:
        return f"hashing-{self._dim}"

    def _bucket(self, token: str) -> tuple[int, float]:
        h = int.from_bytes(hashlib.blake2b(token.encode(), digest_size=8).digest(), "little")
        return h % self._dim, (1.0 if (h >> 63) & 1 else -1.0)

    def embed(self, texts: Sequence[str], role: EmbeddingRole = "query") -> npt.NDArray[np.float32]:
        m = np.zeros((len(texts), self._dim), dtype=np.float32)
        for i, t in enumerate(texts):
            for tok in _TOKEN.findall(t.lower()):
                # 5-letter prefix: approximates inflections (inteligência/inteligente)
                j, sign = self._bucket(tok[:5])
                m[i, j] += sign
        return _normalize(m)


class SentenceTransformerEmbedder:
    def __init__(
        self,
        model: str,
        *,
        device: str = "auto",
        batch_size: int = 64,
        max_seq_length: int | None = None,
        query_prefix: str = "",
        passage_prefix: str = "",
    ) -> None:
        self._model_name = model
        self._device = device
        self._batch = batch_size
        self._max_len = max_seq_length
        self._prefix = {"query": query_prefix, "passage": passage_prefix}
        self._model: Any = None

    @property
    def name(self) -> str:
        return self._model_name

    def _load(self) -> Any:
        if self._model is None:
            try:
                import torch
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                raise ConfigurationError(
                    "sentence-transformers is not installed: pip install 'momenta[semantic]'"
                ) from exc
            device = self._device
            if device == "auto":
                device = "cuda" if torch.cuda.is_available() else "cpu"
            log.info(
                "loading embedding model",
                extra={"model": self._model_name, "device": device},
            )
            self._model = SentenceTransformer(self._model_name, device=device)
            if self._max_len:
                self._model.max_seq_length = self._max_len
        return self._model

    def embed(self, texts: Sequence[str], role: EmbeddingRole = "query") -> npt.NDArray[np.float32]:
        if not texts:
            return np.zeros((0, 1), dtype=np.float32)
        prefix = self._prefix[role]
        vectors = self._load().encode(
            [prefix + t for t in texts],
            batch_size=self._batch,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        return np.asarray(vectors, dtype=np.float32)
