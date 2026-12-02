"""Retry with exponential backoff for HTTP calls (httpx).

Only errors classified as transient are retried. Classifying each API's specific
errors (e.g. YouTube's ``quotaExceeded``) is up to the API
adapter, which raises ``TransientServiceError`` when appropriate.
"""

from __future__ import annotations

import random
import time
from collections.abc import Callable

import httpx

from momenta.core.exceptions import TransientServiceError
from momenta.infrastructure.logging import get_logger

log = get_logger(__name__)

TRANSIENT_STATUS = frozenset({429, 500, 502, 503, 504})


def with_retries[T](
    fn: Callable[[], T],
    *,
    max_attempts: int = 5,
    base_delay: float = 1.0,
    max_delay: float = 30.0,
    sleep: Callable[[float], None] = time.sleep,
    description: str = "request",
) -> T:
    """Run ``fn``, retrying on ``TransientServiceError`` and transport errors."""
    attempt = 0
    while True:
        attempt += 1
        try:
            return fn()
        except (TransientServiceError, httpx.TransportError) as exc:
            if attempt >= max_attempts:
                raise TransientServiceError(
                    f"{description}: failed after {attempt} attempts: {exc}"
                ) from exc
            delay = min(max_delay, base_delay * 2 ** (attempt - 1))
            delay *= 0.5 + random.random() / 2  # jitter
            log.warning(
                "transient failure; retrying",
                extra={"attempt": attempt, "delay_s": round(delay, 2), "error": str(exc)[:200]},
            )
            sleep(delay)


def default_client(timeout: float = 30.0) -> httpx.Client:
    return httpx.Client(
        timeout=httpx.Timeout(timeout),
        headers={"User-Agent": "momenta/0.1 (+https://github.com/)"},
        follow_redirects=True,
    )
