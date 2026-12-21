"""Shared exponential-backoff retry helper for non-SDK calls."""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import TypeVar

_T = TypeVar("_T")


def retry_with_backoff(
        call: Callable[[], _T],
        *,
        max_retries: int,
        base_delay_s: float,
        should_retry: Callable[[Exception], bool],
        sleep: Callable[[float], None] = time.sleep,
        max_delay_s: float = float("inf"),
) -> _T:
    """Call `call()`, retrying with exponential backoff, at most max_delay_s apart, while `should_retry(exc)` holds."""
    attempt = 0
    while True:
        try:
            return call()
        except Exception as exc:
            if not should_retry(exc) or attempt >= max_retries:
                raise
        sleep(min(max_delay_s, base_delay_s * (2 ** attempt)))
        attempt += 1
