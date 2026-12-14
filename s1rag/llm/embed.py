"""OpenAI embeddings: batched, retried, cost-tracked."""

from __future__ import annotations

import re
import threading
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING

import openai

if TYPE_CHECKING:
    from openai import OpenAI

    from s1rag.config import Settings

DEFAULT_EMBED_MODEL = "text-embedding-3-large"
DENSE_DIMENSIONS = 3072
# OpenAI list price for text-embedding-3-large, per million input tokens.
USD_PER_MILLION_TOKENS = 0.13
# One embedding batch. Wait when the token window cannot fit another.
_BATCH_TOKEN_HEADROOM = 100_000
_RATE_LIMIT_ATTEMPTS = 12
_REQUEST_TIMEOUT_S = 60.0
_DURATION = re.compile(r"(\d+(?:\.\d+)?)(ms|s|m|h)")


@dataclass(frozen=True)
class EmbeddingUsage:
    model: str
    requests: int
    tokens: int

    @property
    def cost_usd(self) -> float:
        return embedding_cost_usd(self.tokens)


def embedding_cost_usd(tokens: int) -> float:
    return tokens * USD_PER_MILLION_TOKENS / 1_000_000


def open_embedding_client(settings: Settings) -> OpenAI:
    # Retries live in embed_texts. A 256-text batch answers in a few seconds; under the SDK default of 10 minutes a
    # request the server never answered held an index build for the whole 10 minutes, three times in one build.
    return openai.OpenAI(api_key=settings.api_key("openai"), max_retries=0, timeout=_REQUEST_TIMEOUT_S)


def embed_texts(
        client: OpenAI,
        texts: list[str],
        *,
        model: str = DEFAULT_EMBED_MODEL,
        batch_size: int = 256,
        max_retries: int = 2,
) -> tuple[list[list[float]], EmbeddingUsage]:
    """Embed texts in order. Embeddings are not cached."""
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    vectors: list[list[float]] = []
    tokens = 0
    requests = 0
    for start in range(0, len(texts), batch_size):
        batch = texts[start: start + batch_size]
        batch_vectors, batch_tokens = _embed_with_retries(client, batch, model, max_retries)
        vectors.extend(batch_vectors)
        tokens += batch_tokens
        requests += 1
    return vectors, EmbeddingUsage(model=model, requests=requests, tokens=tokens)


class _Pace:
    """Thread-safe shared backoff gap across concurrent embedding workers."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._gap_s = 0.0

    def wait(self) -> None:
        with self._lock:
            gap = self._gap_s
        if gap <= 0:
            return
        if gap >= 1:
            print(f"embedding rate limit; waiting {gap:.1f}s", flush=True)
        time.sleep(gap)

    def set_gap(self, gap_s: float) -> None:
        with self._lock:
            self._gap_s = gap_s


_PACE = _Pace()


def _embed_with_retries(
        client: OpenAI,
        texts: list[str],
        model: str,
        max_retries: int,
) -> tuple[list[list[float]], int]:
    attempt = 0
    limit_attempt = 0
    while True:
        _PACE.wait()
        try:
            return _request_embeddings(client, texts, model)
        except (openai.APIConnectionError, openai.APIStatusError) as exc:
            if _is_out_of_credits(exc):
                raise RuntimeError(
                    "OpenAI account has no credits remaining. "
                    "Add credits, then rerun ingest; stored chunks are kept."
                ) from exc
            if _is_rate_limit(exc):
                if limit_attempt >= _RATE_LIMIT_ATTEMPTS:
                    raise
                _PACE.set_gap(_rate_limit_delay(exc, limit_attempt))
                limit_attempt += 1
                continue
            if not _is_transient(exc) or attempt >= max_retries:
                raise
            _PACE.set_gap(min(60.0, 5.0 * (2 ** attempt)))
            attempt += 1


def _is_out_of_credits(exc: Exception) -> bool:
    """A 429 for an empty balance will not clear by waiting."""
    body = getattr(exc, "body", None)
    error = body.get("error") if isinstance(body, dict) else None
    if isinstance(error, dict) and (
            error.get("code") == "insufficient_quota" or error.get("type") == "insufficient_quota"
    ):
        return True
    message = str(exc).lower()
    return "no credits remaining" in message or "exceeded your current quota" in message


def _is_rate_limit(exc: Exception) -> bool:
    return isinstance(exc, openai.APIStatusError) and exc.status_code == 429


def _is_transient(exc: Exception) -> bool:
    if isinstance(exc, openai.APIConnectionError):
        return True
    return isinstance(exc, openai.APIStatusError) and exc.status_code >= 500


def _rate_limit_delay(exc: Exception, attempt: int) -> float:
    """Wait out the token window. A 1s Retry-After still sits inside it."""
    headers = _response_headers(exc)
    hinted = _header_duration(headers, "retry-after") or 0.0
    reset_tokens = _header_duration(headers, "x-ratelimit-reset-tokens") or 0.0
    reset_requests = _header_duration(headers, "x-ratelimit-reset-requests") or 0.0
    backoff = min(60.0, 5.0 * (2 ** attempt))
    return min(60.0, max(hinted, reset_tokens, reset_requests, backoff))


def _budget_wait(headers: object) -> float:
    wait = 0.0
    remaining = _header_number(headers, "x-ratelimit-remaining-tokens")
    reset = _header_duration(headers, "x-ratelimit-reset-tokens")
    if remaining is not None and reset is not None and remaining < _BATCH_TOKEN_HEADROOM:
        wait = reset
    remaining_requests = _header_number(headers, "x-ratelimit-remaining-requests")
    reset_requests = _header_duration(headers, "x-ratelimit-reset-requests")
    if remaining_requests is not None and reset_requests is not None and remaining_requests < 1:
        wait = max(wait, reset_requests)
    return min(60.0, wait)


def _response_headers(exc: Exception) -> object:
    response = getattr(exc, "response", None)
    return getattr(response, "headers", None) or {}


def _header_number(headers: object, name: str) -> float | None:
    raw = _header(headers, name)
    if raw is None:
        return None
    try:
        return float(raw)
    except ValueError:
        return None


def _header_duration(headers: object, name: str) -> float | None:
    raw = _header(headers, name)
    if raw is None:
        return None
    return _parse_duration(raw)


def _header(headers: object, name: str) -> str | None:
    getter = getattr(headers, "get", None)
    if getter is None:
        return None
    raw = getter(name)
    if raw is None:
        return None
    return str(raw)


def _parse_duration(raw: str) -> float | None:
    try:
        return max(0.0, float(raw))
    except ValueError:
        pass
    total = 0.0
    found = False
    for amount, unit in _DURATION.findall(raw):
        found = True
        value = float(amount)
        if unit == "ms":
            total += value / 1000
        elif unit == "s":
            total += value
        elif unit == "m":
            total += value * 60
        else:
            total += value * 3600
    if not found:
        return None
    return total


def _request_embeddings(client: OpenAI, texts: list[str], model: str) -> tuple[list[list[float]], int]:
    raw = client.embeddings.with_raw_response.create(
        model=model,
        input=list(texts),
        dimensions=DENSE_DIMENSIONS,
    )
    response = raw.parse()
    ordered = sorted(response.data, key=lambda item: item.index)
    if [item.index for item in ordered] != list(range(len(texts))):
        raise RuntimeError("embedding response did not match the batch")
    vectors = [list(item.embedding) for item in ordered]
    for vector in vectors:
        if len(vector) != DENSE_DIMENSIONS:
            raise RuntimeError(f"expected {DENSE_DIMENSIONS}-d embeddings, got {len(vector)}")
    _PACE.gap_s = _budget_wait(raw.headers)
    return vectors, response.usage.prompt_tokens
