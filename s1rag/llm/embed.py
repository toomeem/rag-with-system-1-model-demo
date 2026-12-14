"""OpenAI embeddings: batched, retried, cost-tracked."""

from __future__ import annotations

import random
import threading
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING
from weakref import WeakKeyDictionary

import openai

if TYPE_CHECKING:
    from openai import OpenAI

    from s1rag.config import Settings

DEFAULT_EMBED_MODEL = "text-embedding-3-large"
DENSE_DIMENSIONS = 3072
# OpenAI list price for text-embedding-3-large, per million input tokens.
USD_PER_MILLION_TOKENS = 0.13
_RATE_LIMIT_ATTEMPTS = 12
_REQUEST_TIMEOUT_S = 60.0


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
    """Thread-safe shared backoff timestamp across concurrent workers using one client."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._next_allowed_at = 0.0

    def wait(self) -> None:
        with self._lock:
            delay = self._next_allowed_at - time.monotonic()
            if delay <= 0:
                return
            # Stagger concurrent waiters so they do not all wake and hit 429 together.
            jitter = random.uniform(0.0, min(1.0, delay * 0.25))
        if delay >= 1:
            print(f"embedding rate limit; waiting {delay:.1f}s", flush=True)
        time.sleep(delay + jitter)

    def push_back(self, delay_s: float) -> None:
        with self._lock:
            self._next_allowed_at = max(self._next_allowed_at, time.monotonic() + delay_s)

    def clear(self) -> None:
        with self._lock:
            self._next_allowed_at = 0.0


_PACES: WeakKeyDictionary[object, _Pace] = WeakKeyDictionary()
_PACES_LOCK = threading.Lock()


def _pace_for(client: object) -> _Pace:
    with _PACES_LOCK:
        pace = _PACES.get(client)
        if pace is None:
            pace = _Pace()
            _PACES[client] = pace
        return pace


def _embed_with_retries(
        client: OpenAI,
        texts: list[str],
        model: str,
        max_retries: int,
) -> tuple[list[list[float]], int]:
    pace = _pace_for(client)
    attempt = 0
    limit_attempt = 0
    while True:
        pace.wait()
        try:
            result = _request_embeddings(client, texts, model)
            pace.clear()
            return result
        except (openai.APIConnectionError, openai.APIStatusError) as exc:
            if _is_out_of_credits(exc):
                raise RuntimeError(
                    "OpenAI account has no credits remaining. "
                    "Add credits, then rerun ingest; stored chunks are kept."
                ) from exc
            if _is_rate_limit(exc):
                if limit_attempt >= _RATE_LIMIT_ATTEMPTS:
                    raise
                pace.push_back(_rate_limit_delay(exc, limit_attempt))
                limit_attempt += 1
                continue
            if not _is_transient(exc) or attempt >= max_retries:
                raise
            pace.push_back(min(60.0, 5.0 * (2 ** attempt)))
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
    headers = getattr(getattr(exc, "response", None), "headers", None)
    raw = headers.get("retry-after") if headers else None
    try:
        hinted = max(0.0, float(raw)) if raw is not None else 0.0
    except (TypeError, ValueError):
        hinted = 0.0
    return min(60.0, max(hinted, 5.0 * (2 ** attempt)))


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
    return vectors, response.usage.prompt_tokens
