"""OpenAI embeddings: one request per call, retried, with the tokens they took."""

from __future__ import annotations

import time
from typing import TYPE_CHECKING

import openai

from s1rag.llm.retry import retry_with_backoff

if TYPE_CHECKING:
    from openai import OpenAI

    from s1rag.config import Settings

DENSE_DIMENSIONS = 3072
# OpenAI list price for text-embedding-3-large, per million input tokens.
USD_PER_MILLION_TOKENS = 0.13
# Index builds ran into the tokens-per-minute limit for minutes at a time. Waits that grow from 5 s to a minute, twelve
# times over, rode out every one of them.
_RETRIES = 12
_FIRST_WAIT_S = 5.0
_LONGEST_WAIT_S = 60.0
_REQUEST_TIMEOUT_S = 60.0


def embedding_cost_usd(tokens: int) -> float:
    return tokens * USD_PER_MILLION_TOKENS / 1_000_000


def open_embedding_client(settings: Settings) -> OpenAI:
    # Retries live in embed_texts. A 256-text batch answers in a few seconds; under the SDK default of 10 minutes a
    # request the server never answered held an index build for the whole 10 minutes, three times in one build.
    return openai.OpenAI(api_key=settings.api_key("openai"), max_retries=0, timeout=_REQUEST_TIMEOUT_S)


def embed_texts(client: OpenAI, texts: list[str], *, model: str) -> tuple[list[list[float]], int]:
    """Embed texts in one request, in order, and the tokens they took. Embeddings are not cached here."""
    return retry_with_backoff(
        lambda: _request_embeddings(client, texts, model),
        max_retries=_RETRIES,
        base_delay_s=_FIRST_WAIT_S,
        max_delay_s=_LONGEST_WAIT_S,
        should_retry=_is_retryable,
        sleep=_announce_and_sleep,
    )


def _is_retryable(exc: Exception) -> bool:
    if isinstance(exc, openai.APIConnectionError):
        return True
    if not isinstance(exc, openai.APIStatusError):
        return False
    # An empty balance also answers 429, and no wait refills it.
    return exc.status_code >= 500 or (exc.status_code == 429 and exc.code != "insufficient_quota")


def _announce_and_sleep(delay_s: float) -> None:
    # A build can wait out a rate limit for minutes; say so rather than go quiet.
    print(f"embedding request refused or failed; retrying in {delay_s:.0f}s", flush=True)
    time.sleep(delay_s)


def _request_embeddings(client: OpenAI, texts: list[str], model: str) -> tuple[list[list[float]], int]:
    response = client.embeddings.create(model=model, input=list(texts), dimensions=DENSE_DIMENSIONS)
    ordered = sorted(response.data, key=lambda item: item.index)
    if [item.index for item in ordered] != list(range(len(texts))):
        raise RuntimeError("embedding response did not match the batch")
    vectors = [list(item.embedding) for item in ordered]
    for vector in vectors:
        if len(vector) != DENSE_DIMENSIONS:
            raise RuntimeError(f"expected {DENSE_DIMENSIONS}-d embeddings, got {len(vector)}")
    return vectors, response.usage.prompt_tokens
