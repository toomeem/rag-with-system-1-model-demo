"""Hosted rerank API over fused retrieval candidates."""

from __future__ import annotations

import time
from dataclasses import dataclass

import httpx
from pydantic import BaseModel, NonNegativeInt

from s1rag.config import Settings
from s1rag.ingest.chunk import indexed_text
from s1rag.llm.cache import read_cached_rerank, rerank_key, store_rerank
from s1rag.llm.retry import retry_with_backoff
from s1rag.pipeline.retrieve import RetrievedChunk
from s1rag.pipeline.trace import timed

RERANK_URL = "https://openrouter.ai/api/v1/rerank"
_RETRY_BASE_S = 2.0


@dataclass(frozen=True)
class RerankedChunk:
    chunk: RetrievedChunk
    relevance: float


@dataclass(frozen=True)
class Reranking:
    """The kept chunks, most relevant first, and what the call cost.

    A cached reranking reports the first call's cost and latency, like the LLM cache.
    """

    chunks: list[RerankedChunk]
    model: str
    tokens: int
    cost_usd: float
    latency_s: float
    cached: bool


def request_rerank(settings: Settings, question: str, candidates: list[RetrievedChunk]) -> Reranking:
    """Score every candidate against the question and keep the top reranker.keep.

    Calls the API only when the cache has no response for this model, keep count, question and candidate list,
    so every arm and repeat on one index build pays for a question's rerank once.
    """
    model, keep = settings.reranker.model, settings.reranker.keep
    # As embedded: under its header when the build gave it one.
    documents = [indexed_text(chunk.header, chunk.text) for chunk in candidates]
    key = rerank_key(model, keep, question, documents)
    path = settings.store.llm_cache_path
    stored = read_cached_rerank(path, key)
    if stored is not None:
        return read_reranking(stored.body, candidates, model, stored.latency_s, cached=True)
    payload = {"model": model, "query": question, "documents": documents, "top_n": keep}
    body, latency_s = timed(lambda: _post_with_retries(settings, payload))
    store_rerank(path, key, body, latency_s)
    return read_reranking(body, candidates, model, latency_s, cached=False)


class _Result(BaseModel):
    index: NonNegativeInt
    relevance_score: float


class _Usage(BaseModel):
    total_tokens: int
    # OpenRouter credits, which are US dollars.
    cost: float


class _Response(BaseModel):
    results: list[_Result]
    usage: _Usage


def read_reranking(
        body: dict[str, object],
        candidates: list[RetrievedChunk],
        model: str,
        latency_s: float,
        *,
        cached: bool,
) -> Reranking:
    """Map each result back to its candidate. The API returns results best first."""
    response = _Response.model_validate(body)
    return Reranking(
        chunks=[RerankedChunk(candidates[result.index], result.relevance_score) for result in response.results],
        model=model,
        tokens=response.usage.total_tokens,
        cost_usd=response.usage.cost,
        latency_s=latency_s,
        cached=cached,
    )


class _TransientRerankError(RuntimeError):
    pass


def _post_with_retries(settings: Settings, payload: dict[str, object]) -> dict[str, object]:
    defaults = settings.models.defaults
    headers = {"Authorization": f"Bearer {settings.api_key(settings.reranker.provider)}"}

    def post_once() -> dict[str, object]:
        response = httpx.post(RERANK_URL, json=payload, headers=headers, timeout=defaults.timeout_s)
        if response.is_success:
            return response.json()
        message = f"rerank request failed ({response.status_code}): {response.text[:500]}"
        if _is_transient(response.status_code):
            raise _TransientRerankError(message)
        raise RuntimeError(message)

    return retry_with_backoff(
        post_once,
        max_retries=defaults.max_retries,
        base_delay_s=_RETRY_BASE_S,
        should_retry=lambda exc: isinstance(exc, (httpx.TransportError, _TransientRerankError)),
        sleep=time.sleep,
    )


def _is_transient(status_code: int) -> bool:
    return status_code == 429 or status_code >= 500
