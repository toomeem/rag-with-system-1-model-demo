"""Hosted rerank API over fused retrieval candidates."""

from __future__ import annotations

import time
from dataclasses import dataclass

import httpx
from pydantic import BaseModel, NonNegativeInt

from s1rag.config import Settings
from s1rag.pipeline.retrieve import RetrievedChunk

RERANK_URL = "https://openrouter.ai/api/v1/rerank"
_RETRY_BASE_S = 2.0


@dataclass(frozen=True)
class RerankedChunk:
    chunk: RetrievedChunk
    relevance: float


@dataclass(frozen=True)
class Reranking:
    """The kept chunks, most relevant first, and what the call cost."""

    chunks: list[RerankedChunk]
    model: str
    tokens: int
    cost_usd: float


def request_rerank(settings: Settings, question: str, candidates: list[RetrievedChunk]) -> Reranking:
    """Score every candidate against the question and keep the top reranker.keep."""
    body = _post_with_retries(
        settings,
        {
            "model": settings.reranker.model,
            "query": question,
            "documents": [chunk.text for chunk in candidates],
            "top_n": settings.reranker.keep,
        },
    )
    return read_reranking(body, candidates, settings.reranker.model)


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


def read_reranking(body: dict[str, object], candidates: list[RetrievedChunk], model: str) -> Reranking:
    """Map each result back to its candidate. The API returns results best first."""
    response = _Response.model_validate(body)
    return Reranking(
        chunks=[RerankedChunk(candidates[result.index], result.relevance_score) for result in response.results],
        model=model,
        tokens=response.usage.total_tokens,
        cost_usd=response.usage.cost,
    )


def _post_with_retries(settings: Settings, payload: dict[str, object]) -> dict[str, object]:
    defaults = settings.models.defaults
    headers = {"Authorization": f"Bearer {settings.api_key(settings.reranker.provider)}"}
    attempt = 0
    while True:
        try:
            response = httpx.post(RERANK_URL, json=payload, headers=headers, timeout=defaults.timeout_s)
        except httpx.TransportError:
            if attempt >= defaults.max_retries:
                raise
        else:
            if response.is_success:
                return response.json()
            if not _is_transient(response.status_code) or attempt >= defaults.max_retries:
                raise RuntimeError(f"rerank request failed ({response.status_code}): {response.text[:500]}")
        time.sleep(_RETRY_BASE_S * 2**attempt)
        attempt += 1


def _is_transient(status_code: int) -> bool:
    return status_code == 429 or status_code >= 500
