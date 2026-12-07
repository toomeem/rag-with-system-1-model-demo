"""Hybrid dense + sparse retrieval with reciprocal rank fusion."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

from qdrant_client import QdrantClient

from s1rag.config import Settings
from s1rag.ingest.index import COLLECTION_NAME, DENSE_VECTOR, SPARSE_VECTOR, sparse_term_vector
from s1rag.llm.embed import EmbeddingUsage, embed_texts

if TYPE_CHECKING:
    from openai import OpenAI

# Rank constant from the original reciprocal rank fusion formula. Rank 1 scores 1/61.
RRF_K = 60


@dataclass(frozen=True)
class RetrievedChunk:
    id: str
    score: float
    text: str
    url: str
    section_path: tuple[str, ...]
    position: int
    prev_id: str | None
    next_id: str | None
    source_role: str | None


class _Point(Protocol):
    id: object
    payload: dict[str, object] | None


def reciprocal_rank_fusion(rankings: list[list[str]], *, k: int = RRF_K) -> list[tuple[str, float]]:
    """Fuse ranked ids. A higher score is a better match. Ties break by id."""
    if k < 0:
        raise ValueError("k must be non-negative")
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, point_id in enumerate(ranking, start=1):
            scores[point_id] = scores.get(point_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))


def merge_hits(
    dense_points: list[_Point],
    sparse_points: list[_Point],
    *,
    k: int = RRF_K,
) -> list[RetrievedChunk]:
    by_id = _points_by_id(dense_points, sparse_points)
    fused = reciprocal_rank_fusion(
        [_ids(dense_points), _ids(sparse_points)],
        k=k,
    )
    return [_chunk_from_point(by_id[point_id], score) for point_id, score in fused]


def retrieve_chunks(
    qdrant: QdrantClient,
    openai_client: OpenAI,
    settings: Settings,
    question: str,
) -> tuple[list[RetrievedChunk], EmbeddingUsage]:
    """Embed the question, search both indexes, and fuse the two lists."""
    vectors, usage = embed_texts(
        openai_client,
        [question],
        model=settings.embedder.model,
        max_retries=settings.models.defaults.max_retries,
    )
    dense_points = _search(qdrant, vectors[0], DENSE_VECTOR, settings.retrieval.dense_k)
    sparse_points = _search(
        qdrant,
        sparse_term_vector(question),
        SPARSE_VECTOR,
        settings.retrieval.sparse_k,
    )
    return merge_hits(dense_points, sparse_points), usage


def _search(qdrant: QdrantClient, query: object, using: str, limit: int) -> list[_Point]:
    found = qdrant.query_points(
        collection_name=COLLECTION_NAME,
        query=query,
        using=using,
        limit=limit,
        with_payload=True,
    )
    return list(found.points)


def _points_by_id(dense_points: list[_Point], sparse_points: list[_Point]) -> dict[str, _Point]:
    """Dense payload wins when a point is in both lists."""
    by_id: dict[str, _Point] = {}
    for point in [*dense_points, *sparse_points]:
        by_id.setdefault(str(point.id), point)
    return by_id


def _ids(points: list[_Point]) -> list[str]:
    return [str(point.id) for point in points]


def _chunk_from_point(point: _Point, score: float) -> RetrievedChunk:
    payload = point.payload or {}
    return RetrievedChunk(
        id=str(point.id),
        score=score,
        text=str(_require(payload, "text")),
        url=str(_require(payload, "url")),
        section_path=tuple(str(part) for part in _require(payload, "section_path")),
        position=int(_require(payload, "position")),
        prev_id=_optional_str(payload.get("prev_id")),
        next_id=_optional_str(payload.get("next_id")),
        source_role=_optional_str(payload.get("source_role")),
    )


def _require(payload: dict[str, object], key: str) -> object:
    if key not in payload:
        raise RuntimeError(f"retrieved point is missing {key}")
    return payload[key]


def _optional_str(value: object) -> str | None:
    if value is None:
        return None
    return str(value)
