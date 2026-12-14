"""Hybrid dense + sparse retrieval with reciprocal rank fusion."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from qdrant_client import QdrantClient, models

from s1rag.config import Settings
from s1rag.ingest.index import COLLECTION_NAME, DENSE_VECTOR, SPARSE_VECTOR, sparse_term_vector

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
    # S1 enrich's line naming the game and section. None on a build without ingestion S1.
    header: str | None = None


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
        [[str(p.id) for p in dense_points], [str(p.id) for p in sparse_points]],
        k=k,
    )
    return [_chunk_from_point(by_id[point_id], score) for point_id, score in fused]


def retrieve_chunks(
        qdrant: QdrantClient,
        settings: Settings,
        question: str,
        query_vector: list[float],
) -> list[RetrievedChunk]:
    """Search the dense index with the question's embedding and the sparse one with its terms, then fuse the lists."""
    dense_response, sparse_response = qdrant.query_batch_points(
        collection_name=COLLECTION_NAME,
        requests=[
            models.QueryRequest(
                query=query_vector,
                using=DENSE_VECTOR,
                limit=settings.retrieval.dense_k,
                with_payload=True,
            ),
            models.QueryRequest(
                query=sparse_term_vector(question),
                using=SPARSE_VECTOR,
                limit=settings.retrieval.sparse_k,
                with_payload=True,
            ),
        ],
    )
    return merge_hits(list(dense_response.points), list(sparse_response.points))


def _points_by_id(dense_points: list[_Point], sparse_points: list[_Point]) -> dict[str, _Point]:
    """Dense payload wins when a point is in both lists."""
    by_id: dict[str, _Point] = {}
    for point in [*dense_points, *sparse_points]:
        by_id.setdefault(str(point.id), point)
    return by_id


def _chunk_from_point(point: _Point, score: float) -> RetrievedChunk:
    payload = point.payload or {}
    return RetrievedChunk(
        id=str(point.id),
        score=score,
        text=str(_require(payload, "text")),
        url=str(_require(payload, "url")),
        section_path=tuple(str(part) for part in _require(payload, "section_path")),
        position=int(_require(payload, "position")),
        prev_id=str(payload["prev_id"]) if payload.get("prev_id") is not None else None,
        next_id=str(payload["next_id"]) if payload.get("next_id") is not None else None,
        source_role=str(payload["source_role"]) if payload.get("source_role") is not None else None,
        header=str(payload["header"]) if payload.get("header") is not None else None,
    )


def _require(payload: dict[str, object], key: str) -> object:
    if key not in payload:
        raise RuntimeError(f"retrieved point is missing {key}")
    return payload[key]
