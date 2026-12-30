"""The Qdrant chunks collection: its schema and build metadata, and reading and writing its points."""

from __future__ import annotations

import hashlib
import re

from qdrant_client import QdrantClient, models

from s1rag.ingest.chunk import Chunk, chunk_from_payload, chunk_payload
from s1rag.llm.embed import DENSE_DIMENSIONS

COLLECTION_NAME = "chunks"
DENSE_VECTOR = "dense"
SPARSE_VECTOR = "sparse"

_TERM = re.compile(r"\w+")
_DELETE_BATCH = 256

# The embedded client was OOM-killed holding one Python float per dimension.
_DENSE_VECTORS = {
    DENSE_VECTOR: models.VectorParams(
        size=DENSE_DIMENSIONS,
        distance=models.Distance.COSINE,
        on_disk=True,
        memory=models.Memory.COLD,
    )
}
_SPARSE_VECTORS = {
    SPARSE_VECTOR: models.SparseVectorParams(
        modifier=models.Modifier.IDF,
        index=models.SparseIndexParams(on_disk=True, memory=models.Memory.COLD),
    )
}
# Keep the graph on disk and index with one thread so the build does not pin RAM.
_HNSW_CONFIG = models.HnswConfigDiff(on_disk=True, memory=models.Memory.COLD, max_indexing_threads=1)


def sparse_term_vector(text: str) -> models.SparseVector:
    """Term frequencies. Indices are a stable hash so queries need no stored vocab."""
    counts: dict[int, float] = {}
    for token in _TERM.findall(text.lower()):
        index = int.from_bytes(hashlib.blake2s(token.encode("utf-8"), digest_size=4).digest(), "big")
        counts[index] = counts.get(index, 0.0) + 1.0
    indices = sorted(counts)
    return models.SparseVector(indices=indices, values=[counts[index] for index in indices])


def recreate_chunks_collection(client: QdrantClient, *, ingest_s1: bool, embedder: str) -> None:
    """Replace the collection. Metadata stores ingest_s1 for the experiment runner, and the embedder for a rebuild."""
    if client.collection_exists(COLLECTION_NAME):
        client.delete_collection(COLLECTION_NAME)
    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=_DENSE_VECTORS,
        sparse_vectors_config=_SPARSE_VECTORS,
        hnsw_config=_HNSW_CONFIG,
        optimizers_config=models.OptimizersConfigDiff(max_optimization_threads=1),
        on_disk_payload=True,
        metadata=collection_metadata(ingest_s1, embedder),
    )


def collection_metadata(ingest_s1: bool, embedder: str, **extra: object) -> dict[str, object]:
    return {"ingest_s1": ingest_s1, "embedder": embedder, **extra}


def read_metadata(client: QdrantClient) -> object:
    return client.get_collection(COLLECTION_NAME).config.metadata


def read_ingest_s1(client: QdrantClient) -> bool:
    metadata = read_metadata(client)
    if not isinstance(metadata, dict) or not isinstance(metadata.get("ingest_s1"), bool):
        raise RuntimeError("index build is missing ingest_s1")
    return bool(metadata["ingest_s1"])


def read_build_complete(client: QdrantClient) -> bool:
    """False while a build is still writing, or after one stopped partway."""
    metadata = read_metadata(client)
    return isinstance(metadata, dict) and metadata.get("complete") is True


def reusable_build(metadata: object, ingest_s1: bool, embedder: str) -> bool:
    """A vector from another embedder, or text without or with S1 repair, would not match this build's."""
    if not isinstance(metadata, dict):
        return False
    return metadata.get("ingest_s1") is ingest_s1 and metadata.get("embedder") == embedder


def upsert_chunks(client: QdrantClient, chunks: list[Chunk], vectors: list[list[float]]) -> None:
    points = [
        models.PointStruct(
            id=chunk.id,
            vector={DENSE_VECTOR: vector, SPARSE_VECTOR: sparse_term_vector(chunk.indexed_text)},
            payload=chunk_payload(chunk),
        )
        for chunk, vector in zip(chunks, vectors, strict=True)
    ]
    client.upsert(collection_name=COLLECTION_NAME, points=points)


def overwrite_payloads(client: QdrantClient, chunks: list[Chunk]) -> None:
    """Store these chunks' payloads over the stored ones, keeping their vectors."""
    if not chunks:
        return
    operations = [
        models.OverwritePayloadOperation(
            overwrite_payload=models.SetPayload(payload=chunk_payload(chunk), points=[chunk.id])
        )
        for chunk in chunks
    ]
    client.batch_update_points(collection_name=COLLECTION_NAME, update_operations=operations)


def read_stored_chunks(client: QdrantClient, point_ids: list[str]) -> dict[str, Chunk]:
    """The stored chunks with these ids, by id. An id the index lacks is left out."""
    if not point_ids:
        return {}
    points = client.retrieve(collection_name=COLLECTION_NAME, ids=point_ids, with_payload=True, with_vectors=False)
    return {str(point.id): chunk_from_payload(point.id, point.payload) for point in points}


def read_stored_point_ids(client: QdrantClient) -> set[str]:
    stored: set[str] = set()
    offset = None
    while True:
        points, offset = client.scroll(
            collection_name=COLLECTION_NAME,
            limit=1000,
            offset=offset,
            with_payload=False,
            with_vectors=False,
        )
        stored.update(str(point.id) for point in points)
        if offset is None:
            return stored


def delete_point_ids(client: QdrantClient, point_ids: set[str]) -> None:
    ids = list(point_ids)
    for start in range(0, len(ids), _DELETE_BATCH):
        client.delete(
            collection_name=COLLECTION_NAME,
            points_selector=models.PointIdsList(points=ids[start: start + _DELETE_BATCH]),
            wait=True,
        )
