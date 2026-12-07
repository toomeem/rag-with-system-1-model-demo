"""Build or rebuild the Qdrant collection; record ingest_s1 on the build."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

from openai import OpenAI
from qdrant_client import QdrantClient, models

from s1rag.config import Settings, load_settings
from s1rag.ingest.chunk import Chunk, chunk_markdown
from s1rag.ingest.embedded_copy import copy_embedded_points
from s1rag.ingest.extract import extract_markdown
from s1rag.ingest.qdrant_server import open_qdrant
from s1rag.ingest.snapshot import iter_snapshot_pages, roles_by_url
from s1rag.llm.embed import DENSE_DIMENSIONS, embed_texts, embedding_cost_usd

COLLECTION_NAME = "chunks"
DENSE_VECTOR = "dense"
SPARSE_VECTOR = "sparse"

_TERM = re.compile(r"\w+")


@dataclass(frozen=True)
class IndexBuild:
    pages: int
    skipped_pages: int
    chunks: int
    embedding_tokens: int
    cost_usd: float
    ingest_s1: bool


@dataclass
class _Stats:
    pages: int = 0
    skipped_pages: int = 0
    skipped_existing: int = 0
    chunks: int = 0
    tokens: int = 0


def sparse_term_vector(text: str) -> models.SparseVector:
    """Term frequencies. Indices are a stable hash so queries need no stored vocab."""
    counts: dict[int, float] = {}
    for token in _TERM.findall(text.lower()):
        index = _term_index(token)
        counts[index] = counts.get(index, 0.0) + 1.0
    indices = sorted(counts)
    return models.SparseVector(indices=indices, values=[counts[index] for index in indices])


def _term_index(token: str) -> int:
    digest = hashlib.blake2s(token.encode("utf-8"), digest_size=4).digest()
    return int.from_bytes(digest, "big")


def recreate_chunks_collection(client: QdrantClient, *, ingest_s1: bool) -> None:
    """Replace the collection. Metadata stores ingest_s1 for the experiment runner."""
    if client.collection_exists(COLLECTION_NAME):
        client.delete_collection(COLLECTION_NAME)
    _create_chunks_collection(client, ingest_s1=ingest_s1)


def _create_chunks_collection(client: QdrantClient, *, ingest_s1: bool) -> None:
    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=_dense_vectors(),
        sparse_vectors_config=_sparse_vectors(),
        hnsw_config=_hnsw_config(),
        optimizers_config=models.OptimizersConfigDiff(max_optimization_threads=1),
        on_disk_payload=True,
        metadata={"ingest_s1": ingest_s1},
    )


def _dense_vectors() -> dict[str, models.VectorParams]:
    # The embedded client was OOM-killed holding one Python float per dimension.
    return {
        DENSE_VECTOR: models.VectorParams(
            size=DENSE_DIMENSIONS,
            distance=models.Distance.COSINE,
            on_disk=True,
            memory=models.Memory.COLD,
        )
    }


def _sparse_vectors() -> dict[str, models.SparseVectorParams]:
    return {
        SPARSE_VECTOR: models.SparseVectorParams(
            modifier=models.Modifier.IDF,
            index=models.SparseIndexParams(on_disk=True, memory=models.Memory.COLD),
        )
    }


def _hnsw_config() -> models.HnswConfigDiff:
    # Keep the graph on disk and index with one thread so the build does not pin RAM.
    return models.HnswConfigDiff(on_disk=True, memory=models.Memory.COLD, max_indexing_threads=1)


def read_ingest_s1(client: QdrantClient) -> bool:
    metadata = client.get_collection(COLLECTION_NAME).config.metadata
    if not isinstance(metadata, dict) or not isinstance(metadata.get("ingest_s1"), bool):
        raise RuntimeError("index build is missing ingest_s1")
    return bool(metadata["ingest_s1"])


def record_index_counts(client: QdrantClient, *, ingest_s1: bool, pages: int, chunks: int) -> None:
    client.update_collection(
        collection_name=COLLECTION_NAME,
        metadata={"ingest_s1": ingest_s1, "pages": pages, "chunks": chunks, "complete": True},
    )


def upsert_chunks(client: QdrantClient, chunks: list[Chunk], vectors: list[list[float]]) -> None:
    points = [
        models.PointStruct(
            id=chunk.id,
            vector={DENSE_VECTOR: vector, SPARSE_VECTOR: sparse_term_vector(chunk.text)},
            payload=_payload(chunk),
        )
        for chunk, vector in zip(chunks, vectors, strict=True)
    ]
    client.upsert(collection_name=COLLECTION_NAME, points=points)


def _payload(chunk: Chunk) -> dict[str, object]:
    return {
        "text": chunk.text,
        "url": chunk.url,
        "section_path": list(chunk.section_path),
        "position": chunk.position,
        "prev_id": chunk.prev_id,
        "next_id": chunk.next_id,
        "source_role": chunk.source_role,
    }


def rebuild_index() -> IndexBuild:
    """Extract, chunk, embed, and replace the local collection from the frozen snapshot."""
    settings = load_settings()
    if settings.ingest.s1:
        raise RuntimeError("ingest.s1 is true; this build does not repair or enrich chunks")
    pages = list(iter_snapshot_pages())
    if not pages:
        raise RuntimeError("snapshot has no pages to index")
    roles = roles_by_url()
    qdrant = open_qdrant(settings)
    try:
        stored = _open_collection(qdrant, settings, settings.ingest.s1)
        stats = _write_pages(qdrant, settings, pages, roles, stored)
        total_chunks = stats.chunks + stats.skipped_existing
        record_index_counts(qdrant, ingest_s1=settings.ingest.s1, pages=stats.pages, chunks=total_chunks)
    finally:
        qdrant.close()
    return IndexBuild(
        pages=stats.pages,
        skipped_pages=stats.skipped_pages,
        chunks=total_chunks,
        embedding_tokens=stats.tokens,
        cost_usd=embedding_cost_usd(stats.tokens),
        ingest_s1=settings.ingest.s1,
    )


def _open_openai(settings: Settings) -> OpenAI:
    if settings.openai_api_key is None:
        raise RuntimeError("OPENAI_API_KEY is not set")
    # Retries live in embed_texts. The SDK default timeout covers a 256-text batch.
    return OpenAI(api_key=settings.openai_api_key.get_secret_value(), max_retries=0)


def _open_collection(client: QdrantClient, settings: Settings, ingest_s1: bool) -> set[str]:
    """Reuse an unfinished build so a stopped run does not re-embed stored chunks."""
    if _finished_build(client, ingest_s1):
        recreate_chunks_collection(client, ingest_s1=ingest_s1)
        return set()
    _load_embedded_store(client, settings, ingest_s1)
    if client.collection_exists(COLLECTION_NAME) and _incomplete_build(client, ingest_s1):
        return _resume_ids(client)
    recreate_chunks_collection(client, ingest_s1=ingest_s1)
    return set()


def _finished_build(client: QdrantClient, ingest_s1: bool) -> bool:
    return client.collection_exists(COLLECTION_NAME) and not _incomplete_build(client, ingest_s1)


def _resume_ids(client: QdrantClient) -> set[str]:
    stored = _stored_point_ids(client)
    print(f"resuming incomplete index; {len(stored)} chunks already stored", flush=True)
    return stored


def _load_embedded_store(client: QdrantClient, settings: Settings, ingest_s1: bool) -> None:
    if not settings.store.qdrant_url:
        return
    database = _embedded_sqlite(settings)
    if not database.exists():
        return
    if not client.collection_exists(COLLECTION_NAME):
        _create_chunks_collection(client, ingest_s1=ingest_s1)
    if _collection_metadata(client).get("embedded_copied") is True:
        return
    copied = copy_embedded_points(client, database, COLLECTION_NAME)
    client.update_collection(
        collection_name=COLLECTION_NAME,
        metadata={"ingest_s1": ingest_s1, "embedded_copied": True},
    )
    print(f"copied {copied} embedded chunks onto the local Qdrant server", flush=True)


def _embedded_sqlite(settings: Settings) -> Path:
    return settings.store.qdrant_path / "collection" / COLLECTION_NAME / "storage.sqlite"


def _collection_metadata(client: QdrantClient) -> dict[str, object]:
    metadata = client.get_collection(COLLECTION_NAME).config.metadata or {}
    if not isinstance(metadata, dict):
        return {}
    return metadata


def _incomplete_build(client: QdrantClient, ingest_s1: bool) -> bool:
    metadata = client.get_collection(COLLECTION_NAME).config.metadata or {}
    if not isinstance(metadata, dict):
        return False
    return metadata.get("ingest_s1") is ingest_s1 and metadata.get("complete") is not True


def _stored_point_ids(client: QdrantClient) -> set[str]:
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
            break
    return stored


def _write_pages(
        qdrant: QdrantClient,
        settings: Settings,
        pages: list[tuple[str, Path]],
        roles: dict[str, str | None],
        stored: set[str],
) -> _Stats:
    stats = _Stats()
    pending: list[Chunk] = []
    batch_size = settings.embedder.batch_size
    client = _open_openai(settings)
    total = len(pages)
    for number, (url, path) in enumerate(pages, start=1):
        _queue_page(url, path, roles, pending, stats, stored)
        _drain_batches(qdrant, client, settings, pending, stats, batch_size)
        if number % 200 == 0:
            print(
                f"read {number}/{total} pages; new {stats.chunks}, "
                f"already stored {stats.skipped_existing}",
                flush=True,
            )
    _drain_batches(qdrant, client, settings, pending, stats, batch_size, flush=True)
    return stats


def _queue_page(
        url: str,
        path: Path,
        roles: dict[str, str | None],
        pending: list[Chunk],
        stats: _Stats,
        stored: set[str],
) -> None:
    markdown = extract_markdown(path.read_bytes(), url)
    if markdown is None or not markdown.strip():
        stats.skipped_pages += 1
        return
    stats.pages += 1
    chunks = chunk_markdown(markdown, url, roles.get(url))
    fresh = [chunk for chunk in chunks if chunk.id not in stored]
    stats.skipped_existing += len(chunks) - len(fresh)
    pending.extend(fresh)


def _drain_batches(
        qdrant: QdrantClient,
        client: OpenAI,
        settings: Settings,
        pending: list[Chunk],
        stats: _Stats,
        batch_size: int,
        *,
        flush: bool = False,
) -> None:
    while len(pending) >= batch_size or (flush and pending):
        batch = pending[:batch_size]
        del pending[:batch_size]
        _embed_and_upsert(qdrant, client, settings, batch, stats)


def _embed_and_upsert(
        qdrant: QdrantClient,
        client: OpenAI,
        settings: Settings,
        chunks: list[Chunk],
        stats: _Stats,
) -> None:
    vectors, usage = embed_texts(
        client,
        [chunk.text for chunk in chunks],
        model=settings.embedder.model,
        batch_size=len(chunks),
        max_retries=settings.models.defaults.max_retries,
    )
    upsert_chunks(qdrant, chunks, vectors)
    stats.chunks += len(chunks)
    stats.tokens += usage.tokens
    print(
        f"upserted {stats.chunks} chunks from {stats.pages} pages "
        f"({stats.tokens} tokens, ${embedding_cost_usd(stats.tokens):.4f})",
        flush=True,
    )
