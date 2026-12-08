"""Build or rebuild the Qdrant collection; record ingest_s1 on the build."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path

from openai import OpenAI
from qdrant_client import QdrantClient, models

from s1rag.config import Settings, load_settings
from s1rag.ingest.chunk import Chunk, chunk_markdown
from s1rag.ingest.dedupe import canonical_pages, first_copies, text_key
from s1rag.ingest.extract import canonical_url, extract_markdown
from s1rag.ingest.qdrant_server import open_qdrant
from s1rag.ingest.snapshot import iter_snapshot_pages, roles_by_url
from s1rag.llm.embed import DENSE_DIMENSIONS, embed_texts, embedding_cost_usd, open_embedding_client

COLLECTION_NAME = "chunks"
DENSE_VECTOR = "dense"
SPARSE_VECTOR = "sparse"

_TERM = re.compile(r"\w+")
_DELETE_BATCH = 256


@dataclass(frozen=True)
class IndexBuild:
    pages: int
    skipped_pages: int
    alias_pages: int
    chunks: int
    repeated_chunks: int
    embedding_tokens: int
    cost_usd: float
    ingest_s1: bool


@dataclass
class _Stats:
    pages: int = 0
    skipped_pages: int = 0
    skipped_existing: int = 0
    repeated_chunks: int = 0
    chunks: int = 0
    tokens: int = 0


@dataclass
class _Emitted:
    """What the walk has produced so far: point ids, and the texts behind them."""

    ids: set[str] = field(default_factory=set)
    texts: set[bytes] = field(default_factory=set)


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


def read_build_complete(client: QdrantClient) -> bool:
    """False while a build is still writing, or after one stopped partway."""
    metadata = client.get_collection(COLLECTION_NAME).config.metadata
    return isinstance(metadata, dict) and metadata.get("complete") is True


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
    saved = list(iter_snapshot_pages())
    if not saved:
        raise RuntimeError("snapshot has no pages to index")
    pages = _read_canonical_pages(saved)
    roles = roles_by_url()
    qdrant = open_qdrant(settings)
    try:
        stored = _open_collection(qdrant, settings.ingest.s1)
        stats, emitted = _write_pages(qdrant, settings, pages, roles, stored)
        _delete_point_ids(qdrant, stored - emitted)
        total_chunks = _collection_count(qdrant)
        record_index_counts(qdrant, ingest_s1=settings.ingest.s1, pages=stats.pages, chunks=total_chunks)
    finally:
        qdrant.close()
    return IndexBuild(
        pages=stats.pages,
        skipped_pages=stats.skipped_pages,
        alias_pages=len(saved) - len(pages),
        chunks=total_chunks,
        repeated_chunks=stats.repeated_chunks,
        embedding_tokens=stats.tokens,
        cost_usd=embedding_cost_usd(stats.tokens),
        ingest_s1=settings.ingest.s1,
    )


def _read_canonical_pages(saved: list[tuple[str, Path]]) -> list[tuple[str, Path]]:
    """Leave out a saved URL when it is a second copy of another page. Crawl order is kept."""
    canonical_of = {url: canonical_url(path.read_bytes(), url) for url, path in saved}
    kept = canonical_pages(canonical_of)
    return [(url, path) for url, path in saved if url in kept]


def _open_collection(client: QdrantClient, ingest_s1: bool) -> set[str]:
    """Reuse an unfinished build so a stopped run does not re-embed stored chunks."""
    if _finished_build(client, ingest_s1):
        recreate_chunks_collection(client, ingest_s1=ingest_s1)
        return set()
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
) -> tuple[_Stats, set[str]]:
    stats = _Stats()
    pending: list[Chunk] = []
    emitted = _Emitted()
    batch_size = settings.embedder.batch_size
    client = open_embedding_client(settings)
    total = len(pages)
    for number, (url, path) in enumerate(pages, start=1):
        _queue_page(qdrant, url, path, roles, pending, stats, stored, emitted)
        _drain_batches(qdrant, client, settings, pending, stats, batch_size)
        if number % 200 == 0:
            print(
                f"read {number}/{total} pages; new {stats.chunks}, "
                f"already stored {stats.skipped_existing}",
                flush=True,
            )
    _drain_batches(qdrant, client, settings, pending, stats, batch_size, flush=True)
    return stats, emitted.ids


def _queue_page(
    qdrant: QdrantClient,
    url: str,
    path: Path,
    roles: dict[str, str | None],
    pending: list[Chunk],
    stats: _Stats,
    stored: set[str],
    emitted: _Emitted,
) -> None:
    markdown = extract_markdown(path.read_bytes(), url)
    if markdown is None or not markdown.strip():
        stats.skipped_pages += 1
        return
    stats.pages += 1
    page_chunks = chunk_markdown(markdown, url, roles.get(url))
    # The first page to carry a text keeps it; a resumed build walks the same order.
    chunks = first_copies(page_chunks, emitted.texts)
    stats.repeated_chunks += len(page_chunks) - len(chunks)
    emitted.ids.update(chunk.id for chunk in chunks)
    emitted.texts.update(text_key(chunk.text) for chunk in chunks)
    fresh = _chunks_to_embed(qdrant, chunks, stored)
    stats.skipped_existing += len(chunks) - len(fresh)
    pending.extend(fresh)


def _chunks_to_embed(client: QdrantClient, chunks: list[Chunk], stored: set[str]) -> list[Chunk]:
    """Skip a stored id only when its payload is the chunk this process would write."""
    present = [chunk.id for chunk in chunks if chunk.id in stored]
    payloads = _stored_payloads(client, present)
    return [chunk for chunk in chunks if not _same_payload(chunk, payloads.get(chunk.id))]


def _stored_payloads(client: QdrantClient, point_ids: list[str]) -> dict[str, dict]:
    if not point_ids:
        return {}
    points = client.retrieve(
        collection_name=COLLECTION_NAME,
        ids=point_ids,
        with_payload=True,
        with_vectors=False,
    )
    return {str(point.id): dict(point.payload or {}) for point in points}


def _same_payload(chunk: Chunk, payload: dict | None) -> bool:
    # The id is only the page url and position, so a text change keeps the id.
    if payload is None:
        return False
    actual = dict(payload)
    section_path = actual.get("section_path")
    if isinstance(section_path, tuple):
        actual["section_path"] = list(section_path)
    return all(actual.get(key) == value for key, value in _payload(chunk).items())


def _delete_point_ids(client: QdrantClient, point_ids: set[str]) -> None:
    """Remove points this chunker no longer emits before the build is marked complete."""
    ids = list(point_ids)
    if ids:
        print(f"removing {len(ids)} chunks the chunker no longer emits", flush=True)
    for start in range(0, len(ids), _DELETE_BATCH):
        client.delete(
            collection_name=COLLECTION_NAME,
            points_selector=models.PointIdsList(points=ids[start : start + _DELETE_BATCH]),
            wait=True,
        )


def _collection_count(client: QdrantClient) -> int:
    counted = client.count(collection_name=COLLECTION_NAME, exact=True)
    return int(counted.count)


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
