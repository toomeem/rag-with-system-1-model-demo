"""Build or rebuild the Qdrant collection; record ingest_s1 and the embedder on the build."""

from __future__ import annotations

import hashlib
import multiprocessing
import re
import sqlite3
from collections import deque
from collections.abc import Iterator
from concurrent.futures import Future, ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from qdrant_client import QdrantClient, models

from s1rag.config import Settings, load_settings
from s1rag.ingest.chunk import Chunk, chunk_markdown, indexed_text
from s1rag.ingest.dedupe import canonical_pages, first_copies, text_key
from s1rag.ingest.enrich import request_enriched_chunks
from s1rag.ingest.extract import canonical_url, extract_page
from s1rag.ingest.lineage import open_new_lineage, store_repairs
from s1rag.ingest.qdrant_server import open_qdrant
from s1rag.ingest.quality import Bands, flag_chunks, flag_near_duplicates, without_banner_lines
from s1rag.ingest.repair import Repair, request_page_repair
from s1rag.ingest.snapshot import iter_snapshot_pages, roles_by_url
from s1rag.llm.embed import DENSE_DIMENSIONS, embed_texts, embedding_cost_usd, open_embedding_client

COLLECTION_NAME = "chunks"
DENSE_VECTOR = "dense"
SPARSE_VECTOR = "sparse"

_TERM = re.compile(r"\w+")
_DELETE_BATCH = 256
# Pages per extraction window: enough to keep every worker busy, few enough to bound the chunks held in memory.
_EXTRACT_WINDOW = 2000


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
    # Zero in a build without ingestion S1. A cached call counts, at the cost of its first call.
    s1_calls: int
    s1_cost_usd: float


@dataclass
class _Stats:
    pages: int = 0
    skipped_pages: int = 0
    skipped_existing: int = 0
    # Stored chunks whose text and vectors stood but whose neighbours, section or role changed.
    relinked: int = 0
    repeated_chunks: int = 0
    chunks: int = 0
    tokens: int = 0
    s1_calls: int = 0
    s1_cost_usd: float = 0.0


@dataclass
class _Emitted:
    """What the walk has produced so far: point ids, the texts behind them, and their simhashes."""

    ids: set[str] = field(default_factory=set)
    texts: set[bytes] = field(default_factory=set)
    simhashes: Bands = field(default_factory=dict)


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


def recreate_chunks_collection(client: QdrantClient, *, ingest_s1: bool, embedder: str) -> None:
    """Replace the collection. Metadata stores ingest_s1 for the experiment runner, and the embedder for a rebuild."""
    if client.collection_exists(COLLECTION_NAME):
        client.delete_collection(COLLECTION_NAME)
    _create_chunks_collection(client, ingest_s1=ingest_s1, embedder=embedder)


def _create_chunks_collection(client: QdrantClient, *, ingest_s1: bool, embedder: str) -> None:
    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=_dense_vectors(),
        sparse_vectors_config=_sparse_vectors(),
        hnsw_config=_hnsw_config(),
        optimizers_config=models.OptimizersConfigDiff(max_optimization_threads=1),
        on_disk_payload=True,
        metadata={"ingest_s1": ingest_s1, "embedder": embedder},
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
    metadata = _metadata(client)
    if not isinstance(metadata, dict) or not isinstance(metadata.get("ingest_s1"), bool):
        raise RuntimeError("index build is missing ingest_s1")
    return bool(metadata["ingest_s1"])


def read_build_complete(client: QdrantClient) -> bool:
    """False while a build is still writing, or after one stopped partway."""
    metadata = _metadata(client)
    return isinstance(metadata, dict) and metadata.get("complete") is True


def record_index_counts(client: QdrantClient, *, ingest_s1: bool, embedder: str, pages: int, chunks: int) -> None:
    client.update_collection(
        collection_name=COLLECTION_NAME,
        metadata={"ingest_s1": ingest_s1, "embedder": embedder, "pages": pages, "chunks": chunks, "complete": True},
    )


def upsert_chunks(client: QdrantClient, chunks: list[Chunk], vectors: list[list[float]]) -> None:
    points = [
        models.PointStruct(
            id=chunk.id,
            vector={DENSE_VECTOR: vector, SPARSE_VECTOR: sparse_term_vector(chunk.indexed_text)},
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
        "qc_flags": list(chunk.qc_flags),
        "header": chunk.header,
    }


def rebuild_index() -> IndexBuild:
    """Extract and chunk the frozen snapshot, and bring the local collection in line with it.

    A stored build of the same kind keeps the vectors of chunks whose text is unchanged (see _open_collection).
    """
    settings = load_settings()
    saved = list(iter_snapshot_pages())
    if not saved:
        raise RuntimeError("snapshot has no pages to index")
    pages = _read_canonical_pages(saved)
    roles = roles_by_url()
    qdrant = open_qdrant(settings)
    try:
        stored = _open_collection(qdrant, settings.ingest.s1, settings.embedder.model)
        stats, emitted = _write_pages(qdrant, settings, pages, roles, stored)
        _delete_point_ids(qdrant, stored - emitted)
        total_chunks = _collection_count(qdrant)
        record_index_counts(
            qdrant, ingest_s1=settings.ingest.s1, embedder=settings.embedder.model, pages=stats.pages,
            chunks=total_chunks,
        )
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
        s1_calls=stats.s1_calls,
        s1_cost_usd=stats.s1_cost_usd,
    )


def _read_canonical_pages(saved: list[tuple[str, Path]]) -> list[tuple[str, Path]]:
    """Leave out a saved URL when it is a second copy of another page. Crawl order is kept."""
    canonical_of = {url: canonical_url(path.read_bytes(), url) for url, path in saved}
    kept = canonical_pages(canonical_of)
    return [(url, path) for url, path in saved if url in kept]


def _open_collection(client: QdrantClient, ingest_s1: bool, embedder: str) -> set[str]:
    """The stored point ids when the collection can be reused, else an empty new collection.

    A build with the same ingest_s1 and embedder is reused whether it finished or stopped partway, so a rebuild
    embeds only the chunks whose text changed. It is marked unfinished first, so no arm runs on it until it is done.
    """
    if client.collection_exists(COLLECTION_NAME) and reusable_build(_metadata(client), ingest_s1, embedder):
        client.update_collection(
            collection_name=COLLECTION_NAME,
            metadata={"ingest_s1": ingest_s1, "embedder": embedder, "complete": False},
        )
        stored = _stored_point_ids(client)
        print(f"reusing the stored index; {len(stored)} chunks already stored", flush=True)
        return stored
    recreate_chunks_collection(client, ingest_s1=ingest_s1, embedder=embedder)
    return set()


def reusable_build(metadata: object, ingest_s1: bool, embedder: str) -> bool:
    """A vector from another embedder, or text without or with S1 repair, would not match this build's."""
    if not isinstance(metadata, dict):
        return False
    return metadata.get("ingest_s1") is ingest_s1 and metadata.get("embedder") == embedder


def _metadata(client: QdrantClient) -> object:
    return client.get_collection(COLLECTION_NAME).config.metadata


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
    """Extract pages in worker processes and embed in threads, while this thread dedupes and writes to Qdrant.

    With ingest.s1 on, each deduped page is repaired and enriched by S1 before its chunks are compared with the
    stored ones.
    """
    stats = _Stats()
    pending: list[Chunk] = []
    emitted = _Emitted()
    batch_size = settings.embedder.batch_size
    work = [(url, path, roles.get(url)) for url, path in pages]
    # spawn, not fork: a forked worker would copy this process's open clients and threads.
    extractors = ProcessPoolExecutor(mp_context=multiprocessing.get_context("spawn"))
    with extractors, _EmbeddingQueue(qdrant, settings, stats) as embeddings:
        ready = _dedupe_and_record_pages(_extracted_pages(extractors, work), stats, emitted)
        if settings.ingest.s1:
            ready = _request_repaired_pages(ready, settings, stats)
        for number, chunks in enumerate(ready, start=1):
            _queue_chunks(qdrant, chunks, pending, stats, stored, emitted)
            while len(pending) >= batch_size:
                embeddings.submit(pending[:batch_size])
                del pending[:batch_size]
            if number % 200 == 0:
                print(
                    f"stored {number} of {len(work)} pages; new {stats.chunks}, "
                    f"already stored {stats.skipped_existing} ({stats.relinked} with new links); "
                    f"S1 {stats.s1_calls} calls, ${stats.s1_cost_usd:.2f}",
                    flush=True,
                )
        if pending:
            embeddings.submit(pending)
    return stats, emitted.ids


def read_page_chunks(page: tuple[str, Path, str | None]) -> list[Chunk] | None:
    """A saved page's chunks with their QC flags, or None when it has no text.

    Reads the file; runs in a worker process. near_duplicate is flagged later, against the pages before this one.
    """
    url, path, role = page
    extracted = extract_page(path.read_bytes(), url)
    if extracted is None or not extracted.markdown.strip():
        return None
    chunks = without_banner_lines(chunk_markdown(extracted.markdown, url, role))
    return flag_chunks(chunks, extracted.link_texts)


def _extracted_pages(
        pool: ProcessPoolExecutor,
        work: list[tuple[str, Path, str | None]],
) -> Iterator[list[Chunk] | None]:
    """Each page's chunks in crawl order, which first_copies needs so a resumed build keeps the same copy of a text.

    The next window is extracted while this one is consumed; extracting all pages ahead would hold every chunk in
    memory while the embedder catches up.
    """
    ahead: Iterator[list[Chunk] | None] | None = None
    for start in range(0, len(work), _EXTRACT_WINDOW):
        window = pool.map(read_page_chunks, work[start: start + _EXTRACT_WINDOW], chunksize=16)
        if ahead is not None:
            yield from ahead
        ahead = window
    if ahead is not None:
        yield from ahead


def _dedupe_and_record_pages(
        pages: Iterator[list[Chunk] | None],
        stats: _Stats,
        emitted: _Emitted,
) -> Iterator[list[Chunk]]:
    """Each page's chunks without the texts an earlier page stored, and with near-duplicates flagged.

    Counts the pages and records each page's texts and simhashes in `emitted` as it goes, so it must be read in
    crawl order: the first page to carry a text keeps it, and a resumed build walks the same order.
    """
    for page_chunks in pages:
        if page_chunks is None:
            stats.skipped_pages += 1
            continue
        stats.pages += 1
        chunks = first_copies(page_chunks, emitted.texts)
        stats.repeated_chunks += len(page_chunks) - len(chunks)
        chunks, simhashes = flag_near_duplicates(chunks, emitted.simhashes)
        emitted.texts.update(text_key(chunk.text) for chunk in chunks)
        for band, values in simhashes.items():
            emitted.simhashes.setdefault(band, []).extend(values)
        yield chunks


@dataclass(frozen=True)
class _S1Page:
    chunks: list[Chunk]
    repairs: list[Repair]
    calls: int
    cost_usd: float


def request_s1_page(settings: Settings, chunks: list[Chunk]) -> _S1Page:
    """Repair one page's flagged chunks, then give every chunk left its header. Calls S1; runs in a thread."""
    repaired, repair_calls = request_page_repair(settings, chunks)
    enriched, enrich_calls = request_enriched_chunks(settings, repaired.chunks)
    calls = [*repair_calls, *enrich_calls]
    return _S1Page(enriched, repaired.repairs, len(calls), sum(call.cost_usd for call in calls))


def _request_repaired_pages(pages: Iterator[list[Chunk]], settings: Settings, stats: _Stats) -> Iterator[list[Chunk]]:
    """Each page's chunks after S1 repair and enrich, in the order given. Writes chunk_lineage as pages finish.

    ingest.s1_in_flight pages are with S1 at once, and ingest.s1_read_ahead pages are read ahead, so a page with many
    flagged chunks does not hold up the pages behind it.
    """
    read_ahead = settings.ingest.s1_read_ahead
    running: deque[Future[_S1Page]] = deque()
    pool = ThreadPoolExecutor(max_workers=settings.ingest.s1_in_flight)
    try:
        with open_new_lineage(settings.store.lineage_path) as lineage:
            for chunks in pages:
                running.append(pool.submit(request_s1_page, settings, chunks))
                if len(running) >= read_ahead:
                    yield _record_s1_page(running.popleft().result(), stats, lineage)
            while running:
                yield _record_s1_page(running.popleft().result(), stats, lineage)
    finally:
        # A build that failed stops paying for the pages it had read ahead.
        pool.shutdown(cancel_futures=True)


def _record_s1_page(page: _S1Page, stats: _Stats, lineage: sqlite3.Connection) -> list[Chunk]:
    store_repairs(lineage, page.repairs)
    stats.s1_calls += page.calls
    stats.s1_cost_usd += page.cost_usd
    return page.chunks


def _queue_chunks(
    qdrant: QdrantClient,
    chunks: list[Chunk],
    pending: list[Chunk],
    stats: _Stats,
    stored: set[str],
    emitted: _Emitted,
) -> None:
    """Queue one page's chunks for embedding, less the ones the stored index already holds unchanged."""
    emitted.ids.update(chunk.id for chunk in chunks)
    fresh, relinked = _sort_stored_chunks(qdrant, chunks, stored)
    _overwrite_payloads(qdrant, relinked)
    stats.skipped_existing += len(chunks) - len(fresh)
    stats.relinked += len(relinked)
    pending.extend(fresh)


def _sort_stored_chunks(
        client: QdrantClient,
        chunks: list[Chunk],
        stored: set[str],
) -> tuple[list[Chunk], list[Chunk]]:
    """The chunks to embed, and the stored chunks whose text is unchanged but whose other payload is not."""
    present = [chunk.id for chunk in chunks if chunk.id in stored]
    payloads = read_stored_payloads(client, present)
    fresh: list[Chunk] = []
    relinked: list[Chunk] = []
    for chunk in chunks:
        payload = payloads.get(chunk.id)
        if payload is None or not _same_indexed_text(chunk, payload):
            fresh.append(chunk)
        elif not _same_payload(chunk, payload):
            relinked.append(chunk)
    return fresh, relinked


def _same_indexed_text(chunk: Chunk, payload: dict) -> bool:
    # Both vectors are made from the header and the text alone, so a chunk whose neighbours moved keeps them.
    return indexed_text(payload.get("header"), payload.get("text", "")) == chunk.indexed_text


def _overwrite_payloads(client: QdrantClient, chunks: list[Chunk]) -> None:
    if not chunks:
        return
    operations = [
        models.OverwritePayloadOperation(
            overwrite_payload=models.SetPayload(payload=_payload(chunk), points=[chunk.id])
        )
        for chunk in chunks
    ]
    client.batch_update_points(collection_name=COLLECTION_NAME, update_operations=operations)


def read_stored_payloads(client: QdrantClient, point_ids: list[str]) -> dict[str, dict]:
    if not point_ids:
        return {}
    points = client.retrieve(
        collection_name=COLLECTION_NAME,
        ids=point_ids,
        with_payload=True,
        with_vectors=False,
    )
    return {str(point.id): dict(point.payload or {}) for point in points}


def _same_payload(chunk: Chunk, payload: dict) -> bool:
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


class _EmbeddingQueue:
    """Embedding requests in flight in threads. Each batch is upserted on the caller's thread when it returns.

    One request at a time left the build waiting on the network for most of an hour; the Qdrant client stays on one
    thread.
    """

    def __init__(self, qdrant: QdrantClient, settings: Settings, stats: _Stats) -> None:
        self._qdrant = qdrant
        self._settings = settings
        self._stats = stats
        self._client = open_embedding_client(settings)
        self._pool = ThreadPoolExecutor(max_workers=settings.embedder.in_flight)
        self._running: deque[tuple[list[Chunk], Future]] = deque()

    def __enter__(self) -> _EmbeddingQueue:
        return self

    def __exit__(self, error_type: object, error: object, traceback: object) -> None:
        try:
            if error_type is None:
                while self._running:
                    self._upsert_oldest()
        finally:
            self._pool.shutdown(cancel_futures=True)

    def submit(self, chunks: list[Chunk]) -> None:
        """Send a batch, first upserting the oldest when as many as in_flight are out."""
        while len(self._running) >= self._settings.embedder.in_flight:
            self._upsert_oldest()
        future = self._pool.submit(
            embed_texts,
            self._client,
            [chunk.indexed_text for chunk in chunks],
            model=self._settings.embedder.model,
            batch_size=len(chunks),
            max_retries=self._settings.models.defaults.max_retries,
        )
        self._running.append((chunks, future))

    def _upsert_oldest(self) -> None:
        chunks, future = self._running.popleft()
        vectors, usage = future.result()
        upsert_chunks(self._qdrant, chunks, vectors)
        stats = self._stats
        stats.chunks += len(chunks)
        stats.tokens += usage.tokens
        print(
            f"upserted {stats.chunks} chunks from {stats.pages} pages "
            f"({stats.tokens} tokens, ${embedding_cost_usd(stats.tokens):.4f})",
            flush=True,
        )
