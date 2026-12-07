"""Copy the embedded sqlite store onto the Qdrant server a batch at a time."""

from __future__ import annotations

import pickle
import sqlite3
from pathlib import Path

from qdrant_client import QdrantClient
from qdrant_client.http import models

# One batch is a few megabytes of Python floats. The full store is not.
_BATCH = 64
_PROGRESS = 8192


def copy_embedded_points(client: QdrantClient, database: Path, collection_name: str) -> int:
    """Upsert pickled points in rowid order. A later row replaces an older duplicate id."""
    copied = 0
    batch: list[models.PointStruct] = []
    for point in iter_embedded_points(database):
        batch.append(point)
        if len(batch) < _BATCH:
            continue
        copied = _upsert_batch(client, collection_name, batch, copied)
    if batch:
        copied = _upsert_batch(client, collection_name, batch, copied)
    return copied


def iter_embedded_points(database: Path):
    connection = sqlite3.connect(database)
    try:
        connection.execute("PRAGMA query_only = ON")
        cursor = connection.execute("SELECT point FROM points ORDER BY rowid")
        while True:
            rows = cursor.fetchmany(_BATCH)
            if not rows:
                break
            for (blob,) in rows:
                yield pickle.loads(blob)
    finally:
        connection.close()


def _upsert_batch(
        client: QdrantClient,
        collection_name: str,
        batch: list[models.PointStruct],
        copied: int,
) -> int:
    client.upsert(collection_name=collection_name, points=batch, wait=True)
    copied += len(batch)
    batch.clear()
    if copied % _PROGRESS == 0:
        print(f"copied {copied} embedded chunks", flush=True)
    return copied
