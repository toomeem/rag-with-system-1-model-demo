"""chunk_lineage: what S1 repair answered about each flagged chunk and what was done, for show-chunk.

One SQLite table, replaced whole by each build with ingest.s1 on.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path

from s1rag.ingest.chunk import Chunk
from s1rag.ingest.enrich import page_url
from s1rag.ingest.repair import Repair
from s1rag.schemas import ChunkVerdict

_TABLE = """
         CREATE TABLE chunk_lineage
         (
             chunk_id   TEXT PRIMARY KEY,
             page_url   TEXT    NOT NULL,
             position   INTEGER NOT NULL,
             chunk      TEXT    NOT NULL,
             verdict    TEXT    NOT NULL,
             applied    TEXT    NOT NULL,
             note       TEXT    NOT NULL,
             result_ids TEXT    NOT NULL
         ) \
         """
_COLUMNS = "chunk, verdict, applied, note, result_ids"


@contextmanager
def open_new_lineage(path: Path) -> Iterator[sqlite3.Connection]:
    """A connection to an emptied chunk_lineage table, committed only when the block finishes.

    A build that stops partway rolls back, so show-chunk never reads half of one build.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    # No implicit transactions: sqlite3 would commit the DROP at once, outside the one the rows go in.
    connection = sqlite3.connect(path, timeout=30, isolation_level=None)
    try:
        connection.execute("BEGIN IMMEDIATE")
        connection.execute("DROP TABLE IF EXISTS chunk_lineage")
        connection.execute(_TABLE)
        connection.execute("CREATE INDEX chunk_lineage_page ON chunk_lineage (page_url, position)")
        yield connection
        connection.execute("COMMIT")
    finally:
        # Closing with the transaction still open rolls it back.
        connection.close()


def store_repairs(connection: sqlite3.Connection, repairs: list[Repair]) -> None:
    connection.executemany(
        f"INSERT INTO chunk_lineage (chunk_id, page_url, position, {_COLUMNS}) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        [
            (
                repair.chunk.id,
                page_url(repair.chunk.url),
                repair.chunk.position,
                json.dumps(asdict(repair.chunk), ensure_ascii=False),
                repair.verdict.model_dump_json(),
                repair.applied,
                repair.note,
                json.dumps(repair.result_ids),
            )
            for repair in repairs
        ],
    )


def read_repair(path: Path, chunk_id: str) -> Repair | None:
    """The row of the chunk with this id before repair, or of the chunk whose text the stored chunk now holds."""
    with _open_read_only(path) as connection:
        row = connection.execute(
            f"""
            SELECT {_COLUMNS} FROM chunk_lineage
            WHERE chunk_id = ? OR EXISTS (SELECT 1 FROM json_each(result_ids) WHERE value = ?)
            ORDER BY chunk_id = ? DESC, position
            """,
            (chunk_id, chunk_id, chunk_id),
        ).fetchone()
    return None if row is None else _repair(row)


def read_page_repairs(path: Path, url: str) -> list[Repair]:
    """Every judged chunk of the page, in page order."""
    with _open_read_only(path) as connection:
        rows = connection.execute(
            f"SELECT {_COLUMNS} FROM chunk_lineage WHERE page_url = ? ORDER BY position, chunk_id", (page_url(url),)
        ).fetchall()
    return [_repair(row) for row in rows]


@contextmanager
def _open_read_only(path: Path) -> Iterator[sqlite3.Connection]:
    if not path.is_file():
        raise RuntimeError(f"no chunk lineage at {path}; build the index with ingest.s1 on")
    connection = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True, timeout=30)
    try:
        yield connection
    finally:
        connection.close()


def _repair(row: tuple[str, str, str, str, str]) -> Repair:
    chunk, verdict, applied, note, result_ids = row
    fields = json.loads(chunk)
    stored = Chunk(**{**fields, "section_path": tuple(fields["section_path"]), "qc_flags": tuple(fields["qc_flags"])})
    return Repair(stored, ChunkVerdict.model_validate_json(verdict), applied, note, tuple(json.loads(result_ids)))
