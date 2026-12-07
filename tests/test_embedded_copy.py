import pickle
import sqlite3
import tempfile
import unittest
from pathlib import Path

from qdrant_client.http import models

from s1rag.ingest.embedded_copy import iter_embedded_points
from s1rag.ingest.index import _dense_vectors, _hnsw_config, _sparse_vectors


class EmbeddedCopyTests(unittest.TestCase):
    def test_reads_points_in_rowid_order(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            database = Path(tmp) / "storage.sqlite"
            self._write_points(database, [2, 1])
            loaded = [point.payload["n"] for point in iter_embedded_points(database)]
        self.assertEqual(loaded, [2, 1])

    def test_vectors_stay_cold_on_disk(self) -> None:
        dense = _dense_vectors()["dense"]
        sparse = _sparse_vectors()["sparse"].index
        graph = _hnsw_config()
        self.assertEqual(dense.memory, models.Memory.COLD)
        self.assertTrue(dense.on_disk)
        self.assertEqual(sparse.memory, models.Memory.COLD)
        self.assertTrue(sparse.on_disk)
        self.assertEqual(graph.memory, models.Memory.COLD)
        self.assertTrue(graph.on_disk)
        self.assertEqual(graph.max_indexing_threads, 1)

    def _write_points(self, database: Path, ids: list[int]) -> None:
        connection = sqlite3.connect(database)
        connection.execute("CREATE TABLE points (id TEXT PRIMARY KEY, point BLOB)")
        for point_id in ids:
            point = models.PointStruct(id=point_id, vector=[float(point_id)], payload={"n": point_id})
            connection.execute("INSERT INTO points VALUES (?, ?)", (str(point_id), pickle.dumps(point)))
        connection.commit()
        connection.close()


if __name__ == "__main__":
    unittest.main()
