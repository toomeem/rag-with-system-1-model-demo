import tempfile
import unittest
from pathlib import Path

from s1rag.ingest.chunk import Chunk
from s1rag.ingest.lineage import open_new_lineage, read_page_repairs, read_repair, store_repairs
from s1rag.ingest.repair import Repair
from s1rag.schemas import ChunkVerdict

URL = "https://gta.wiki/w/Vice_Beach"


def _repair(name: str, position: int, result_ids: tuple[str, ...], url: str = URL) -> Repair:
    chunk = Chunk(name, f"text of {name}", f"{url}#History", ("Vice Beach", "History"), position, None, "next", None,
                  ("short", "mid_sentence"))
    verdict = ChunkVerdict(action="clean", action_probabilities={"clean": 0.7, "ok": 0.3}, chrome_lines=[2])
    return Repair(chunk, verdict, "ok", "clean would keep 70% of the tokens, under 85%", result_ids)


class LineageTests(unittest.TestCase):
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "store" / "chunk_lineage.sqlite"

    def _store(self, repairs: list[Repair]) -> None:
        with open_new_lineage(self.path) as connection:
            store_repairs(connection, repairs)

    def test_a_row_reads_back_as_it_was_stored(self) -> None:
        stored = _repair("a", 0, ("a",))
        self._store([stored])
        self.assertEqual(read_repair(self.path, "a"), stored)
        self.assertIsNone(read_repair(self.path, "missing"))

    def test_a_stored_chunk_is_found_by_the_id_that_now_holds_its_text(self) -> None:
        self._store([_repair("a", 0, ("a",)), _repair("b", 1, ("a",)), _repair("c", 2, ("c", "c-2"))])
        self.assertEqual(read_repair(self.path, "a").chunk.id, "a")
        self.assertEqual(read_repair(self.path, "c-2").chunk.id, "c")

    def test_a_pages_rows_come_back_in_page_order_whatever_its_anchor(self) -> None:
        other = _repair("z", 0, ("z",), "https://gta.wiki/w/Vice_Beach_Pier")
        self._store([_repair("b", 1, ("b",)), other, _repair("a", 0, ("a",))])
        self.assertEqual([row.chunk.id for row in read_page_repairs(self.path, f"{URL}#Trivia")], ["a", "b"])

    def test_a_new_build_replaces_the_table_and_a_failed_one_leaves_it(self) -> None:
        self._store([_repair("a", 0, ("a",))])
        with self.assertRaises(RuntimeError), open_new_lineage(self.path) as connection:
            store_repairs(connection, [_repair("b", 0, ("b",))])
            raise RuntimeError("the build stopped")
        self.assertEqual([row.chunk.id for row in read_page_repairs(self.path, URL)], ["a"])
        self._store([_repair("b", 0, ("b",))])
        self.assertEqual([row.chunk.id for row in read_page_repairs(self.path, URL)], ["b"])

    def test_reading_before_any_s1_build_says_to_build_one(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "ingest.s1 on"):
            read_repair(self.path, "a")


if __name__ == "__main__":
    unittest.main()
