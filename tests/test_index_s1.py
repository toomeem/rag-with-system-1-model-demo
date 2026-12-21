import tempfile
import time
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from s1rag.ingest import collection, index
from s1rag.ingest.chunk import chunk_payload
from s1rag.ingest.lineage import read_page_repairs
from s1rag.ingest.repair import Repair, RepairedPage
from s1rag.llm.client import Decision, DecisionAnswers, Usage
from s1rag.llm.embed import DENSE_DIMENSIONS
from s1rag.schemas import ChunkVerdict
from tests.support import settings_with_fake_keys
from tests.test_index_resume import _chunk, _Store

URL = "https://gta.wiki/w/Page"


def _call(cost_usd: float) -> Decision:
    return Decision(answers=DecisionAnswers(), usage=Usage(model="nace-ai/drex-max", input_tokens=100, output_tokens=0, cost_usd=cost_usd, latency_s=0.1))


def _repair(chunk) -> Repair:
    verdict = ChunkVerdict(action="ok", action_probabilities={"ok": 0.9})
    return Repair(replace(chunk, qc_flags=("short",)), verdict, "ok", "", (chunk.id,))


class S1PageTests(unittest.TestCase):
    def test_a_page_is_repaired_then_what_is_left_is_enriched(self) -> None:
        settings = settings_with_fake_keys()
        chunks = [_chunk("first", "a"), _chunk("second", "b")]
        repaired = RepairedPage([chunks[1]], [_repair(chunks[0])])
        enriched = [replace(chunks[1], header="GTA VI › Page")]
        with (
            patch.object(index, "request_page_repair", return_value=(repaired, [_call(0.25)])) as repair,
            patch.object(index, "request_enriched_chunks", return_value=(enriched, [_call(0.5)])) as enrich,
        ):
            page = index.request_s1_page(settings, chunks)
        repair.assert_called_once_with(settings, chunks)
        enrich.assert_called_once_with(settings, [chunks[1]])
        self.assertEqual(page, index._S1Page(enriched, repaired.repairs, calls=2, cost_usd=0.75))


class RepairedPagesTests(unittest.TestCase):
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.settings = settings_with_fake_keys()
        self.settings.ingest.s1_in_flight = 2
        self.settings.store.lineage_path = Path(folder.name) / "chunk_lineage.sqlite"

    def test_pages_come_back_in_order_with_their_costs_counted_and_lineage_stored(self) -> None:
        pages = [[_chunk(f"text {number}", f"c{number}")] for number in range(7)]

        def s1_page(settings, chunks):
            # Later pages finish first, so order has to come from the queue and not from who returns first.
            time.sleep(0.02 if chunks[0].id == "c0" else 0)
            return index._S1Page(chunks, [_repair(chunks[0])], calls=2, cost_usd=0.5)

        stats = index._Stats()
        with patch.object(index, "request_s1_page", side_effect=s1_page):
            out = list(index._request_repaired_pages(iter(pages), self.settings, stats))
        self.assertEqual(out, pages)
        self.assertEqual((stats.s1_calls, stats.s1_cost_usd), (14, 3.5))
        stored = read_page_repairs(self.settings.store.lineage_path, URL)
        self.assertEqual(sorted(row.chunk.id for row in stored), [f"c{number}" for number in range(7)])

    def test_the_build_reads_s1_read_ahead_pages_before_waiting_on_the_oldest(self) -> None:
        self.settings.ingest.s1_read_ahead = 5
        pulled = []

        def pages():
            for number in range(9):
                pulled.append(number)
                yield [_chunk(f"text {number}", f"c{number}")]

        def s1_page(settings, chunks):
            return index._S1Page(chunks, [], calls=0, cost_usd=0)

        with patch.object(index, "request_s1_page", side_effect=s1_page):
            out = index._request_repaired_pages(pages(), self.settings, index._Stats())
            next(out)
            self.assertEqual(len(pulled), 5)
            self.assertEqual(len(list(out)), 8)

    def test_a_failed_page_stops_the_build_and_keeps_the_lineage_of_the_build_before(self) -> None:
        with patch.object(index, "request_s1_page", return_value=index._S1Page([], [_repair(_chunk("t", "old"))], 0, 0)):
            list(index._request_repaired_pages(iter([[_chunk("t", "old")]]), self.settings, index._Stats()))
        pages = [[_chunk(f"text {number}", f"c{number}")] for number in range(3)]
        with patch.object(index, "request_s1_page", side_effect=RuntimeError("S1 is down")):
            with self.assertRaisesRegex(RuntimeError, "S1 is down"):
                list(index._request_repaired_pages(iter(pages), self.settings, index._Stats()))
        stored = read_page_repairs(self.settings.store.lineage_path, URL)
        self.assertEqual([row.chunk.id for row in stored], ["old"])


class HeaderReuseTests(unittest.TestCase):
    def test_a_chunk_whose_header_changed_is_embedded_again(self) -> None:
        chunk = replace(_chunk("body", "same"), header="GTA VI › Page")
        stored = {**chunk_payload(chunk), "header": "Another GTA game › Page"}
        fresh, relinked = index._sort_stored_chunks(_Store({chunk.id: stored}), [chunk], {chunk.id})
        self.assertEqual((fresh, relinked), ([chunk], []))

    def test_a_chunk_with_the_same_header_and_text_keeps_its_vectors(self) -> None:
        chunk = replace(_chunk("body", "same"), header="GTA VI › Page")
        store = _Store({chunk.id: chunk_payload(chunk)})
        self.assertEqual(index._sort_stored_chunks(store, [chunk], {chunk.id}), ([], []))

    def test_a_payload_stored_before_headers_and_flags_reads_as_the_same_chunk(self) -> None:
        chunk = _chunk("body", "same")
        old = {key: value for key, value in chunk_payload(chunk).items() if key not in ("header", "qc_flags")}
        self.assertEqual(index._sort_stored_chunks(_Store({chunk.id: old}), [chunk], {chunk.id}), ([], []))

    def test_both_vectors_are_made_from_the_header_and_the_text(self) -> None:
        chunk = replace(_chunk("A sports car.", "same"), header="GTA VI › Sultan RS")
        self.assertEqual(chunk.indexed_text, "GTA VI › Sultan RS\nA sports car.")
        self.assertEqual(_chunk("A sports car.").indexed_text, "A sports car.")
        store = _Points()
        collection.upsert_chunks(store, [chunk], [[0.0] * DENSE_DIMENSIONS])
        (point,) = store.points
        self.assertEqual(point.vector[collection.SPARSE_VECTOR], collection.sparse_term_vector(chunk.indexed_text))
        self.assertEqual((point.payload["header"], point.payload["text"]), ("GTA VI › Sultan RS", "A sports car."))


class _Points:
    def __init__(self) -> None:
        self.points: list = []

    def upsert(self, collection_name: str, points: list) -> None:
        self.points.extend(points)


if __name__ == "__main__":
    unittest.main()
