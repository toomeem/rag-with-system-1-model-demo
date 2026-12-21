import unittest
from dataclasses import replace
from types import SimpleNamespace

from qdrant_client import models

from s1rag.ingest.chunk import Chunk, chunk_payload
from s1rag.ingest.collection import COLLECTION_NAME, delete_point_ids, overwrite_payloads, reusable_build
from s1rag.ingest.index import _sort_stored_chunks


def _chunk(text: str, point_id: str = "same") -> Chunk:
    return Chunk(
        id=point_id,
        text=text,
        url="https://gta.wiki/w/Page#Section",
        section_path=("Page",),
        position=0,
        prev_id=None,
        next_id=None,
        source_role="primary",
    )


class _Store:
    def __init__(self, payloads: dict[str, dict]) -> None:
        self.points = dict(payloads)

    def retrieve(self, collection_name: str, ids: list[str], with_payload: bool, with_vectors: bool):
        return [
            SimpleNamespace(id=point_id, payload=self.points[point_id])
            for point_id in ids
            if point_id in self.points
        ]

    def delete(self, collection_name: str, points_selector: models.PointIdsList, wait: bool) -> None:
        for point_id in points_selector.points:
            self.points.pop(str(point_id), None)

    def count(self, collection_name: str, exact: bool):
        return SimpleNamespace(count=len(self.points))

    def batch_update_points(self, collection_name: str, update_operations: list) -> None:
        for operation in update_operations:
            change = operation.overwrite_payload
            for point_id in change.points:
                self.points[str(point_id)] = dict(change.payload)


class ResumeTests(unittest.TestCase):
    def test_matching_payload_is_skipped_and_changed_text_is_not(self) -> None:
        same = _chunk("same text", "same")
        changed = _chunk("new text", "changed")
        stored_changed = chunk_payload(changed)
        stored_changed["text"] = "old text"
        store = _Store({same.id: chunk_payload(same), changed.id: stored_changed})
        fresh, relinked = _sort_stored_chunks(store, [same, changed], {same.id, changed.id})
        self.assertEqual(([chunk.id for chunk in fresh], relinked), (["changed"], []))

    def test_tuple_section_path_still_matches(self) -> None:
        chunk = _chunk("body", "same")
        payload = chunk_payload(chunk)
        payload["section_path"] = tuple(payload["section_path"])
        store = _Store({chunk.id: payload})
        self.assertEqual(_sort_stored_chunks(store, [chunk], {chunk.id}), ([], []))

    def test_same_text_with_new_neighbours_keeps_its_vectors_and_gets_the_new_payload(self) -> None:
        chunk = replace(_chunk("body", "same"), next_id="new-neighbour")
        stored = {**chunk_payload(chunk), "next_id": "old-neighbour"}
        store = _Store({chunk.id: stored})
        fresh, relinked = _sort_stored_chunks(store, [chunk], {chunk.id})
        self.assertEqual((fresh, relinked), ([], [chunk]))
        overwrite_payloads(store, relinked)
        self.assertEqual(store.points[chunk.id]["next_id"], "new-neighbour")

    def test_a_chunk_not_stored_is_embedded(self) -> None:
        chunk = _chunk("body", "new")
        self.assertEqual(_sort_stored_chunks(_Store({}), [chunk], set()), ([chunk], []))


class ReusableBuildTests(unittest.TestCase):
    def test_a_finished_or_stopped_build_of_the_same_kind_is_reused(self) -> None:
        for complete in (True, False):
            metadata = {"ingest_s1": False, "embedder": "text-embedding-3-large", "complete": complete}
            with self.subTest(complete=complete):
                self.assertTrue(reusable_build(metadata, False, "text-embedding-3-large"))

    def test_another_ingest_setting_or_embedder_is_not(self) -> None:
        metadata = {"ingest_s1": False, "embedder": "text-embedding-3-large", "complete": True}
        self.assertFalse(reusable_build(metadata, True, "text-embedding-3-large"))
        self.assertFalse(reusable_build(metadata, False, "text-embedding-4"))
        # A build from before the embedder was recorded cannot prove its vectors match.
        self.assertFalse(reusable_build({"ingest_s1": False, "complete": True}, False, "text-embedding-3-large"))
        self.assertFalse(reusable_build(None, False, "text-embedding-3-large"))

    def test_stale_points_are_gone_before_the_count(self) -> None:
        store = _Store({"match": {"text": "kept"}, "stale": {"text": "old"}, "also-stale": {"text": "old"}})
        stored = set(store.points)
        emitted = {"match", "brand-new"}
        delete_point_ids(store, stored - emitted)
        # brand-new is not in the store yet; the count is points that remain after the delete.
        self.assertEqual(set(store.points), {"match"})
        self.assertEqual(store.count(collection_name=COLLECTION_NAME, exact=True).count, 1)


if __name__ == "__main__":
    unittest.main()
