import unittest
from types import SimpleNamespace

from qdrant_client import models

from s1rag.ingest.chunk import Chunk
from s1rag.ingest.index import (
    _chunks_to_embed,
    _collection_count,
    _delete_point_ids,
    _payload,
)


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


class ResumeTests(unittest.TestCase):
    def test_matching_payload_is_skipped_and_changed_text_is_not(self) -> None:
        same = _chunk("same text", "same")
        changed = _chunk("new text", "changed")
        stored_changed = _payload(changed)
        stored_changed["text"] = "old text"
        store = _Store({same.id: _payload(same), changed.id: stored_changed})
        fresh = _chunks_to_embed(store, [same, changed], {same.id, changed.id})
        self.assertEqual([chunk.id for chunk in fresh], ["changed"])

    def test_tuple_section_path_still_matches(self) -> None:
        chunk = _chunk("body", "same")
        payload = _payload(chunk)
        payload["section_path"] = tuple(payload["section_path"])
        store = _Store({chunk.id: payload})
        self.assertEqual(_chunks_to_embed(store, [chunk], {chunk.id}), [])

    def test_stale_points_are_gone_before_the_count(self) -> None:
        store = _Store({"match": {"text": "kept"}, "stale": {"text": "old"}, "also-stale": {"text": "old"}})
        stored = set(store.points)
        emitted = {"match", "brand-new"}
        _delete_point_ids(store, stored - emitted)
        # brand-new is not in the store yet; the count is points that remain after the delete.
        self.assertEqual(set(store.points), {"match"})
        self.assertEqual(_collection_count(store), 1)


if __name__ == "__main__":
    unittest.main()
