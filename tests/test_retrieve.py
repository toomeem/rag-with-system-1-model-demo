import unittest
from types import SimpleNamespace

from pydantic import ValidationError

from s1rag.ingest.collection import DENSE_VECTOR, SPARSE_VECTOR
from s1rag.pipeline.retrieve import RRF_K, merge_hits, reciprocal_rank_fusion, retrieve_chunks
from tests.support import settings_with_fake_keys


class _Hit:
    def __init__(self, point_id: str, **payload: object) -> None:
        self.id = point_id
        self.payload = payload


def _hit(point_id: str, text: str) -> _Hit:
    return _Hit(
        point_id,
        text=text,
        url=f"https://gta.wiki/w/{point_id}",
        section_path=["Page"],
        position=0,
        prev_id=None,
        next_id=None,
        source_role="primary",
    )


class RetrieveTests(unittest.TestCase):
    def test_a_shared_hit_outranks_a_single_list_and_ties_break_by_id(self) -> None:
        fused = reciprocal_rank_fusion([["both", "b"], ["both", "a"]])
        self.assertEqual(fused, [("both", 2 / (RRF_K + 1)), ("a", 1 / (RRF_K + 2)), ("b", 1 / (RRF_K + 2))])

    def test_merge_keeps_dense_payload_and_fused_order(self) -> None:
        dense = [_hit("both", "dense text"), _hit("dense-only", "dense")]
        sparse = [_Hit(point_id="both", text="sparse text")]
        merged = merge_hits(dense, sparse)
        self.assertEqual([(chunk.id, chunk.text) for chunk, _score in merged], [("both", "dense text"), ("dense-only", "dense")])

    def test_a_payload_missing_a_field_raises(self) -> None:
        with self.assertRaises(ValidationError):
            merge_hits([_Hit("bare", url="https://gta.wiki/w/bare")], [])


class _Qdrant:
    """Answers each search with one hit named after the vector it searched."""

    def __init__(self) -> None:
        self.searches: list[tuple[str, int]] = []

    def query_batch_points(self, *, collection_name: str, requests: list[object]) -> list[SimpleNamespace]:
        del collection_name
        responses: list[SimpleNamespace] = []
        for request in requests:
            self.searches.append((request.using, request.limit))
            responses.append(SimpleNamespace(points=[_hit(request.using, f"{request.using} text")]))
        return responses


class RetrieveChunksTests(unittest.TestCase):
    def test_searches_both_vectors_and_fuses_them(self) -> None:
        qdrant = _Qdrant()
        chunks = retrieve_chunks(qdrant, settings_with_fake_keys(), "Who is Lucia?", [0.1, 0.2])
        self.assertEqual(qdrant.searches, [(DENSE_VECTOR, 40), (SPARSE_VECTOR, 40)])
        self.assertEqual(sorted(chunk.id for chunk, _score in chunks), [DENSE_VECTOR, SPARSE_VECTOR])


if __name__ == "__main__":
    unittest.main()
