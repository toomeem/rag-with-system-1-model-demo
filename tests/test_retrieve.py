import unittest
from types import SimpleNamespace

from s1rag.ingest.index import DENSE_VECTOR, SPARSE_VECTOR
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
    def test_shared_hit_outranks_a_single_list(self) -> None:
        fused = reciprocal_rank_fusion([["both", "dense-only"], ["both", "sparse-only"]])
        scores = dict(fused)
        self.assertGreater(scores["both"], scores["dense-only"])
        self.assertGreater(scores["both"], scores["sparse-only"])
        self.assertEqual(fused[0][0], "both")

    def test_rank_one_uses_the_fusion_constant(self) -> None:
        fused = reciprocal_rank_fusion([["only"]])
        self.assertEqual(fused, [("only", 1.0 / (RRF_K + 1))])

    def test_equal_scores_break_ties_by_id(self) -> None:
        fused = reciprocal_rank_fusion([["b"], ["a"]])
        self.assertEqual([point_id for point_id, _score in fused], ["a", "b"])

    def test_negative_k_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            reciprocal_rank_fusion([["a"]], k=-1)

    def test_merge_keeps_dense_payload_and_fused_order(self) -> None:
        dense = [_hit("both", "dense text"), _hit("dense-only", "dense")]
        sparse = [_Hit(point_id="both", text="sparse text", url="https://gta.wiki/w/both", section_path=[], position=1)]
        merged = merge_hits(dense, sparse)
        self.assertEqual([chunk.id for chunk in merged], ["both", "dense-only"])
        self.assertEqual(merged[0].text, "dense text")
        self.assertEqual(merged[0].source_role, "primary")

    def test_the_header_is_read_when_the_build_stored_one(self) -> None:
        enriched = _hit("a", "text")
        enriched.payload["header"] = "GTA VI › Page"
        self.assertEqual([chunk.header for chunk in merge_hits([enriched, _hit("b", "text")], [])], ["GTA VI › Page", None])

    def test_missing_text_raises(self) -> None:
        with self.assertRaises(RuntimeError):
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
        self.assertEqual(sorted(chunk.id for chunk in chunks), [DENSE_VECTOR, SPARSE_VECTOR])


if __name__ == "__main__":
    unittest.main()
