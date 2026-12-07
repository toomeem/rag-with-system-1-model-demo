import unittest
from unittest.mock import patch

import httpx
from pydantic import ValidationError

from s1rag.pipeline.rerank import RERANK_URL, read_reranking, request_rerank
from tests.support import chunk, settings_with_fake_keys

_BODY = {
    "model": "cohere/rerank-5-pro",
    "results": [
        {"index": 2, "relevance_score": 0.91, "document": {"text": "text of c"}},
        {"index": 0, "relevance_score": 0.4, "document": {"text": "text of a"}},
    ],
    "usage": {"total_tokens": 1200, "cost": 0.00006},
}


def _ok() -> httpx.Response:
    return httpx.Response(200, json=_BODY)


class ReadRerankingTests(unittest.TestCase):
    def test_maps_results_to_candidates_in_api_order(self) -> None:
        candidates = [chunk("a"), chunk("b"), chunk("c")]
        reranking = read_reranking(_BODY, candidates, "cohere/rerank-5-pro")
        self.assertEqual([ranked.chunk.id for ranked in reranking.chunks], ["c", "a"])
        self.assertEqual([ranked.relevance for ranked in reranking.chunks], [0.91, 0.4])
        self.assertEqual(reranking.model, "cohere/rerank-5-pro")
        self.assertEqual(reranking.tokens, 1200)
        self.assertAlmostEqual(reranking.cost_usd, 0.00006)

    def test_response_without_cost_raises(self) -> None:
        body = {**_BODY, "usage": {"total_tokens": 1200}}
        with self.assertRaisesRegex(ValidationError, "usage.cost"):
            read_reranking(body, [chunk("a"), chunk("b"), chunk("c")], "cohere/rerank-5-pro")


class RequestRerankTests(unittest.TestCase):
    def setUp(self) -> None:
        self.settings = settings_with_fake_keys()
        self.candidates = [chunk("a"), chunk("b"), chunk("c")]

    def test_posts_every_candidate_and_asks_for_the_keep_count(self) -> None:
        with patch("s1rag.pipeline.rerank.httpx.post", return_value=_ok()) as post:
            request_rerank(self.settings, "Who is Lucia?", self.candidates)
        post.assert_called_once_with(
            RERANK_URL,
            json={
                "model": "cohere/rerank-5-pro",
                "query": "Who is Lucia?",
                "documents": ["text of a", "text of b", "text of c"],
                "top_n": 12,
            },
            headers={"Authorization": "Bearer openrouter-test-key"},
            timeout=30,
        )

    def test_retries_a_busy_server_then_succeeds(self) -> None:
        responses = [httpx.Response(503, text="busy"), _ok()]
        with (
            patch("s1rag.pipeline.rerank.httpx.post", side_effect=responses) as post,
            patch("s1rag.pipeline.rerank.time.sleep") as sleep,
        ):
            reranking = request_rerank(self.settings, "Who is Lucia?", self.candidates)
        self.assertEqual(post.call_count, 2)
        sleep.assert_called_once_with(2.0)
        self.assertEqual(reranking.chunks[0].chunk.id, "c")

    def test_gives_up_after_max_retries(self) -> None:
        with (
            patch("s1rag.pipeline.rerank.httpx.post", side_effect=httpx.ConnectError("down")) as post,
            patch("s1rag.pipeline.rerank.time.sleep"),
        ):
            with self.assertRaises(httpx.ConnectError):
                request_rerank(self.settings, "Who is Lucia?", self.candidates)
        self.assertEqual(post.call_count, 3)

    def test_rejected_request_is_not_retried_and_shows_the_reason(self) -> None:
        refused = httpx.Response(402, text='{"error":{"message":"Insufficient credits"}}')
        with patch("s1rag.pipeline.rerank.httpx.post", return_value=refused) as post:
            with self.assertRaisesRegex(RuntimeError, r"402.*Insufficient credits"):
                request_rerank(self.settings, "Who is Lucia?", self.candidates)
        post.assert_called_once()


if __name__ == "__main__":
    unittest.main()
