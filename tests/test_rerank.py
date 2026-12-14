import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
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
        reranking = read_reranking(_BODY, candidates, "cohere/rerank-5-pro", 0.3, cached=False)
        self.assertEqual([ranked.chunk.id for ranked in reranking.chunks], ["c", "a"])
        self.assertEqual([ranked.relevance for ranked in reranking.chunks], [0.91, 0.4])
        self.assertEqual(reranking.model, "cohere/rerank-5-pro")
        self.assertEqual(reranking.tokens, 1200)
        self.assertAlmostEqual(reranking.cost_usd, 0.00006)

    def test_response_without_cost_raises(self) -> None:
        body = {**_BODY, "usage": {"total_tokens": 1200}}
        with self.assertRaisesRegex(ValidationError, "usage.cost"):
            read_reranking(body, [chunk("a"), chunk("b"), chunk("c")], "cohere/rerank-5-pro", 0.3, cached=False)


class RequestRerankTests(unittest.TestCase):
    def setUp(self) -> None:
        self.settings = settings_with_fake_keys()
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.settings.store.llm_cache_path = Path(directory.name) / "cache.sqlite"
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

    def test_a_chunk_with_a_header_is_reranked_under_it(self) -> None:
        candidates = [replace(chunk("a"), header="GTA VI › a"), chunk("b"), chunk("c")]
        with patch("s1rag.pipeline.rerank.httpx.post", return_value=_ok()) as post:
            reranking = request_rerank(self.settings, "Who is Lucia?", candidates)
        self.assertEqual(post.call_args.kwargs["json"]["documents"], ["GTA VI › a\ntext of a", "text of b", "text of c"])
        self.assertEqual(reranking.chunks[1].chunk.text, "text of a")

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

    def test_a_repeated_request_is_served_from_the_cache_with_the_first_call_numbers(self) -> None:
        with patch("s1rag.pipeline.rerank.httpx.post", return_value=_ok()) as post:
            first = request_rerank(self.settings, "Who is Lucia?", self.candidates)
            second = request_rerank(self.settings, "Who is Lucia?", self.candidates)
        post.assert_called_once()
        self.assertFalse(first.cached)
        self.assertTrue(second.cached)
        self.assertEqual(second.chunks, first.chunks)
        self.assertEqual((second.cost_usd, second.latency_s), (first.cost_usd, first.latency_s))

    def test_a_different_question_or_candidate_list_misses(self) -> None:
        with patch("s1rag.pipeline.rerank.httpx.post", side_effect=[_ok(), _ok(), _ok()]) as post:
            request_rerank(self.settings, "Who is Lucia?", self.candidates)
            request_rerank(self.settings, "Who is Jason?", self.candidates)
            request_rerank(self.settings, "Who is Lucia?", [chunk("a"), chunk("b"), chunk("d")])
        self.assertEqual(post.call_count, 3)

    def test_a_failed_request_is_not_cached(self) -> None:
        refused = httpx.Response(402, text="no credits")
        with patch("s1rag.pipeline.rerank.httpx.post", side_effect=[refused, _ok()]) as post:
            with self.assertRaises(RuntimeError):
                request_rerank(self.settings, "Who is Lucia?", self.candidates)
            reranking = request_rerank(self.settings, "Who is Lucia?", self.candidates)
        self.assertEqual(post.call_count, 2)
        self.assertFalse(reranking.cached)

    def test_uses_provided_httpx_client_when_given(self) -> None:
        client = httpx.Client(transport=httpx.MockTransport(lambda _request: _ok()))
        self.addCleanup(client.close)
        with patch("s1rag.pipeline.rerank.httpx.post") as module_post:
            reranking = request_rerank(self.settings, "Who is Lucia?", self.candidates, client=client)
        module_post.assert_not_called()
        self.assertEqual([ranked.chunk.id for ranked in reranking.chunks], ["c", "a"])


if __name__ == "__main__":
    unittest.main()
