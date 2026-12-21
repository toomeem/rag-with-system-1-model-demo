import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import httpx

from s1rag.llm.client import Usage
from s1rag.pipeline.rerank import RERANK_URL, request_rerank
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


class RequestRerankTests(unittest.TestCase):
    def setUp(self) -> None:
        self.settings = settings_with_fake_keys()
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.settings.store.llm_cache_path = Path(directory.name) / "cache.sqlite"
        self.candidates = [replace(chunk("a"), header="GTA VI › a"), chunk("b"), chunk("c")]

    def test_posts_every_candidate_under_its_header_and_maps_results_back(self) -> None:
        with patch("s1rag.pipeline.rerank.httpx.post", return_value=_ok()) as post:
            reranking = request_rerank(self.settings, "Who is Lucia?", self.candidates)
        post.assert_called_once_with(
            RERANK_URL,
            json={
                "model": "cohere/rerank-5-pro",
                "query": "Who is Lucia?",
                "documents": ["GTA VI › a\ntext of a", "text of b", "text of c"],
                "top_n": 12,
            },
            headers={"Authorization": "Bearer openrouter-test-key"},
            timeout=30,
        )
        self.assertEqual([(ranked.chunk.id, ranked.relevance) for ranked in reranking.chunks], [("c", 0.91), ("a", 0.4)])
        self.assertEqual(reranking.chunks[1].chunk.text, "text of a")
        usage = reranking.usage
        self.assertEqual((usage.model, usage.input_tokens, usage.cost_usd), ("cohere/rerank-5-pro", 1200, 0.00006))

    def test_a_busy_server_is_retried_and_a_rejected_request_is_not(self) -> None:
        responses = [httpx.Response(503, text="busy"), _ok()]
        with patch("s1rag.pipeline.rerank.httpx.post", side_effect=responses) as post, \
                patch("s1rag.pipeline.rerank.time.sleep"):
            request_rerank(self.settings, "Who is Lucia?", self.candidates)
        self.assertEqual(post.call_count, 2)
        refused = httpx.Response(402, text='{"error":{"message":"Insufficient credits"}}')
        with patch("s1rag.pipeline.rerank.httpx.post", return_value=refused) as post:
            with self.assertRaisesRegex(RuntimeError, r"402.*Insufficient credits"):
                request_rerank(self.settings, "Who is Jason?", self.candidates)
        post.assert_called_once()

    def test_a_repeat_is_replayed_and_another_question_misses(self) -> None:
        with patch("s1rag.pipeline.rerank.httpx.post", side_effect=[_ok(), _ok()]) as post:
            first = request_rerank(self.settings, "Who is Lucia?", self.candidates)
            second = request_rerank(self.settings, "Who is Lucia?", self.candidates)
            request_rerank(self.settings, "Who is Jason?", self.candidates)
        self.assertEqual(post.call_count, 2)
        self.assertEqual(second.chunks, first.chunks)
        self.assertEqual(second.usage, first.usage.model_copy(update={"cached": True}))
        self.assertIsInstance(second.usage, Usage)


if __name__ == "__main__":
    unittest.main()
