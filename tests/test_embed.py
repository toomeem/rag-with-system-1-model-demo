import unittest

from s1rag.llm.embed import (
    DENSE_DIMENSIONS,
    _budget_wait,
    _is_out_of_credits,
    _parse_duration,
    _rate_limit_delay,
    embed_texts,
    embedding_cost_usd,
    get_embedding,
)


class _Usage:
    def __init__(self, prompt_tokens: int) -> None:
        self.prompt_tokens = prompt_tokens


class _Item:
    def __init__(self, index: int, embedding: list[float]) -> None:
        self.index = index
        self.embedding = embedding


class _Response:
    def __init__(self, data: list[_Item], usage: _Usage) -> None:
        self.data = data
        self.usage = usage


class _RawResponse:
    def __init__(self, response: _Response) -> None:
        self.headers: dict[str, str] = {}
        self._response = response

    def parse(self) -> _Response:
        return self._response


class _Embeddings:
    def __init__(self, *, dimensions: int | None = None) -> None:
        self.calls: list[list[str]] = []
        self._dimensions = dimensions

    @property
    def with_raw_response(self) -> "_Embeddings":
        return self

    def create(self, *, model: str, input: list[str], dimensions: int) -> _RawResponse:
        self.calls.append(list(input))
        width = self._dimensions or dimensions
        data = []
        for index, _text in enumerate(input):
            vector = [0.0] * width
            vector[0] = float(index)
            data.append(_Item(index, vector))
        data.reverse()
        return _RawResponse(_Response(data, _Usage(len(input))))


class _Client:
    def __init__(self, embeddings: _Embeddings) -> None:
        self.embeddings = embeddings


class EmbedTests(unittest.TestCase):
    def test_batches_keep_order_and_track_cost(self) -> None:
        embeddings = _Embeddings()
        client = _Client(embeddings)
        texts = [f"chunk {index}" for index in range(5)]
        vectors, usage = embed_texts(client, texts, model="text-embedding-3-large", batch_size=2, max_retries=0)
        self.assertEqual([len(call) for call in embeddings.calls], [2, 2, 1])
        self.assertEqual(embeddings.calls[0], texts[:2])
        self.assertEqual(len(vectors), 5)
        self.assertEqual(vectors[0][0], 0.0)
        self.assertEqual(vectors[1][0], 1.0)
        self.assertEqual(len(vectors[0]), DENSE_DIMENSIONS)
        self.assertEqual(usage.requests, 3)
        self.assertEqual(usage.tokens, 5)
        self.assertAlmostEqual(usage.cost_usd, embedding_cost_usd(5))

    def test_empty_input_does_not_call_the_api(self) -> None:
        embeddings = _Embeddings()
        vectors, usage = embed_texts(_Client(embeddings), [], max_retries=0)
        self.assertEqual(vectors, [])
        self.assertEqual(usage.requests, 0)
        self.assertEqual(embeddings.calls, [])

    def test_get_embedding_returns_one_vector(self) -> None:
        vector = get_embedding(_Client(_Embeddings()), "hello")
        self.assertEqual(len(vector), DENSE_DIMENSIONS)

    def test_wrong_dimensions_raise(self) -> None:
        client = _Client(_Embeddings(dimensions=3))
        with self.assertRaises(RuntimeError):
            embed_texts(client, ["hello"], batch_size=1, max_retries=0)

    def test_duration_and_rate_limit_wait(self) -> None:
        self.assertEqual(_parse_duration("1500ms"), 1.5)
        self.assertEqual(_parse_duration("1m30s"), 90)
        self.assertEqual(
            _budget_wait({"x-ratelimit-remaining-tokens": "1000", "x-ratelimit-reset-tokens": "12s"}),
            12,
        )
        self.assertEqual(
            _budget_wait({"x-ratelimit-remaining-tokens": "500000", "x-ratelimit-reset-tokens": "12s"}),
            0,
        )

        class _Response:
            headers = {"retry-after": "1", "x-ratelimit-reset-tokens": "1s"}

        class _Limited(Exception):
            response = _Response()

        self.assertGreaterEqual(_rate_limit_delay(_Limited(), 0), 5)

    def test_empty_balance_is_not_a_retryable_limit(self) -> None:
        class _Empty(Exception):
            body = {"error": {"code": "insufficient_quota", "type": "insufficient_quota"}}

        self.assertTrue(_is_out_of_credits(_Empty()))
        self.assertTrue(_is_out_of_credits(Exception("You have no credits remaining.")))
        self.assertFalse(_is_out_of_credits(Exception("Error code: 429 - Rate limit reached")))


if __name__ == "__main__":
    unittest.main()
