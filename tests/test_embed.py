import unittest
from types import SimpleNamespace
from unittest.mock import patch

import httpx
import openai

from s1rag.llm.embed import DENSE_DIMENSIONS, embed_texts

_REQUEST = httpx.Request("POST", "https://api.openai.com/v1/embeddings")


def _client(*replies: object) -> SimpleNamespace:
    """A client whose embeddings.create answers with each reply in turn, raising the exceptions among them."""
    embeddings = SimpleNamespace(calls=[])

    def create(*, model: str, input: list[str], dimensions: int) -> object:
        embeddings.calls.append(list(input))
        reply = replies[len(embeddings.calls) - 1]
        if isinstance(reply, Exception):
            raise reply
        return reply

    embeddings.create = create
    return SimpleNamespace(embeddings=embeddings)


def _response(count: int, width: int = DENSE_DIMENSIONS) -> SimpleNamespace:
    """Vectors whose first value is their index, sent back in reverse."""
    data = [SimpleNamespace(index=index, embedding=[float(index)] + [0.0] * (width - 1)) for index in range(count)]
    return SimpleNamespace(data=data[::-1], usage=SimpleNamespace(prompt_tokens=count))


def _refusal(
        status: int, code: str | None = None, kind: str | None = None, message: str = "refused"
) -> openai.APIStatusError:
    body = {"error": {"message": message, "code": code, "type": kind}}
    response = httpx.Response(status, json=body, request=_REQUEST)
    return openai.OpenAI(api_key="test")._make_status_error_from_response(response)


class EmbedTests(unittest.TestCase):
    def test_vectors_come_back_in_input_order_with_their_tokens(self) -> None:
        client = _client(_response(3))
        vectors, tokens = embed_texts(client, ["a", "b", "c"], model="text-embedding-3-large", max_retries=2)
        self.assertEqual([vector[0] for vector in vectors], [0.0, 1.0, 2.0])
        self.assertEqual(tokens, 3)

    def test_wrong_dimensions_raise(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "expected 3072-d"):
            embed_texts(_client(_response(1, width=3)), ["hello"], model="text-embedding-3-large", max_retries=2)

    def test_rate_limits_outlast_max_retries_and_an_empty_balance_or_bad_request_is_not_retried(self) -> None:
        with patch("s1rag.llm.embed.time.sleep") as sleep, patch("builtins.print"):
            # Each kind of failure waits by its own count, and neither uses up the other's retries.
            client = _client(_refusal(429), _refusal(503), _refusal(429), _response(1))
            embed_texts(client, ["hello"], model="text-embedding-3-large", max_retries=1)
            self.assertEqual([call.args[0] for call in sleep.call_args_list], [5.0, 5.0, 10.0])
            refusals = {
                "second server error": (_refusal(503), _refusal(503)),
                "quota by code": (_refusal(429, code="insufficient_quota"),),
                "quota by type": (_refusal(429, kind="insufficient_quota"),),
                "quota by message": (_refusal(429, message="You exceeded your current quota."),),
                "bad request": (_refusal(400),),
            }
            for name, replies in refusals.items():
                client = _client(*replies)
                with self.subTest(name), self.assertRaises(openai.APIStatusError):
                    embed_texts(client, ["hello"], model="text-embedding-3-large", max_retries=1)
                self.assertEqual(len(client.embeddings.calls), len(replies))


if __name__ == "__main__":
    unittest.main()
