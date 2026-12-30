import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from s1rag.llm.cache import cached_call, complete_sampled, embed_query_cached
from s1rag.llm.client import Completion, Usage
from s1rag.prompts import Prompt
from tests.support import settings_with_fake_keys


def _settings_with_temporary_cache(test: unittest.TestCase):
    """Settings whose cache lives in a directory the test removes, so no test writes the real cache."""
    directory = tempfile.TemporaryDirectory()
    test.addCleanup(directory.cleanup)
    settings = settings_with_fake_keys()
    settings.store.llm_cache_path = Path(directory.name) / "cache.sqlite"
    return settings


class CachedCallTests(unittest.TestCase):
    def setUp(self) -> None:
        self.settings = _settings_with_temporary_cache(self)

    def test_a_repeat_replays_the_first_result_marked_cached_without_calling(self) -> None:
        replies: list[Completion] = []

        def request() -> Completion:
            replies.append(Completion(text=f"reply {len(replies)}", usage=Usage(model="m", cost_usd=0.5, latency_s=2)))
            return replies[-1]

        first = cached_call(self.settings, "completion", ("k",), Completion, request)
        again = cached_call(self.settings, "completion", ("k",), Completion, request)
        other_kind = cached_call(self.settings, "sample", ("k",), Completion, request)
        self.assertEqual(len(replies), 2)
        self.assertFalse(first.usage.cached)
        self.assertEqual(again, first.replayed())
        self.assertEqual(other_kind.text, "reply 1")

    def test_a_sample_is_keyed_by_its_repeat_messages_and_model(self) -> None:
        prompt = Prompt(version="generate_v1", system="Answer.", user="{question}")
        reply = Completion(text="Lucia.", usage=Usage(model="gpt-6-luna"))
        small, large = self.settings.models.gen_small, self.settings.models.gen_large
        with patch("s1rag.llm.cache.complete", return_value=reply) as provider:
            for spec, question, repeat in [
                (small, "Who is Lucia?", 0), (small, "Who is Lucia?", 0), (small, "Who is Lucia?", 1),
                (small, "Who is Jason?", 0), (large, "Who is Lucia?", 0),
            ]:
                complete_sampled(self.settings, spec, prompt, {"question": question}, repeat)
        self.assertEqual(provider.call_count, 4)

    def test_a_query_embedding_replays_the_exact_vector(self) -> None:
        # Not a float32 value, so a lossy round trip would show.
        vector = [0.1, -0.123456789012345]
        with patch("s1rag.llm.cache.embed_texts", return_value=([vector], 5)) as provider:
            first = embed_query_cached(self.settings, object(), "Who is Lucia?")
            again = embed_query_cached(self.settings, object(), "Who is Lucia?")
        self.assertEqual(provider.call_count, 1)
        self.assertEqual(again.vector, vector)
        self.assertEqual(again, first.replayed())


if __name__ == "__main__":
    unittest.main()
