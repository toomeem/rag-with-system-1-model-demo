import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from s1rag.llm.cache import (
    CacheKey,
    cache_key,
    complete_structured_cached,
    input_hash,
    read_cached_completion,
    store_completion,
)
from s1rag.llm.client import Completion
from s1rag.pipeline.route import request_route
from s1rag.pipeline.s1_filter import request_filter
from s1rag.schemas import RelevanceVerdict, RouteDecision
from tests.support import reranked, settings_with_fake_keys

_MESSAGES = [{"role": "user", "content": "How many radio stations?"}]
_KEY = CacheKey("gpt-6-luna", "filter_v1", 0.0, "none", input_hash(_MESSAGES))


def _completion(text: str = '{"relevant": true, "reason": "On topic."}') -> Completion:
    return Completion(text, "gpt-6-luna", 200, 20, 0.00003, 0.4)


class CacheKeyTests(unittest.TestCase):
    def test_the_key_carries_the_temperature_and_reasoning_effort_the_call_is_sent_with(self) -> None:
        settings = settings_with_fake_keys()
        self.assertEqual(cache_key(settings, settings.models.s1, "filter_v1", _MESSAGES), _KEY)
        gen_small = cache_key(settings, settings.models.gen_small, "filter_v1", _MESSAGES)
        self.assertEqual((gen_small.temperature, gen_small.reasoning_effort), (1.0, ""))


class CacheTests(unittest.TestCase):
    def setUp(self) -> None:
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        path = Path(self.directory.name) / "cache.sqlite"
        patch("s1rag.llm.cache.llm_cache_path", return_value=path).start()
        self.addCleanup(patch.stopall)

    def test_a_stored_call_is_returned_with_no_cost(self) -> None:
        store_completion(_KEY, _completion())
        stored = read_cached_completion(_KEY)
        self.assertIsNotNone(stored)
        assert stored is not None
        self.assertEqual(stored.text, _completion().text)
        self.assertEqual((stored.input_tokens, stored.output_tokens), (200, 20))
        self.assertEqual(stored.cost_usd, 0.0)
        self.assertEqual(stored.latency_s, 0.0)

    def test_every_part_of_the_key_must_match(self) -> None:
        store_completion(_KEY, _completion())
        for changed in (
                replace(_KEY, model="gpt-6.1-terra"),
                replace(_KEY, prompt_version="filter_v2"),
                replace(_KEY, temperature=1.0),
                replace(_KEY, reasoning_effort=""),
                replace(_KEY, input_hash=input_hash([{"role": "user", "content": "A different question"}])),
        ):
            with self.subTest(key=changed):
                self.assertIsNone(read_cached_completion(changed))

    def test_the_first_reply_is_the_one_a_repeat_returns(self) -> None:
        store_completion(_KEY, _completion('{"first": true}'))
        store_completion(_KEY, _completion('{"second": true}'))
        stored = read_cached_completion(_KEY)
        assert stored is not None
        self.assertEqual(stored.text, '{"first": true}')


class CachedCallTests(unittest.TestCase):
    def setUp(self) -> None:
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        path = Path(self.directory.name) / "cache.sqlite"
        patch("s1rag.llm.cache.llm_cache_path", return_value=path).start()
        self.addCleanup(patch.stopall)
        self.settings = settings_with_fake_keys()

    def test_a_repeat_route_returns_the_stored_reply_without_calling_the_provider(self) -> None:
        decision = RouteDecision(complexity="simple", task_type="lookup", reason="One fact.")
        reply = (decision, Completion(decision.model_dump_json(), "gpt-6-luna", 200, 20, 0.00003, 0.4))
        with patch("s1rag.llm.cache.complete_structured", return_value=reply) as provider:
            first_decision, first_completion = request_route(self.settings, "How many radio stations?")
            second_decision, second_completion = request_route(self.settings, "How many radio stations?")
            request_route(self.settings, "Where is the Starlet Motel?")
        self.assertEqual(provider.call_count, 2)
        self.assertEqual(second_decision, first_decision)
        self.assertEqual(first_completion.cost_usd, 0.00003)
        self.assertEqual(second_completion.cost_usd, 0.0)
        self.assertEqual(second_completion.latency_s, 0.0)
        self.assertEqual((second_completion.input_tokens, second_completion.output_tokens), (200, 20))

    def test_a_new_prompt_version_calls_the_provider_even_for_identical_messages(self) -> None:
        verdict = RelevanceVerdict(relevant=True, reason="On topic.")
        reply = (verdict, Completion(verdict.model_dump_json(), "gpt-6-luna", 200, 20, 0.00003, 0.4))
        s1 = self.settings.models.s1
        with patch("s1rag.llm.cache.complete_structured", return_value=reply) as provider:
            complete_structured_cached(self.settings, s1, "filter_v1", _MESSAGES, RelevanceVerdict)
            _parsed, second = complete_structured_cached(self.settings, s1, "filter_v2", _MESSAGES, RelevanceVerdict)
        self.assertEqual(provider.call_count, 2)
        self.assertEqual(second.cost_usd, 0.00003)

    def test_a_repeat_filter_does_not_call_the_provider_again(self) -> None:
        verdict = RelevanceVerdict(relevant=True, reason="On topic.")
        reply = (verdict, Completion(verdict.model_dump_json(), "gpt-6-luna", 500, 20, 0.00006, 0.4))
        sources = reranked("Wanted_Level_in_GTA_VI", "Wanted_Level_in_GTA_V")
        with patch("s1rag.llm.cache.complete_structured", return_value=reply) as provider:
            first = request_filter(self.settings, "How many stars?", sources)
            second = request_filter(self.settings, "How many stars?", sources)
        self.assertEqual(provider.call_count, len(sources))
        self.assertEqual(
            [chunk.relevant for chunk in second.chunks],
            [chunk.relevant for chunk in first.chunks],
        )
        self.assertEqual(second.cost_usd, 0.0)
        self.assertEqual(first.cost_usd, 0.00006 * len(sources))


if __name__ == "__main__":
    unittest.main()
