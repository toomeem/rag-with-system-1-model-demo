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
    schema_hash,
    store_completion,
)
from s1rag.llm.client import Completion
from s1rag.pipeline.route import request_route
from s1rag.pipeline.s1_filter import request_filter
from s1rag.prompts import Prompt
from s1rag.schemas import RelevanceVerdict, RouteDecision
from tests.support import reranked, settings_with_fake_keys

_MESSAGES = [{"role": "user", "content": "How many radio stations?"}]
_KEY = CacheKey(
    "openai", "gpt-6-luna", "filter_v1", 0.0, "none", schema_hash(RelevanceVerdict), input_hash(_MESSAGES)
)


def _completion(text: str = '{"relevant": true, "reason": "On topic."}') -> Completion:
    return Completion(text, "gpt-6-luna", 200, 20, 0.00003, 0.4)


def _settings_with_temporary_cache(test: unittest.TestCase):
    """Settings whose cache lives in a directory the test removes, so no test writes the real cache."""
    directory = tempfile.TemporaryDirectory()
    test.addCleanup(directory.cleanup)
    settings = settings_with_fake_keys()
    settings.store.llm_cache_path = Path(directory.name) / "cache.sqlite"
    return settings


class CacheKeyTests(unittest.TestCase):
    def test_the_key_carries_how_the_call_is_sent(self) -> None:
        settings = settings_with_fake_keys()
        self.assertEqual(cache_key(settings, settings.models.s1, "filter_v1", _MESSAGES, RelevanceVerdict), _KEY)
        gen_small = cache_key(settings, settings.models.gen_small, "filter_v1", _MESSAGES, RelevanceVerdict)
        self.assertEqual((gen_small.temperature, gen_small.reasoning_effort), (1.0, ""))

    def test_a_different_response_schema_changes_the_key(self) -> None:
        settings = settings_with_fake_keys()
        route = cache_key(settings, settings.models.s1, "filter_v1", _MESSAGES, RouteDecision)
        self.assertNotEqual(route.schema_hash, _KEY.schema_hash)


class CacheTests(unittest.TestCase):
    def setUp(self) -> None:
        self.path = _settings_with_temporary_cache(self).store.llm_cache_path

    def test_a_hit_replays_the_first_calls_cost_and_latency_and_says_it_is_cached(self) -> None:
        store_completion(self.path, _KEY, _completion())
        stored = read_cached_completion(self.path, _KEY)
        self.assertEqual(stored, replace(_completion(), cached=True))

    def test_reading_a_missing_cache_does_not_create_it(self) -> None:
        self.assertIsNone(read_cached_completion(self.path, _KEY))
        self.assertFalse(self.path.exists())

    def test_every_part_of_the_key_must_match(self) -> None:
        store_completion(self.path, _KEY, _completion())
        for changed in (
                replace(_KEY, provider="openrouter"),
                replace(_KEY, model="gpt-6.1-terra"),
                replace(_KEY, prompt_version="filter_v2"),
                replace(_KEY, temperature=1.0),
                replace(_KEY, reasoning_effort=""),
                replace(_KEY, schema_hash=schema_hash(RouteDecision)),
                replace(_KEY, input_hash=input_hash([{"role": "user", "content": "A different question"}])),
        ):
            with self.subTest(key=changed):
                self.assertIsNone(read_cached_completion(self.path, changed))

    def test_the_first_reply_is_the_one_a_repeat_returns(self) -> None:
        store_completion(self.path, _KEY, _completion('{"first": true}'))
        store_completion(self.path, _KEY, _completion('{"second": true}'))
        stored = read_cached_completion(self.path, _KEY)
        assert stored is not None
        self.assertEqual(stored.text, '{"first": true}')


class CachedCallTests(unittest.TestCase):
    def setUp(self) -> None:
        self.settings = _settings_with_temporary_cache(self)

    def test_a_repeat_route_returns_the_stored_reply_without_calling_the_provider(self) -> None:
        decision = RouteDecision(complexity="simple", task_type="lookup", reason="One fact.")
        reply = (decision, Completion(decision.model_dump_json(), "gpt-6-luna", 200, 20, 0.00003, 0.4))
        with patch("s1rag.llm.cache.complete_structured", return_value=reply) as provider:
            first_decision, first = request_route(self.settings, "How many radio stations?")
            second_decision, second = request_route(self.settings, "How many radio stations?")
            request_route(self.settings, "Where is the Starlet Motel?")
        self.assertEqual(provider.call_count, 2)
        self.assertEqual(second_decision, first_decision)
        self.assertFalse(first.cached)
        self.assertEqual(second, replace(first, cached=True))

    def test_a_new_prompt_version_calls_the_provider_even_for_identical_messages(self) -> None:
        verdict = RelevanceVerdict(relevant=True, reason="On topic.")
        reply = (verdict, Completion(verdict.model_dump_json(), "gpt-6-luna", 200, 20, 0.00003, 0.4))
        s1 = self.settings.models.s1
        fields = {"question": "How many radio stations?"}
        with patch("s1rag.llm.cache.complete_structured", return_value=reply) as provider:
            for version in ("filter_v1", "filter_v2"):
                prompt = Prompt(version=version, system="Judge.", user="{question}")
                _parsed, completion = complete_structured_cached(self.settings, s1, prompt, fields, RelevanceVerdict)
        self.assertEqual(provider.call_count, 2)
        self.assertFalse(completion.cached)

    def test_a_repeat_filter_does_not_call_the_provider_again_and_reports_the_same_cost(self) -> None:
        verdict = RelevanceVerdict(relevant=True, reason="On topic.")
        reply = (verdict, Completion(verdict.model_dump_json(), "gpt-6-luna", 500, 20, 0.00006, 0.4))
        sources = reranked("Wanted_Level_in_GTA_VI", "Wanted_Level_in_GTA_V")
        with patch("s1rag.llm.cache.complete_structured", return_value=reply) as provider:
            first = request_filter(self.settings, "How many stars?", sources)
            second = request_filter(self.settings, "How many stars?", sources)
        self.assertEqual(provider.call_count, 2)
        self.assertEqual([chunk.relevant for chunk in second.chunks], [chunk.relevant for chunk in first.chunks])
        self.assertEqual([chunk.cached for chunk in first.chunks], [False, False])
        self.assertEqual([chunk.cached for chunk in second.chunks], [True, True])
        self.assertAlmostEqual(second.cost_usd, 0.00012)
        self.assertEqual((second.cost_usd, second.latency_s), (first.cost_usd, first.latency_s))


if __name__ == "__main__":
    unittest.main()
