import sqlite3
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from s1rag.config import ModelSpec
from s1rag.llm.cache import (
    _read_entry,
    _store_entry,
    complete_sampled,
    complete_structured_cached,
    embed_query_cached,
    key_hash,
    schema_hash,
)
from s1rag.llm.client import Choice, Completion, Decision, DecisionAnswers
from s1rag.llm.embed import EmbeddingUsage
from s1rag.pipeline.route import request_route
from s1rag.pipeline.s1_filter import request_filter
from s1rag.prompts import Prompt
from s1rag.schemas import JudgeChunkVerdict, JudgeVerdict
from tests.support import reranked, settings_with_fake_keys

_CHAT = ModelSpec(provider="openai", model="gpt-6-luna", reasoning_effort="none")


def _settings_with_temporary_cache(test: unittest.TestCase):
    """Settings whose cache lives in a directory the test removes, so no test writes the real cache."""
    directory = tempfile.TemporaryDirectory()
    test.addCleanup(directory.cleanup)
    settings = settings_with_fake_keys()
    settings.store.llm_cache_path = Path(directory.name) / "cache.sqlite"
    return settings


class CacheKeyTests(unittest.TestCase):
    def test_different_inputs_or_schemas_change_key_hash(self) -> None:
        self.assertNotEqual(schema_hash(JudgeChunkVerdict), schema_hash(JudgeVerdict))
        self.assertNotEqual(key_hash("openai", "gpt-6-luna", 0.0), key_hash("openrouter", "gpt-6-luna", 0.0))


class CacheStoreTests(unittest.TestCase):
    def setUp(self) -> None:
        self.path = _settings_with_temporary_cache(self).store.llm_cache_path

    def test_reading_a_missing_cache_does_not_create_it(self) -> None:
        self.assertIsNone(_read_entry(self.path, "completion", "abc"))
        self.assertFalse(self.path.exists())

    def test_the_first_reply_is_the_one_a_repeat_returns(self) -> None:
        _store_entry(self.path, "completion", "k1", '{"first": true}', {"latency_s": 0.4})
        _store_entry(self.path, "completion", "k1", '{"second": true}', {"latency_s": 0.9})
        self.assertEqual(_read_entry(self.path, "completion", "k1"), ('{"first": true}', {"latency_s": 0.4}))

    def test_missing_cache_table_is_a_miss(self) -> None:
        _store_entry(self.path, "completion", "k1", "ok", {})
        with sqlite3.connect(self.path) as connection:
            connection.execute("DROP TABLE cache")
        self.assertIsNone(_read_entry(self.path, "decision", "k1"))


def _decision(answers: DecisionAnswers, cost_usd: float = 0.000004) -> Decision:
    return Decision(answers, "nace-ai/drex-max", 130, 0, cost_usd, 0.2)


_ROUTE_ANSWERS = DecisionAnswers(
    choices={
        "complexity": Choice(choice="simple", probabilities={"simple": 0.8, "moderate": 0.1, "complex": 0.1}),
        "task_type": Choice(choice="lookup", probabilities={"lookup": 1.0}),
    }
)


class CachedCallTests(unittest.TestCase):
    def setUp(self) -> None:
        self.settings = _settings_with_temporary_cache(self)

    def test_a_repeat_route_returns_the_stored_decision_without_calling_the_provider(self) -> None:
        with patch("s1rag.llm.cache.decide", return_value=_decision(_ROUTE_ANSWERS)) as provider:
            first_route, first = request_route(self.settings, "How many radio stations?")
            second_route, second = request_route(self.settings, "How many radio stations?")
            request_route(self.settings, "Where is the Starlet Motel?")
        self.assertEqual(provider.call_count, 2)
        self.assertEqual(second_route, first_route)
        self.assertFalse(first.cached)
        self.assertEqual(second, replace(first, cached=True))

    def test_a_new_prompt_version_calls_the_provider_even_for_identical_messages(self) -> None:
        verdict = JudgeChunkVerdict(relevant=True, reason="On topic.")
        reply = (verdict, Completion(verdict.model_dump_json(), "gpt-6-luna", 200, 20, 0.00003, 0.4))
        fields = {"question": "How many radio stations?"}
        with patch("s1rag.llm.cache.complete_structured", return_value=reply) as provider:
            for version in ("judge_chunk_v1", "judge_chunk_v2"):
                prompt = Prompt(version=version, system="Judge.", user="{question}")
                _parsed, completion = complete_structured_cached(self.settings, _CHAT, prompt, fields,
                                                                 JudgeChunkVerdict)
        self.assertEqual(provider.call_count, 2)
        self.assertFalse(completion.cached)

    def test_a_repeat_filter_does_not_call_the_provider_again_and_reports_the_same_cost(self) -> None:
        answers = DecisionAnswers(predicates={"passage_1": 0.9, "passage_2": 0.1})
        sources = reranked("Wanted_Level_in_GTA_VI", "Wanted_Level_in_GTA_V")
        with patch("s1rag.llm.cache.decide", return_value=_decision(answers, 0.00001)) as provider:
            first = request_filter(self.settings, "How many stars?", sources)
            second = request_filter(self.settings, "How many stars?", sources)
        self.assertEqual(provider.call_count, 1)
        self.assertEqual([chunk.verdict for chunk in second.chunks], [chunk.verdict for chunk in first.chunks])
        self.assertEqual((first.cached, second.cached), (False, True))
        self.assertEqual((second.cost_usd, second.latency_s), (first.cost_usd, first.latency_s))
        self.assertEqual(second.cost_usd, 0.00001)


_GENERATE = Prompt(version="generate_v1", system="Answer.", user="{question}")


class SampleCacheTests(unittest.TestCase):
    def setUp(self) -> None:
        self.settings = _settings_with_temporary_cache(self)
        self.spec = self.settings.models.gen_small
        self.reply = Completion("Lucia.", "gpt-6-luna", 900, 30, 0.0004, 2.0)

    def test_a_repeat_number_replays_its_own_reply_and_first_cost(self) -> None:
        fields = {"question": "Who is Lucia?"}
        with patch("s1rag.llm.cache.complete", return_value=self.reply) as provider:
            first = complete_sampled(self.settings, self.spec, _GENERATE, fields, 0)
            again = complete_sampled(self.settings, self.spec, _GENERATE, fields, 0)
        self.assertEqual(provider.call_count, 1)
        self.assertFalse(first.cached)
        self.assertEqual(again, replace(self.reply, cached=True))

    def test_another_repeat_or_other_messages_are_drawn_again(self) -> None:
        with patch("s1rag.llm.cache.complete", return_value=self.reply) as provider:
            complete_sampled(self.settings, self.spec, _GENERATE, {"question": "Who is Lucia?"}, 0)
            complete_sampled(self.settings, self.spec, _GENERATE, {"question": "Who is Lucia?"}, 1)
            complete_sampled(self.settings, self.settings.models.gen_small, _GENERATE, {"question": "Who is Jason?"}, 0)
            complete_sampled(self.settings, self.settings.models.gen_large, _GENERATE, {"question": "Who is Lucia?"}, 0)
        self.assertEqual(provider.call_count, 4)


class QueryEmbeddingCacheTests(unittest.TestCase):
    def setUp(self) -> None:
        self.settings = _settings_with_temporary_cache(self)
        # Not a float32 value, so a lossy round trip would show.
        self.vector = [0.1, -0.123456789012345]
        self.usage = EmbeddingUsage(model="text-embedding-3-large", requests=1, tokens=5)

    def test_a_repeat_question_replays_the_exact_vector_and_first_usage(self) -> None:
        with patch("s1rag.llm.cache.embed_texts", return_value=([self.vector], self.usage)) as provider:
            first = embed_query_cached(self.settings, object(), "Who is Lucia?")
            again = embed_query_cached(self.settings, object(), "Who is Lucia?")
            embed_query_cached(self.settings, object(), "Who is Jason?")
        self.assertEqual(provider.call_count, 2)
        self.assertEqual(provider.call_args.args[1], ["Who is Jason?"])
        self.assertEqual((first.cached, again.cached), (False, True))
        self.assertEqual(again.vector, self.vector)
        self.assertEqual((again.usage, again.latency_s), (first.usage, first.latency_s))

    def test_another_embedder_misses(self) -> None:
        with patch("s1rag.llm.cache.embed_texts", return_value=([self.vector], self.usage)) as provider:
            embed_query_cached(self.settings, object(), "Who is Lucia?")
            self.settings.embedder.model = "text-embedding-4"
            embed_query_cached(self.settings, object(), "Who is Lucia?")
        self.assertEqual(provider.call_count, 2)


if __name__ == "__main__":
    unittest.main()
