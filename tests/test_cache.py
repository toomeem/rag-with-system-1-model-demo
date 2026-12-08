import sqlite3
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from s1rag.config import ModelSpec
from s1rag.llm.cache import (
    CacheKey,
    cache_key,
    complete_sampled,
    complete_structured_cached,
    embed_query_cached,
    decision_key,
    input_hash,
    read_cached_completion,
    read_cached_decision,
    schema_hash,
    store_completion,
    store_decision,
)
from s1rag.llm.client import Choice, Completion, Decision, DecisionAnswers
from s1rag.llm.embed import EmbeddingUsage
from s1rag.pipeline.route import request_route
from s1rag.pipeline.s1_filter import request_filter
from s1rag.prompts import Prompt
from s1rag.schemas import JudgeChunkVerdict, JudgeVerdict
from tests.support import reranked, settings_with_fake_keys

_MESSAGES = [{"role": "user", "content": "How many radio stations?"}]
_CHAT = ModelSpec(provider="openai", model="gpt-6-luna", reasoning_effort="none")
_KEY = CacheKey(
    "openai", "gpt-6-luna", "judge_chunk_v1", 0.0, "none", schema_hash(JudgeChunkVerdict), input_hash(_MESSAGES)
)
_QUESTIONS: list[dict[str, object]] = [{"type": "predicate", "name": "passage_1", "instructions": "Give it?"}]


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
        self.assertEqual(cache_key(settings, _CHAT, "judge_chunk_v1", _MESSAGES, JudgeChunkVerdict), _KEY)
        gen_small = cache_key(settings, settings.models.gen_small, "judge_chunk_v1", _MESSAGES, JudgeChunkVerdict)
        self.assertEqual((gen_small.temperature, gen_small.reasoning_effort), (1.0, ""))

    def test_a_different_response_schema_changes_the_key(self) -> None:
        settings = settings_with_fake_keys()
        answer = cache_key(settings, _CHAT, "judge_chunk_v1", _MESSAGES, JudgeVerdict)
        self.assertNotEqual(answer.schema_hash, _KEY.schema_hash)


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
                replace(_KEY, prompt_version="judge_chunk_v2"),
                replace(_KEY, temperature=1.0),
                replace(_KEY, reasoning_effort=""),
                replace(_KEY, schema_hash=schema_hash(JudgeVerdict)),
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


def _decision(answers: DecisionAnswers, cost_usd: float = 0.000004) -> Decision:
    return Decision(answers, "nace-ai/drex-max", 130, 0, cost_usd, 0.2)


_ROUTE_ANSWERS = DecisionAnswers(
    choices={
        "complexity": Choice(choice="simple", probabilities={"simple": 0.8, "moderate": 0.1, "complex": 0.1}),
        "task_type": Choice(choice="lookup", probabilities={"lookup": 1.0}),
    }
)


class DecisionCacheTests(unittest.TestCase):
    def setUp(self) -> None:
        self.settings = _settings_with_temporary_cache(self)
        self.path = self.settings.store.llm_cache_path
        self.key = decision_key(self.settings.models.s1, "route_v2", "Question: q", _QUESTIONS)

    def test_a_hit_replays_the_answers_and_first_calls_cost_and_says_it_is_cached(self) -> None:
        store_decision(self.path, self.key, _decision(_ROUTE_ANSWERS))
        self.assertEqual(read_cached_decision(self.path, self.key), replace(_decision(_ROUTE_ANSWERS), cached=True))

    def test_every_part_of_the_key_must_match(self) -> None:
        store_decision(self.path, self.key, _decision(_ROUTE_ANSWERS))
        other_questions = [{**_QUESTIONS[0], "instructions": "Keep it?"}]
        for changed in (
                replace(self.key, provider="openai"),
                replace(self.key, model="drex-v2.0"),
                replace(self.key, prompt_version="route_v3"),
                decision_key(self.settings.models.s1, "route_v2", "Question: q", other_questions),
                decision_key(self.settings.models.s1, "route_v2", "Question: another", _QUESTIONS),
        ):
            with self.subTest(key=changed):
                self.assertIsNone(read_cached_decision(self.path, changed))

    def test_a_cache_written_before_decisions_were_cached_is_a_miss(self) -> None:
        store_completion(self.path, _KEY, _completion())
        with sqlite3.connect(self.path) as connection:
            connection.execute("DROP TABLE decisions")
        self.assertIsNone(read_cached_decision(self.path, self.key))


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
            complete_sampled(self.settings, self.spec, _GENERATE, {"question": "Who is Jason?"}, 0)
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
