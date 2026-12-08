import unittest
from unittest.mock import patch

from s1rag.config import ArmSettings
from s1rag.llm.client import Completion
from s1rag.llm.embed import EmbeddingUsage
from s1rag.pipeline.generate import NOT_COVERED
from s1rag.pipeline.rerank import RerankedChunk, Reranking
from s1rag.pipeline.route import assigned_arm, config_arm
from s1rag.pipeline.run import QueryClients, answer
from s1rag.pipeline.s1_filter import read_filtering
from s1rag.schemas import RelevanceVerdict, RouteDecision
from tests.support import chunk, reranked, settings_with_fake_keys

_QUESTION = "Who is Lucia?"
_CLIENTS = QueryClients(qdrant=object(), embedder=object())


def _start_patches(test: unittest.TestCase, **returns: object) -> dict:
    """Replace the paid calls in run.py. A name passed here returns that value; the rest must not be called."""
    names = (
        "retrieve_chunks",
        "request_rerank",
        "request_route",
        "request_filter",
        "request_generation",
        "request_closed_book",
        "read_ingest_s1",
    )
    calls = {}
    for name in names:
        outcome = {"return_value": returns[name]} if name in returns else {"side_effect": AssertionError(name)}
        calls[name] = patch(f"s1rag.pipeline.run.{name}", **outcome).start()
    test.addCleanup(patch.stopall)
    return calls


def _verdict(relevant: bool, reason: str) -> tuple[RelevanceVerdict, Completion]:
    return RelevanceVerdict(relevant=relevant, reason=reason), Completion("{}", "gpt-6-luna", 500, 20, 0.00006, 0.4)


class RouteHookTests(unittest.TestCase):
    def setUp(self) -> None:
        self.settings = settings_with_fake_keys()
        self.settings.arms["random_routing"] = ArmSettings(
            name="random_routing", ingest_s1=False, filter=False, routing="random"
        )
        usage = EmbeddingUsage(model="text-embedding-3-large", requests=1, tokens=5)
        self.calls = _start_patches(
            self,
            retrieve_chunks=([chunk("a")], usage),
            request_rerank=Reranking(reranked("a"), "cohere/rerank-5-pro", 100, 0.00001, 0.3, False),
            request_generation=Completion("Lucia [1].", "gpt-6.2-astra", 900, 40, 0.0088, 3.5),
            read_ingest_s1=False,
        )

    def test_an_assigned_route_picks_the_generator_and_is_traced(self) -> None:
        routed = assigned_arm(self.settings, "random_routing", "large")
        _result, trace = answer(_QUESTION, routed, self.settings, _CLIENTS)
        self.assertEqual(self.calls["request_generation"].call_args.args[1], self.settings.models.gen_large)
        route = trace.steps[0]
        self.assertEqual((route.name, route.model, route.routing, route.generator), ("route", None, "random", "large"))
        self.assertEqual(trace.arm, "random_routing")
        self.assertEqual(type(trace).model_validate_json(trace.model_dump_json()), trace)


class ClosedBookTests(unittest.TestCase):
    def setUp(self) -> None:
        self.settings = settings_with_fake_keys()
        completion = Completion("Lucia is from Liberty City.", "gpt-6.2-astra", 60, 12, 0.00096, 1.2)
        self.calls = _start_patches(self, request_closed_book=completion)
        self.result, self.trace = answer(_QUESTION, config_arm(self.settings, "closed_book_large"), self.settings,
                                         _CLIENTS)

    def test_the_generator_answers_without_retrieval(self) -> None:
        self.assertEqual(
            self.calls["request_closed_book"].call_args.args,
            (self.settings, self.settings.models.gen_large, _QUESTION),
        )
        self.assertEqual(self.result.text, "Lucia is from Liberty City.")
        self.assertEqual((self.result.citations, self.result.sources, self.result.not_covered), ((), (), False))

    def test_trace_has_one_step_and_no_index_build(self) -> None:
        self.assertIsNone(self.trace.ingest_s1)
        (generate,) = self.trace.steps
        self.assertEqual((generate.name, generate.model), ("generate", "gpt-6.2-astra"))
        self.assertEqual(generate.prompt_version, "closed_book_v1")
        self.assertEqual(generate.answer, "Lucia is from Liberty City.")
        self.assertAlmostEqual(self.trace.cost_usd, 0.00096)


class AllS1Tests(unittest.TestCase):
    def setUp(self) -> None:
        self.settings = settings_with_fake_keys()
        self.sources = reranked("a", "b", "c", "d")
        verdicts = [
            _verdict(True, "On topic."),
            _verdict(False, "About GTA V."),
            _verdict(True, "On topic."),
            _verdict(True, "On topic."),
        ]
        decision = RouteDecision(complexity="simple", task_type="lookup", reason="One fact.")
        usage = EmbeddingUsage(model="text-embedding-3-large", requests=1, tokens=5)
        self.calls = _start_patches(
            self,
            retrieve_chunks=([ranked.chunk for ranked in self.sources], usage),
            request_rerank=Reranking(self.sources, "cohere/rerank-5-pro", 1200, 0.00006, 0.3, False),
            request_route=(decision, Completion("{}", "gpt-6-luna", 200, 25, 0.00003, 0.5)),
            request_filter=read_filtering(self.sources, verdicts, "gpt-6-luna"),
            request_generation=Completion("Lucia is a protagonist [3].", "gpt-6.1-terra", 700, 30, 0.00085, 2.0),
            read_ingest_s1=False,
        )
        self.result, self.trace = answer(_QUESTION, config_arm(self.settings, "all_s1"), self.settings, _CLIENTS)

    def test_a_simple_question_goes_to_the_small_generator(self) -> None:
        self.assertEqual(self.calls["request_route"].call_args.args, (self.settings, _QUESTION))
        self.assertEqual(self.calls["request_generation"].call_args.args[1], self.settings.models.gen_small)

    def test_the_generator_sees_only_the_chunks_s1_kept(self) -> None:
        self.assertEqual(self.calls["request_filter"].call_args.args, (self.settings, _QUESTION, self.sources))
        context = self.calls["request_generation"].call_args.args[3]
        self.assertIn("[3] https://gta.wiki/w/d\n", context)
        self.assertNotIn("https://gta.wiki/w/b", context)
        self.assertEqual([ranked.chunk.id for ranked in self.result.sources], ["a", "c", "d"])
        self.assertEqual(self.result.citations, (3,))

    def test_trace_records_the_route_and_every_verdict(self) -> None:
        self.assertEqual(
            [step.name for step in self.trace.steps],
            ["route", "retrieve", "rerank", "filter", "context", "generate"],
        )
        route, _retrieve, _rerank, filtered, context, _generate = self.trace.steps
        self.assertEqual((route.model, route.routing, route.generator), ("gpt-6-luna", "s1", "small"))
        self.assertEqual(route.prompt_version, "route_v1")
        self.assertEqual(route.decision, RouteDecision(complexity="simple", task_type="lookup", reason="One fact."))
        self.assertFalse(route.cached)
        self.assertEqual(filtered.prompt_version, "filter_v1")
        self.assertEqual([verdict.id for verdict in filtered.chunks], ["a", "b", "c", "d"])
        self.assertIs(filtered.covered, True)
        dropped = filtered.chunks[1]
        self.assertEqual((dropped.id, dropped.relevant, dropped.kept, dropped.cached), ("b", False, False, False))
        self.assertEqual(dropped.reason, "About GTA V.")
        self.assertEqual((filtered.input_tokens, filtered.output_tokens), (2000, 80))
        self.assertEqual(filtered.latency_s, 0.4)
        self.assertEqual(context.chunk_ids, ["a", "c", "d"])

    def test_s1_calls_are_part_of_the_cost(self) -> None:
        expected = 0.00003 + 5 * 0.13 / 1_000_000 + 0.00006 + 4 * 0.00006 + 0.00085
        self.assertAlmostEqual(self.trace.cost_usd, expected)


class CachedS1RouteTests(unittest.TestCase):
    def test_a_cached_route_keeps_its_first_run_cost_and_is_marked_cached(self) -> None:
        settings = settings_with_fake_keys()
        settings.arms["closed_book_s1"] = ArmSettings(name="closed_book_s1", rag=False, routing="s1")
        decision = RouteDecision(complexity="complex", task_type="compare", reason="Two pages.")
        completion = Completion("{}", "gpt-6-luna", 200, 25, 0.00003, 0.5, cached=True)
        _start_patches(
            self,
            request_route=(decision, completion),
            request_closed_book=Completion("Lucia.", "gpt-6.2-astra", 60, 12, 0.00096, 1.2),
        )
        _result, trace = answer(_QUESTION, config_arm(settings, "closed_book_s1"), settings, _CLIENTS)
        route = trace.steps[0]
        self.assertTrue(route.cached)
        self.assertEqual((route.cost_usd, route.latency_s), (0.00003, 0.5))
        self.assertAlmostEqual(trace.cost_usd, 0.00003 + 0.00096)


class FilterNotCoveredTests(unittest.TestCase):
    def test_too_few_relevant_chunks_answers_not_covered_without_the_generator(self) -> None:
        settings = settings_with_fake_keys()
        sources = reranked("a", "b", "c", "d")
        verdicts = [_verdict(False, "Off topic.")] * 3 + [_verdict(True, "On topic.")]
        usage = EmbeddingUsage(model="text-embedding-3-large", requests=1, tokens=5)
        calls = _start_patches(
            self,
            retrieve_chunks=([ranked.chunk for ranked in sources], usage),
            request_rerank=Reranking(sources, "cohere/rerank-5-pro", 1200, 0.00006, 0.3, False),
            request_filter=read_filtering(sources, verdicts, "gpt-6-luna"),
            read_ingest_s1=False,
        )
        result, trace = answer(_QUESTION, config_arm(settings, "small_s1"), settings, _CLIENTS)
        calls["request_generation"].assert_not_called()
        self.assertEqual(result.text, NOT_COVERED)
        self.assertTrue(result.not_covered)
        self.assertEqual([ranked.chunk.id for ranked in result.sources], ["a", "b", "d"])
        self.assertEqual([step.name for step in trace.steps], ["retrieve", "rerank", "filter"])
        self.assertIs(trace.steps[-1].covered, False)


class AnswerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.settings = settings_with_fake_keys()
        self.candidates = [chunk("a"), chunk("b"), chunk("c", source_role="distractor")]
        self.kept = [RerankedChunk(self.candidates[2], 0.9), RerankedChunk(self.candidates[0], 0.8)]
        usage = EmbeddingUsage(model="text-embedding-3-large", requests=1, tokens=5)
        reranking = Reranking(self.kept, "cohere/rerank-5-pro", 1200, 0.00006, 0.3, False)
        completion = Completion("Lucia is a protagonist [2].", "gpt-6.2-astra", 900, 40, 0.0088, 3.5)
        self.calls = _start_patches(
            self,
            retrieve_chunks=(self.candidates, usage),
            request_rerank=reranking,
            request_generation=completion,
            read_ingest_s1=False,
        )
        self.result, self.trace = answer(_QUESTION, config_arm(self.settings, "baseline_large"), self.settings,
                                         _CLIENTS)

    def test_answer_cites_into_the_reranked_sources(self) -> None:
        self.assertEqual(self.result.text, "Lucia is a protagonist [2].")
        self.assertEqual(self.result.citations, (2,))
        self.assertFalse(self.result.not_covered)
        self.assertEqual([ranked.chunk.id for ranked in self.result.sources], ["c", "a"])

    def test_each_step_feeds_the_next(self) -> None:
        self.assertEqual(self.calls["request_rerank"].call_args.args, (self.settings, _QUESTION, self.candidates))
        settings, generator, question, context = self.calls["request_generation"].call_args.args
        self.assertEqual(generator, self.settings.models.gen_large)
        self.assertEqual(question, _QUESTION)
        self.assertTrue(context.startswith("[1] https://gta.wiki/w/c\n"))
        self.assertIn("[2] https://gta.wiki/w/a\n", context)

    def test_trace_records_the_run_and_every_step_in_order(self) -> None:
        self.assertEqual(self.trace.question, _QUESTION)
        self.assertEqual(self.trace.arm, "baseline_large")
        self.assertIs(self.trace.ingest_s1, False)
        self.assertEqual([step.name for step in self.trace.steps], ["retrieve", "rerank", "context", "generate"])
        self.assertEqual(
            [step.model for step in self.trace.steps],
            ["text-embedding-3-large", "cohere/rerank-5-pro", None, "gpt-6.2-astra"],
        )

    def test_trace_steps_carry_tokens_cost_and_outputs(self) -> None:
        retrieve, rerank, context, generate = self.trace.steps
        self.assertEqual(retrieve.input_tokens, 5)
        self.assertEqual([record.id for record in retrieve.chunks], ["a", "b", "c"])
        self.assertEqual(rerank.candidate_ids, ["a", "b", "c"])
        self.assertEqual(rerank.chunks[0].source_role, "distractor")
        self.assertEqual(rerank.chunks[0].relevance, 0.9)
        self.assertEqual(context.context, self.calls["request_generation"].call_args.args[3])
        self.assertEqual(generate.prompt_version, "generate_v1")
        self.assertEqual((generate.input_tokens, generate.output_tokens), (900, 40))
        self.assertEqual(generate.citations, [2])
        self.assertEqual(generate.latency_s, 3.5)

    def test_trace_totals_add_up_the_steps(self) -> None:
        self.assertAlmostEqual(self.trace.cost_usd, 5 * 0.13 / 1_000_000 + 0.00006 + 0.0088)
        self.assertAlmostEqual(self.trace.latency_s, sum(step.latency_s for step in self.trace.steps))
        self.assertGreaterEqual(self.trace.latency_s, 3.5)

    def test_trace_survives_a_json_round_trip(self) -> None:
        restored = type(self.trace).model_validate_json(self.trace.model_dump_json())
        self.assertEqual(restored, self.trace)


if __name__ == "__main__":
    unittest.main()
