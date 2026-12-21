import unittest
from unittest.mock import patch

from s1rag.config import ArmSettings
from s1rag.llm.cache import QueryEmbedding
from s1rag.llm.client import Completion, Decision, DecisionAnswers, Usage
from s1rag.pipeline.generate import NOT_COVERED
from s1rag.pipeline.rerank import RerankedChunk, Reranking
from s1rag.pipeline.run import QueryClients, request_answer
from s1rag.pipeline.s1_filter import read_filtering
from s1rag.schemas import RouteDecision
from tests.support import chunk, reranked, settings_with_fake_keys

_QUESTION = "Who is Lucia?"
_CLIENTS = QueryClients(qdrant=object(), embedder=object())


def _start_patches(test: unittest.TestCase, **returns: object) -> dict:
    """Replace the paid calls in run.py. A name passed here returns that value; the rest must not be called."""
    names = (
        "embed_query_cached",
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


def _embedding(cached: bool = False) -> QueryEmbedding:
    usage = Usage(model="text-embedding-3-large", input_tokens=5, cost_usd=5 * 0.13 / 1_000_000, latency_s=0.25,
                  cached=cached)
    return QueryEmbedding(vector=[0.1, 0.2], usage=usage)


def _s1_call(cost_usd: float, latency_s: float, cached: bool = False) -> Decision:
    return Decision(answers=DecisionAnswers(), usage=Usage(model="nace-ai/drex-max", input_tokens=900, output_tokens=0, cost_usd=cost_usd, latency_s=latency_s, cached=cached))


_SIMPLE = RouteDecision(
    complexity="simple", complexity_probabilities={"simple": 0.8, "moderate": 0.2, "complex": 0.0}, task_type="lookup"
)


class RouteHookTests(unittest.TestCase):
    def setUp(self) -> None:
        self.settings = settings_with_fake_keys()
        self.settings.arms["random_routing"] = ArmSettings(
            name="random_routing", ingest_s1=False, filter=False, routing="random"
        )
        embedding = _embedding()
        self.calls = _start_patches(
            self,
            embed_query_cached=embedding,
            retrieve_chunks=[(chunk("a"), 0.5)],
            request_rerank=Reranking(chunks=reranked("a"), usage=Usage(model="cohere/rerank-5-pro", input_tokens=100, cost_usd=0.00001, latency_s=0.3, cached=False)),
            request_generation=Completion(text="Lucia [1].", usage=Usage(model="gpt-6.2-astra", input_tokens=900, output_tokens=40, cost_usd=0.0088, latency_s=3.5)),
            read_ingest_s1=False,
        )

    def test_an_assigned_route_picks_the_generator_and_is_traced(self) -> None:
        _result, trace = request_answer(_QUESTION, self.settings.arms["random_routing"], self.settings, _CLIENTS, "large")
        self.assertEqual(self.calls["request_generation"].call_args.args[1], self.settings.models.gen_large)
        route = trace.steps[0]
        self.assertEqual((route.name, route.model, route.routing, route.generator), ("route", None, "random", "large"))
        self.assertEqual(trace.arm, "random_routing")
        self.assertEqual(type(trace).model_validate_json(trace.model_dump_json()), trace)

    def test_only_a_random_or_oracle_arm_runs_with_an_assigned_generator(self) -> None:
        for arm, assigned in (("random_routing", None), ("baseline_large", "large")):
            with self.subTest(arm=arm), self.assertRaisesRegex(ValueError, f"arm {arm} routes by"):
                request_answer(_QUESTION, self.settings.arms[arm], self.settings, _CLIENTS, assigned)


class ClosedBookTests(unittest.TestCase):
    def setUp(self) -> None:
        self.settings = settings_with_fake_keys()
        completion = Completion(text="Lucia is from Liberty City.", usage=Usage(model="gpt-6.2-astra", input_tokens=60, output_tokens=12, cost_usd=0.00096, latency_s=1.2))
        self.calls = _start_patches(self, request_closed_book=completion)
        self.result, self.trace = request_answer(_QUESTION, self.settings.arms["closed_book_large"], self.settings,
                                         _CLIENTS)

    def test_the_generator_answers_without_retrieval(self) -> None:
        self.assertEqual(
            self.calls["request_closed_book"].call_args.args,
            (self.settings, self.settings.models.gen_large, _QUESTION, None),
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
        probabilities = [0.9, 0.05, 0.7, 0.6]
        embedding = _embedding()
        self.calls = _start_patches(
            self,
            embed_query_cached=embedding,
            retrieve_chunks=[(ranked.chunk, 0.5) for ranked in self.sources],
            request_rerank=Reranking(chunks=self.sources, usage=Usage(model="cohere/rerank-5-pro", input_tokens=1200, cost_usd=0.00006, latency_s=0.3, cached=False)),
            request_route=(_SIMPLE, _s1_call(0.000004, 0.2)),
            request_filter=read_filtering(self.sources, probabilities, _s1_call(0.00003, 0.4)),
            request_generation=Completion(text="Lucia is a protagonist [3].", usage=Usage(model="gpt-6.1-terra", input_tokens=700, output_tokens=30, cost_usd=0.00085, latency_s=2.0)),
            read_ingest_s1=False,
        )
        self.result, self.trace = request_answer(_QUESTION, self.settings.arms["all_s1"], self.settings, _CLIENTS)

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
        self.assertEqual((route.model, route.routing, route.generator), ("nace-ai/drex-max", "s1", "small"))
        self.assertEqual(route.prompt_version, "route_v2")
        self.assertEqual(route.decision, _SIMPLE)
        self.assertFalse(route.cached)
        self.assertEqual(filtered.prompt_version, "filter_v2")
        self.assertEqual([verdict.id for verdict in filtered.chunks], ["a", "b", "c", "d"])
        self.assertIs(filtered.covered, True)
        dropped = filtered.chunks[1]
        self.assertEqual((dropped.id, dropped.relevant, dropped.probability, dropped.kept), ("b", False, 0.05, False))
        self.assertEqual((filtered.input_tokens, filtered.output_tokens), (900, 0))
        self.assertEqual((filtered.latency_s, filtered.cached), (0.4, False))
        self.assertEqual(context.chunk_ids, ["a", "c", "d"])

    def test_s1_calls_are_part_of_the_cost(self) -> None:
        expected = 0.000004 + 5 * 0.13 / 1_000_000 + 0.00006 + 0.00003 + 0.00085
        self.assertAlmostEqual(self.trace.cost_usd, expected)


class CachedS1RouteTests(unittest.TestCase):
    def test_a_cached_route_keeps_its_first_run_cost_and_is_marked_cached(self) -> None:
        settings = settings_with_fake_keys()
        settings.arms["closed_book_s1"] = ArmSettings(name="closed_book_s1", rag=False, routing="s1")
        decision = RouteDecision(complexity="complex", complexity_probabilities={"complex": 0.9}, task_type="compare")
        _start_patches(
            self,
            request_route=(decision, _s1_call(0.00003, 0.5, cached=True)),
            request_closed_book=Completion(text="Lucia.", usage=Usage(model="gpt-6.2-astra", input_tokens=60, output_tokens=12, cost_usd=0.00096, latency_s=1.2)),
        )
        _result, trace = request_answer(_QUESTION, settings.arms["closed_book_s1"], settings, _CLIENTS)
        route = trace.steps[0]
        self.assertTrue(route.cached)
        self.assertEqual((route.cost_usd, route.latency_s), (0.00003, 0.5))
        self.assertAlmostEqual(trace.cost_usd, 0.00003 + 0.00096)


class FilterNotCoveredTests(unittest.TestCase):
    def test_no_relevant_chunk_answers_not_covered_without_the_generator(self) -> None:
        settings = settings_with_fake_keys()
        sources = reranked("a", "b", "c", "d")
        probabilities = [0.2, 0.1, 0.05, 0.4]
        embedding = _embedding()
        calls = _start_patches(
            self,
            embed_query_cached=embedding,
            retrieve_chunks=[(ranked.chunk, 0.5) for ranked in sources],
            request_rerank=Reranking(chunks=sources, usage=Usage(model="cohere/rerank-5-pro", input_tokens=1200, cost_usd=0.00006, latency_s=0.3, cached=False)),
            request_filter=read_filtering(sources, probabilities, _s1_call(0.00003, 0.4)),
            read_ingest_s1=False,
        )
        result, trace = request_answer(_QUESTION, settings.arms["small_s1"], settings, _CLIENTS)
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
        embedding = _embedding()
        reranking = Reranking(chunks=self.kept, usage=Usage(model="cohere/rerank-5-pro", input_tokens=1200, cost_usd=0.00006, latency_s=0.3, cached=False))
        completion = Completion(text="Lucia is a protagonist [2].", usage=Usage(model="gpt-6.2-astra", input_tokens=900, output_tokens=40, cost_usd=0.0088, latency_s=3.5))
        self.calls = _start_patches(
            self,
            embed_query_cached=embedding,
            retrieve_chunks=[(candidate, 0.5) for candidate in self.candidates],
            request_rerank=reranking,
            request_generation=completion,
            read_ingest_s1=False,
        )
        self.result, self.trace = request_answer(_QUESTION, self.settings.arms["baseline_large"], self.settings,
                                         _CLIENTS)

    def test_answer_cites_into_the_reranked_sources(self) -> None:
        self.assertEqual(self.result.text, "Lucia is a protagonist [2].")
        self.assertEqual(self.result.citations, (2,))
        self.assertFalse(self.result.not_covered)
        self.assertEqual([ranked.chunk.id for ranked in self.result.sources], ["c", "a"])

    def test_each_step_feeds_the_next(self) -> None:
        self.assertEqual(self.calls["request_rerank"].call_args.args, (self.settings, _QUESTION, self.candidates))
        settings, generator, question, context, sample = self.calls["request_generation"].call_args.args
        self.assertEqual(generator, self.settings.models.gen_large)
        # A live question is not a run's repeat, so the generator is asked afresh.
        self.assertIsNone(sample)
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
