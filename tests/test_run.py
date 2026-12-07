import unittest
from unittest.mock import patch

from s1rag.llm.client import Completion
from s1rag.llm.embed import EmbeddingUsage
from s1rag.pipeline.rerank import RerankedChunk, Reranking
from s1rag.pipeline.run import QueryClients, _generator, answer
from tests.support import chunk, settings_with_fake_keys

_QUESTION = "Who is Lucia?"


class GeneratorTests(unittest.TestCase):
    def setUp(self) -> None:
        self.settings = settings_with_fake_keys()

    def test_baseline_arm_uses_gen_large(self) -> None:
        self.assertEqual(_generator(self.settings, "baseline_large"), self.settings.models.gen_large)

    def test_arms_that_need_later_steps_are_refused(self) -> None:
        for arm_name in ("closed_book_large", "small_s1", "all_s1"):
            with self.subTest(arm=arm_name), self.assertRaisesRegex(RuntimeError, arm_name):
                _generator(self.settings, arm_name)


class AnswerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.settings = settings_with_fake_keys()
        self.candidates = [chunk("a"), chunk("b"), chunk("c", source_role="distractor")]
        self.kept = [RerankedChunk(self.candidates[2], 0.9), RerankedChunk(self.candidates[0], 0.8)]
        usage = EmbeddingUsage(model="text-embedding-3-large", requests=1, tokens=5)
        reranking = Reranking(self.kept, "cohere/rerank-5-pro", 1200, 0.00006)
        completion = Completion("Lucia is a protagonist [2].", "gpt-6.2-astra", 900, 40, 0.0088, 3.5)
        patches = {
            "retrieve_chunks": patch("s1rag.pipeline.run.retrieve_chunks", return_value=(self.candidates, usage)),
            "request_rerank": patch("s1rag.pipeline.run.request_rerank", return_value=reranking),
            "request_generation": patch("s1rag.pipeline.run.request_generation", return_value=completion),
            "read_ingest_s1": patch("s1rag.pipeline.run.read_ingest_s1", return_value=False),
        }
        self.calls = {name: patcher.start() for name, patcher in patches.items()}
        self.addCleanup(patch.stopall)
        self.result, self.trace = answer(
            _QUESTION, "baseline_large", self.settings, QueryClients(qdrant=object(), embedder=object())
        )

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
        self.assertEqual([record["id"] for record in retrieve.outputs["chunks"]], ["a", "b", "c"])
        self.assertEqual(rerank.inputs["candidate_ids"], ["a", "b", "c"])
        self.assertEqual(rerank.outputs["chunks"][0]["source_role"], "distractor")
        self.assertEqual(rerank.outputs["chunks"][0]["relevance"], 0.9)
        self.assertEqual(context.outputs["context"], self.calls["request_generation"].call_args.args[3])
        self.assertEqual(generate.inputs["prompt_version"], "generate_v1")
        self.assertEqual((generate.input_tokens, generate.output_tokens), (900, 40))
        self.assertEqual(generate.outputs["citations"], [2])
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
