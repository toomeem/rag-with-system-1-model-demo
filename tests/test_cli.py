import unittest

from s1rag.cli import format_answer, format_build
from s1rag.ingest.index import IndexBuild
from s1rag.pipeline.generate import read_answer
from s1rag.pipeline.trace import ContextStep, GenerateStep, Trace
from tests.support import reranked


class FormatAnswerTests(unittest.TestCase):
    def test_shows_the_answer_marked_sources_and_step_costs(self) -> None:
        result = read_answer("From b [2].", reranked("a", "b"))
        trace = Trace(
            question="Which page?",
            arm="baseline_large",
            ingest_s1=False,
            steps=[
                ContextStep(chunk_ids=[], context="", latency_s=0.0),
                GenerateStep(
                    model="gpt-6.2-astra",
                    prompt_version="generate_v1",
                    answer="From b [2].",
                    citations=[2],
                    not_covered=False,
                    cached=False,
                    input_tokens=900,
                    output_tokens=40,
                    cost_usd=0.0088,
                    latency_s=3.5,
                ),
            ],
        )
        self.assertEqual(
            format_answer(result, trace).splitlines(),
            [
                "From b [2].",
                "",
                "Sources (* cited):",
                "   [1] 0.90  https://gta.wiki/w/a",
                "*  [2] 0.80  https://gta.wiki/w/b",
                "",
                "context   -                             0 in     0 out  $0.0000  0.00s",
                "generate  gpt-6.2-astra               900 in    40 out  $0.0088  3.50s",
                "Total $0.0088 in 3.5s. Index build ingest_s1=False.",
            ],
        )


class FormatBuildTests(unittest.TestCase):
    def test_the_s1_line_is_printed_only_for_a_build_with_ingestion_s1(self) -> None:
        build = IndexBuild(
            pages=10, skipped_pages=1, alias_pages=2, chunks=40, repeated_chunks=3, embedding_tokens=5000,
            cost_usd=0.00065, ingest_s1=True, s1_calls=31, s1_cost_usd=0.0123,
        )
        first, second = format_build(build).splitlines()
        self.assertIn("Indexed 40 chunks from 10 pages (1 pages had no text).", first)
        self.assertTrue(first.endswith("ingest_s1=True"))
        self.assertEqual(second, "S1 repair and enrich: 31 calls, $0.01 at first-call cost.")
        without = IndexBuild(**{**build.__dict__, "ingest_s1": False, "s1_calls": 0, "s1_cost_usd": 0.0})
        self.assertEqual(len(format_build(without).splitlines()), 1)


if __name__ == "__main__":
    unittest.main()
