import unittest

from s1rag.cli import format_answer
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


if __name__ == "__main__":
    unittest.main()
