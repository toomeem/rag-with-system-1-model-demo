import unittest
from unittest.mock import patch

from s1rag.demo.compare import Panel, comparison_table, panel_text, request_comparison
from s1rag.pipeline.generate import NOT_COVERED, Answer
from s1rag.pipeline.rerank import RerankedChunk
from s1rag.pipeline.retrieve import RetrievedChunk
from s1rag.pipeline.run import QueryClients
from s1rag.pipeline.trace import Trace, TraceStep
from tests.support import chunk, settings_with_fake_keys

_QUESTION = "Who is Lucia?"


def _trace(*steps: TraceStep, ingest_s1: bool | None = False) -> Trace:
    return Trace(question=_QUESTION, arm="arm", ingest_s1=ingest_s1, steps=list(steps))


def _generate(model: str = "gpt-6.2-astra") -> TraceStep:
    return TraceStep(
        name="generate",
        model=model,
        inputs={},
        outputs={},
        input_tokens=900,
        output_tokens=20,
        cost_usd=0.008,
        latency_s=2.0,
    )


def _ranked(name: str, url: str) -> RerankedChunk:
    base = chunk(name)
    return RerankedChunk(
        RetrievedChunk(
            base.id, base.score, base.text, url, base.section_path, base.position, None, None, base.source_role
        ),
        0.5,
    )


class PanelTextTests(unittest.TestCase):
    def test_closed_book_shows_the_answer_and_no_sources(self) -> None:
        answer = Answer("Lucia is a protagonist.", False, (), ())
        panel = Panel("Closed book", "closed_book_large", answer, _trace(_generate(), ingest_s1=None))
        self.assertEqual(
            panel_text(panel),
            "Lucia is a protagonist.\n\n$0.0080 in 2.0s. gpt-6.2-astra read 900 tokens.",
        )

    def test_baseline_marks_the_cited_sources(self) -> None:
        sources = (
            _ranked("safehouses", "https://gta.wiki/w/Safehouses_in_GTA_VI#Safehouses"),
            _ranked("vice", "https://gta.wiki/w/Vice_City"),
        )
        answer = Answer("From the first [1].", False, (1,), sources)
        text = panel_text(Panel("Baseline", "baseline_large", answer, _trace(_generate())))
        self.assertIn(
            "Sources (* cited):\n*  [1] Safehouses_in_GTA_VI#Safehouses\n   [2] Vice_City",
            text,
        )

    def test_all_s1_shows_the_route_and_why_chunks_were_dropped(self) -> None:
        kept = (
            _ranked("wanted", "https://gta.wiki/w/Wanted_Level_in_GTA_VI"),
            _ranked("lucia", "https://gta.wiki/w/Lucia"),
        )
        answer = Answer("Six stars [1].", False, (1,), kept)
        route = TraceStep(
            name="route",
            model="gpt-6-luna",
            inputs={"routing": "s1"},
            outputs={"generator": "small", "complexity": "simple", "task_type": "lookup", "reason": "One fact."},
            latency_s=0.4,
        )
        filtered = TraceStep(
            name="filter",
            model="gpt-6-luna",
            inputs={},
            outputs={
                "chunks": [
                    {"url": kept[0].chunk.url, "relevant": True, "kept": True, "reason": "About GTA VI."},
                    {
                        "url": "https://gta.wiki/w/Wanted_Level_in_GTA_V",
                        "relevant": False,
                        "kept": False,
                        "reason": "About GTA V.",
                    },
                    {"url": kept[1].chunk.url, "relevant": False, "kept": True, "reason": "A different subject."},
                ]
            },
            latency_s=0.5,
        )
        text = panel_text(Panel("All S1", "all_s1", answer, _trace(route, filtered, _generate("gpt-6.1-terra"))))
        self.assertIn("Route: gen_small. S1 called it simple, lookup: One fact.", text)
        self.assertIn("S1 kept 2 of 3 chunks", text)
        self.assertIn("*  [1] Wanted_Level_in_GTA_VI: About GTA VI.", text)
        self.assertIn("[2] Lucia: not relevant, kept so the generator has 3 chunks. A different subject.", text)
        self.assertIn("S1 dropped 1:\n       Wanted_Level_in_GTA_V: About GTA V.", text)

    def test_not_covered_names_the_missing_generator_call(self) -> None:
        answer = Answer(NOT_COVERED, True, (), ())
        filtered = TraceStep(name="filter", inputs={}, outputs={"chunks": []}, cost_usd=0.001, latency_s=0.5)
        text = panel_text(Panel("All S1", "all_s1", answer, _trace(filtered)))
        self.assertIn(NOT_COVERED, text)
        self.assertIn("No generator call: S1 found too little to answer from.", text)


class ComparisonTableTests(unittest.TestCase):
    def test_runs_the_three_arms_in_panel_order(self) -> None:
        settings = settings_with_fake_keys()

        def fake_answer(question, arm, called_settings, clients):
            answer = Answer(arm, False, (), ())
            ingest_s1 = None if arm.startswith("closed") else False
            return answer, _trace(_generate(), ingest_s1=ingest_s1)

        with patch("s1rag.demo.compare.answer", side_effect=fake_answer) as answer:
            panels = request_comparison(_QUESTION, settings, QueryClients(qdrant=object(), embedder=object()))
        self.assertEqual([panel.arm for panel in panels], ["closed_book_large", "baseline_large", "all_s1"])
        self.assertEqual([call.args[1] for call in answer.call_args_list], [panel.arm for panel in panels])
        table = comparison_table(_QUESTION, panels)
        self.assertEqual(table.title.plain, _QUESTION)
        self.assertEqual(table.caption.plain, "Index build ingest_s1=False")
        self.assertEqual(
            [column.header.plain for column in table.columns],
            ["Closed book (closed_book_large)", "Baseline (baseline_large)", "All S1 (all_s1)"],
        )


if __name__ == "__main__":
    unittest.main()
