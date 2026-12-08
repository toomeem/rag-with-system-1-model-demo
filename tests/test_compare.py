import unittest
from unittest.mock import patch

from s1rag.demo.compare import Panel, comparison_table, panel_text, request_comparison
from s1rag.pipeline.generate import NOT_COVERED, Answer
from s1rag.pipeline.rerank import RerankedChunk
from s1rag.pipeline.retrieve import RetrievedChunk
from s1rag.pipeline.route import FixedRoute, S1Route
from s1rag.pipeline.run import QueryClients
from s1rag.pipeline.trace import (
    AssignedRouteStep,
    FilterStep,
    GenerateStep,
    S1RouteStep,
    Trace,
    TraceStep,
    VerdictRecord,
)
from s1rag.schemas import RouteDecision
from tests.support import chunk, settings_with_fake_keys

_QUESTION = "Who is Lucia?"


def _trace(*steps: TraceStep, ingest_s1: bool | None = False) -> Trace:
    return Trace(question=_QUESTION, arm="arm", ingest_s1=ingest_s1, steps=list(steps))


def _generate(model: str = "gpt-6.2-astra") -> GenerateStep:
    return GenerateStep(
        model=model,
        prompt_version="generate_v1",
        answer="",
        citations=[],
        not_covered=False,
        cached=False,
        input_tokens=900,
        output_tokens=20,
        cost_usd=0.008,
        latency_s=2.0,
    )


def _verdict(url: str, *, relevant: bool, kept: bool, probability: float) -> VerdictRecord:
    return VerdictRecord(
        id=url,
        url=url,
        section_path=[],
        source_role="primary",
        relevance=0.5,
        relevant=relevant,
        probability=probability,
        kept=kept,
    )


def _s1_route(cached: bool = False) -> S1RouteStep:
    return S1RouteStep(
        model="nace-ai/drex-max",
        generator="small",
        decision=RouteDecision(
            complexity="simple",
            complexity_probabilities={"simple": 0.82, "moderate": 0.15, "complex": 0.03},
            task_type="lookup",
        ),
        prompt_version="route_v2",
        cached=cached,
        cost_usd=0.00003,
        latency_s=0.4,
    )


def _filter(covered: bool, *verdicts: VerdictRecord, cached: bool = False) -> FilterStep:
    return FilterStep(
        model="nace-ai/drex-max",
        prompt_version="filter_v2",
        covered=covered,
        chunks=list(verdicts),
        cached=cached,
        latency_s=0.5,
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

    def test_all_s1_shows_the_route_and_how_sure_s1_was_about_each_chunk(self) -> None:
        kept = (
            _ranked("wanted", "https://gta.wiki/w/Wanted_Level_in_GTA_VI"),
            _ranked("lucia", "https://gta.wiki/w/Lucia"),
        )
        answer = Answer("Six stars [1].", False, (1,), kept)
        route = _s1_route()
        filtered = _filter(
            True,
            _verdict(kept[0].chunk.url, relevant=True, kept=True, probability=0.93),
            _verdict("https://gta.wiki/w/Wanted_Level_in_GTA_V", relevant=False, kept=False, probability=0.04),
            _verdict(kept[1].chunk.url, relevant=False, kept=True, probability=0.31),
        )
        text = panel_text(Panel("All S1", "all_s1", answer, _trace(route, filtered, _generate("gpt-6.1-terra"))))
        self.assertIn("Route: gen_small. S1 called it simple (p=0.82), lookup", text)
        self.assertIn("S1 kept 2 of 3 chunks", text)
        self.assertIn("*  [1] Wanted_Level_in_GTA_VI: p=0.93", text)
        self.assertIn("[2] Lucia: p=0.31, not relevant, kept so the generator has 3 chunks", text)
        self.assertIn("S1 dropped 1:\n       Wanted_Level_in_GTA_V: p=0.04", text)

    def test_an_assigned_route_names_who_picked_it(self) -> None:
        route = AssignedRouteStep(routing="random", generator="large", latency_s=0.0)
        text = panel_text(Panel("Random", "random_routing", Answer("Six.", False, (), ()), _trace(route, _generate())))
        self.assertIn("Route: gen_large (random)", text)

    def test_not_covered_shows_each_verdict_and_never_says_kept(self) -> None:
        answer = Answer(NOT_COVERED, True, (), ())
        filtered = _filter(
            False,
            _verdict("https://gta.wiki/w/Vice_City", relevant=False, kept=True, probability=0.12),
            _verdict("https://gta.wiki/w/Lucia", relevant=True, kept=True, probability=0.88),
        )
        text = panel_text(Panel("All S1", "all_s1", answer, _trace(filtered)))
        self.assertIn(NOT_COVERED, text)
        self.assertIn(
            "S1 found 1 of 2 chunks relevant:\n"
            "       Vice_City: not relevant, p=0.12\n"
            "       Lucia: relevant, p=0.88",
            text,
        )
        self.assertNotIn("kept", text)
        self.assertIn("No generator call: S1 found too little to answer from.", text)

    def test_cached_s1_calls_are_named_next_to_the_cost(self) -> None:
        route = _s1_route(cached=True)
        filtered = _filter(
            True,
            _verdict("https://gta.wiki/w/a", relevant=True, kept=True, probability=0.9),
            _verdict("https://gta.wiki/w/b", relevant=True, kept=True, probability=0.8),
            cached=True,
        )
        text = panel_text(
            Panel("All S1", "all_s1", Answer("Six.", False, (), ()), _trace(route, filtered, _generate())))
        self.assertIn("(includes 2 cached S1 calls at their first-run cost and latency)", text)


class ComparisonTableTests(unittest.TestCase):
    def test_runs_the_three_arms_in_panel_order(self) -> None:
        settings = settings_with_fake_keys()

        def fake_answer(question, routed, called_settings, clients):
            arm = routed.name
            answer = Answer(arm, False, (), ())
            ingest_s1 = None if arm.startswith("closed") else False
            return answer, _trace(_generate(), ingest_s1=ingest_s1)

        with patch("s1rag.demo.compare.answer", side_effect=fake_answer) as answer:
            panels = request_comparison(_QUESTION, settings, QueryClients(qdrant=object(), embedder=object()))
        self.assertEqual([panel.arm for panel in panels], ["closed_book_large", "baseline_large", "all_s1"])
        self.assertEqual([call.args[1].name for call in answer.call_args_list], [panel.arm for panel in panels])
        self.assertEqual(
            [call.args[1].routing for call in answer.call_args_list],
            [FixedRoute("large"), FixedRoute("large"), S1Route()],
        )
        table = comparison_table(_QUESTION, panels)
        self.assertEqual(table.title.plain, _QUESTION)
        self.assertEqual(table.caption.plain, "Index build ingest_s1=False")
        self.assertEqual(
            [column.header.plain for column in table.columns],
            ["Closed book (closed_book_large)", "Baseline (baseline_large)", "All S1 (all_s1)"],
        )


if __name__ == "__main__":
    unittest.main()
