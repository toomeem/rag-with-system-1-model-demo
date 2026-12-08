import unittest

from s1rag.evals.judge import ChunkJudgment, Judgment
from s1rag.evals.metrics import (
    accuracy,
    arm_metrics,
    bootstrap,
    context_precision,
    context_sources,
    distractor_rate,
    generator_tokens,
    metrics_by_category,
    question_means,
    recall_at_keep,
    unanswerable_handled,
)
from s1rag.experiments.runner import RunRecord
from s1rag.pipeline.trace import (
    ContextStep,
    FilterStep,
    GenerateStep,
    RerankStep,
    SourceRecord,
    Trace,
    VerdictRecord,
)
from s1rag.schemas import JudgeVerdict, Question

_WIKI = "https://gta.wiki/w/"


def _question(question_id: str = "q-1", category: str = "lookup") -> Question:
    return Question(
        id=question_id,
        question="Q?",
        reference_answer="R.",
        source_urls=[_WIKI + "Right"],
        category=category,
        difficulty="easy",
        spoiler=False,
    )


def _source(name: str, role: str = "primary", anchor: str = "") -> SourceRecord:
    return SourceRecord(id=name, url=_WIKI + name + anchor, section_path=[], source_role=role, relevance=0.5)


def _generate(tokens: int = 900, not_covered: bool = False) -> GenerateStep:
    return GenerateStep(
        model="gpt-6.1-terra",
        prompt_version="generate_v1",
        answer="A.",
        citations=[],
        not_covered=not_covered,
        cached=False,
        input_tokens=tokens,
        cost_usd=0.01,
        latency_s=2.0,
    )


def _record(
        score: str = "correct",
        *,
        question_id: str = "q-1",
        repeat: int = 0,
        steps: list | None = None,
        ingest_s1: bool | None = False,
        relevant: list[bool] = (),
) -> RunRecord:
    return RunRecord(
        arm="arm",
        question_id=question_id,
        repeat=repeat,
        trace=Trace(question="Q?", arm="arm", ingest_s1=ingest_s1, steps=[_generate()] if steps is None else steps),
        judgment=Judgment(
            model="judge",
            verdict=JudgeVerdict(score=score, reason="r"),
            chunks=[ChunkJudgment(id=str(n), relevant=flag, reason="r") for n, flag in enumerate(relevant)],
            cost_usd=0.5,
        ),
    )


def _rag_steps(sources: list[SourceRecord], context_ids: list[str]) -> list:
    return [
        RerankStep(candidate_ids=[], keep=12, chunks=sources, cached=False, latency_s=0.3),
        ContextStep(chunk_ids=context_ids, context="", latency_s=0.0),
        _generate(),
    ]


class RecordValueTests(unittest.TestCase):
    def test_accuracy_maps_scores(self) -> None:
        self.assertEqual([accuracy(_record(s), _question()) for s in ("correct", "partial", "incorrect")], [1, 0.5, 0])

    def test_recall_looks_for_a_source_page_in_the_reranked_chunks(self) -> None:
        hit = _record(steps=_rag_steps([_source("Wrong"), _source("Right", anchor="#Specs")], []))
        miss = _record(steps=_rag_steps([_source("Wrong")], []))
        self.assertEqual(recall_at_keep(hit, _question()), 1.0)
        self.assertEqual(recall_at_keep(miss, _question()), 0.0)
        self.assertIsNone(recall_at_keep(hit, _question(category="unanswerable")))
        self.assertIsNone(recall_at_keep(_record(ingest_s1=None), _question()))

    def test_distractor_rate_counts_only_the_chunks_the_generator_read(self) -> None:
        sources = [_source("a", "distractor"), _source("b"), _source("c", "distractor"), _source("d")]
        record = _record(steps=_rag_steps(sources, ["a", "b", "d"]))
        self.assertAlmostEqual(distractor_rate(record, _question()), 1 / 3)
        self.assertIsNone(distractor_rate(_record(ingest_s1=None), _question()))

    def test_context_comes_from_the_filter_when_there_is_one(self) -> None:
        verdict = VerdictRecord(**_source("x").model_dump(), relevant=True, probability=0.9, kept=True)
        steps = [
            RerankStep(candidate_ids=[], keep=12, chunks=[_source("x")], cached=False, latency_s=0.1),
            FilterStep(prompt_version="filter_v2", covered=True, chunks=[verdict], cached=False, latency_s=0.1),
            ContextStep(chunk_ids=["x"], context="", latency_s=0.0),
            _generate(),
        ]
        self.assertEqual(context_sources(_record(steps=steps)), [verdict])

    def test_unanswerable_handled_reads_the_not_covered_answer_or_the_filter(self) -> None:
        unanswerable = _question(category="unanswerable")
        said_so = _record(steps=[_generate(not_covered=True)])
        answered = _record(steps=[_generate()])
        filtered = _record(
            steps=[FilterStep(prompt_version="filter_v2", covered=False, chunks=[], cached=False, latency_s=0.1)])
        self.assertEqual([unanswerable_handled(r, unanswerable) for r in (said_so, answered, filtered)], [1, 0, 1])
        self.assertIsNone(unanswerable_handled(said_so, _question()))
        self.assertIsNone(unanswerable_handled(_record(ingest_s1=None), unanswerable))

    def test_context_precision_and_generator_tokens(self) -> None:
        self.assertAlmostEqual(context_precision(_record(relevant=[True, False, True, True]), _question()), 0.75)
        self.assertIsNone(context_precision(_record(), _question()))
        self.assertEqual(generator_tokens(_record(steps=[_generate(tokens=1234)]), _question()), 1234)
        self.assertEqual(generator_tokens(_record(steps=[]), _question()), 0)


class AggregationTests(unittest.TestCase):
    def test_repeats_are_averaged_before_questions_are(self) -> None:
        questions = {"q-1": _question("q-1"), "q-2": _question("q-2")}
        records = [
            _record("correct", question_id="q-1", repeat=0),
            _record("incorrect", question_id="q-1", repeat=1),
            _record("correct", question_id="q-2", repeat=0),
        ]
        self.assertEqual(question_means(records, questions, accuracy), [0.5, 1.0])

    def test_bootstrap_brackets_the_mean_and_is_repeatable(self) -> None:
        values = [0.0, 0.5, 1.0, 1.0, 0.0, 1.0, 0.5, 1.0]
        estimate = bootstrap(values)
        self.assertAlmostEqual(estimate.mean, 0.625)
        self.assertLessEqual(estimate.low, estimate.mean)
        self.assertGreaterEqual(estimate.high, estimate.mean)
        self.assertEqual(estimate, bootstrap(values))
        self.assertIsNone(bootstrap([]))

    def test_arm_metrics_keep_only_the_given_questions(self) -> None:
        records = [_record("correct", question_id="q-1"), _record("incorrect", question_id="q-2")]
        metrics = arm_metrics("arm", records, [_question("q-1")])
        self.assertEqual(metrics.estimates["accuracy"].mean, 1.0)
        self.assertEqual(metrics.estimates["accuracy"].questions, 1)
        self.assertIsNone(metrics.estimates["recall_at_12"])
        self.assertEqual((metrics.latency_p50_s, metrics.latency_p95_s), (2.0, 2.0))

    def test_categories_are_reported_separately(self) -> None:
        questions = [_question("q-1", "lookup"), _question("q-2", "table")]
        records = [_record("correct", question_id="q-1"), _record("incorrect", question_id="q-2")]
        by_category = metrics_by_category("arm", records, questions)
        self.assertEqual({c: m.estimates["accuracy"].mean for c, m in by_category.items()}, {"lookup": 1, "table": 0})


if __name__ == "__main__":
    unittest.main()
