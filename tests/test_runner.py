import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from s1rag.config import ArmSettings
from s1rag.evals.judge import Judgment
from s1rag.experiments import runner
from s1rag.experiments.runner import (
    ARMS_PATH,
    RunRecord,
    check_build,
    donor_records,
    known_closed_book_ids,
    mark_known_closed_book,
    parse_studies,
    pending_tasks,
    pilot_questions,
    record_generator,
    read_studies,
    routes_for_repeat,
    run_and_save_arm,
    run_and_save_arms,
    selected_arms,
    settings_with_arms,
)
from s1rag.jsonl import append_jsonl, read_models
from s1rag.pipeline.generate import Answer
from s1rag.pipeline.route import AssignedRoute, FixedRoute, S1Route
from s1rag.pipeline.trace import AssignedRouteStep, GenerateStep, Trace
from s1rag.schemas import JudgeVerdict, Question
from tests.support import settings_with_fake_keys


def _question(question_id: str, difficulty: str = "easy") -> Question:
    return Question(
        id=question_id,
        question=f"Question {question_id}?",
        reference_answer="R.",
        source_urls=[],
        category="lookup",
        difficulty=difficulty,
        spoiler=False,
    )


def _generate(answer: str = "A.") -> GenerateStep:
    return GenerateStep(
        model="gpt-6-luna", prompt_version="v", answer=answer, citations=[], not_covered=False, cached=False,
        cost_usd=0.01,
        latency_s=1.0,
    )


def _record(
        arm: str,
        question_id: str,
        repeat: int,
        score: str = "correct",
        *,
        ingest_s1: bool | None = None,
        steps: list | None = None,
) -> RunRecord:
    return RunRecord(
        arm=arm,
        question_id=question_id,
        repeat=repeat,
        trace=Trace(question="Q?", arm=arm, ingest_s1=ingest_s1, steps=[_generate()] if steps is None else steps),
        judgment=Judgment(model="judge", verdict=JudgeVerdict(score=score, reason="r"), chunks=[], cost_usd=0.1),
    )


def _fake_answer(question, routed, settings, clients, generator, route_steps, sample):
    """Stands in for the paid pipeline: the answer names the generator, so a test can see which one ran."""
    trace = Trace(question=question, arm=routed.name, ingest_s1=False, steps=[*route_steps, _generate(generator)])
    return Answer(text=generator, not_covered=False, citations=(), sources=()), trace


def _fake_judgment(settings, question, answer_text, context):
    return Judgment(model="judge", verdict=JudgeVerdict(score="correct", reason="r"), chunks=[], cost_usd=0.1)


def _study_settings():
    settings = settings_with_fake_keys()
    return settings_with_arms(settings, read_studies(settings).arms)


class StudiesTests(unittest.TestCase):
    def test_the_checked_in_arms_file_parses_and_names_only_defined_arms(self) -> None:
        studies = read_studies(settings_with_fake_keys(), ARMS_PATH)
        self.assertIn("random_routing", studies.arms)
        self.assertIn("closed_book_large", studies.arms)
        self.assertEqual(studies.studies["study_4_headline"], ["baseline_large", "small_s1", "all_s1"])

    def test_an_arm_defined_twice_or_a_study_naming_an_unknown_arm_is_rejected(self) -> None:
        config_arms = {"a": ArmSettings(name="a", routing="small")}
        with self.assertRaisesRegex(ValueError, "both"):
            parse_studies(config_arms, {"arms": {"a": {"routing": "large"}}})
        with self.assertRaisesRegex(ValueError, "not defined: b"):
            parse_studies(config_arms, {"studies": {"s": ["a", "b"]}})

    def test_selected_arms_keep_order_and_drop_repeats(self) -> None:
        studies = read_studies(settings_with_fake_keys())
        names = selected_arms(studies, ["study_4_first_headline", "study_2_routing"], ["baseline_large"])
        self.assertEqual(names[:4], ["baseline_large", "always_small", "s1_router", "always_large"])
        self.assertEqual(len(names), len(set(names)))
        with self.assertRaises(ValueError):
            selected_arms(studies, ["no_such_study"], [])


class CheckBuildTests(unittest.TestCase):
    def test_closed_book_needs_no_build(self) -> None:
        check_build(ArmSettings(name="cb", rag=False, routing="small"), None)

    def test_an_arm_on_the_wrong_or_no_build_is_refused(self) -> None:
        arm = ArmSettings(name="small_s1", ingest_s1=True, filter=True, routing="small")
        with self.assertRaisesRegex(RuntimeError, "needs ingest_s1=True"):
            check_build(arm, False)
        with self.assertRaisesRegex(RuntimeError, "no finished index build"):
            check_build(arm, None)
        check_build(arm, True)


class RoutesTests(unittest.TestCase):
    def test_fixed_s1_and_oracle_routes(self) -> None:
        settings = _study_settings()
        questions = [_question("a"), _question("b", "hard")]
        small = routes_for_repeat(settings, settings.arms["always_small"], questions, 0, None)
        s1 = routes_for_repeat(settings, settings.arms["s1_router"], questions, 0, None)
        oracle = routes_for_repeat(settings, settings.arms["oracle_routing"], questions, 0, None)
        self.assertEqual({r.routing for r in small.values()}, {FixedRoute("small")})
        self.assertEqual({r.routing for r in s1.values()}, {S1Route()})
        self.assertEqual(oracle["a"].routing, AssignedRoute("small", "oracle"))
        self.assertEqual(oracle["b"].routing, AssignedRoute("large", "oracle"))

    def test_random_routing_sends_the_s1_count_to_large_and_reruns_the_same_way(self) -> None:
        settings = _study_settings()
        arm = settings.arms["random_routing"]
        questions = [_question(str(number)) for number in range(10)]
        routes = routes_for_repeat(settings, arm, questions, 1, large_count=3)
        generators = [route.routing.generator for route in routes.values()]
        self.assertEqual(generators.count("large"), 3)
        self.assertEqual(routes, routes_for_repeat(settings, arm, questions, 1, large_count=3))
        with self.assertRaises(ValueError):
            routes_for_repeat(settings, arm, questions, 1, large_count=None)


class PendingTasksTests(unittest.TestCase):
    def test_saved_question_repeats_are_skipped(self) -> None:
        tasks = pending_tasks([_question("a"), _question("b")], 2, {("a", 0), ("b", 1)})
        self.assertEqual([(question.id, repeat) for question, repeat in tasks], [("b", 0), ("a", 1)])


class PilotTests(unittest.TestCase):
    def test_the_pilot_is_the_first_questions_by_id(self) -> None:
        questions = [_question("c"), _question("a"), _question("b")]
        self.assertEqual([q.id for q in pilot_questions(questions, 2)], ["a", "b"])
        self.assertEqual(pilot_questions(questions, None), questions)


class DonorTests(unittest.TestCase):
    def test_a_record_is_filed_under_its_build_filter_and_route(self) -> None:
        settings = _study_settings()
        routed = _record("oracle_routing", "a", 0, ingest_s1=False, steps=[
            AssignedRouteStep(routing="oracle", generator="large", latency_s=0.0), _generate(),
        ])
        donors = donor_records(settings.arms, {"oracle_routing": [routed]})
        self.assertEqual(list(donors), [((True, False, True, "large"), "a", 0)])

    def test_a_routed_record_without_a_route_step_is_rejected(self) -> None:
        settings = _study_settings()
        with self.assertRaisesRegex(ValueError, "no route step"):
            record_generator(_record("s1_router", "a", 0), settings.arms["s1_router"])


class RunAndSaveTests(unittest.TestCase):
    def setUp(self) -> None:
        self.settings = _study_settings()
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.results = Path(directory.name)
        self.answer = patch.object(runner, "answer_with_route", side_effect=_fake_answer).start()
        self.judge = patch.object(runner, "request_judgment", side_effect=_fake_judgment).start()
        patch.object(runner, "read_current_build", return_value=False).start()
        self.addCleanup(patch.stopall)

    def _run(self, arm: str, questions: list[Question], limit: int | None = None):
        return run_and_save_arm(self.settings, arm, questions, None, workers=2, results_dir=self.results, limit=limit)

    def test_runs_only_missing_repeats_and_appends_them(self) -> None:
        questions = [_question("a"), _question("b")]
        append_jsonl(self.results / "closed_book_small.jsonl", _record("closed_book_small", "a", 0))
        arm_run = self._run("closed_book_small", questions)
        saved = read_models(self.results / "closed_book_small.jsonl", RunRecord)
        repeats = self.settings.runs.repeats
        self.assertEqual(self.answer.call_count, 2 * repeats - 1)
        self.assertEqual((arm_run.already_run, arm_run.ran, arm_run.reused), (1, 2 * repeats - 1, 0))
        self.assertEqual(len({(r.question_id, r.repeat) for r in saved}), 2 * repeats)
        # Each repeat is its own cached draw, so the generator must be told which one it is answering.
        answered = {(call.args[0], call.kwargs["sample"]) for call in self.answer.call_args_list}
        expected = {(q.question, repeat) for q in questions for repeat in range(repeats)} - {("Question a?", 0)}
        self.assertEqual(answered, expected)

    def test_an_arm_with_the_same_pipeline_copies_instead_of_paying(self) -> None:
        questions = [_question("a")]
        self._run("rerank_s1_filter", questions)
        self.answer.reset_mock()
        arm_run = self._run("always_small", questions)
        self.answer.assert_not_called()
        self.assertEqual((arm_run.ran, arm_run.reused, arm_run.pipeline_cost_usd), (0, self.settings.runs.repeats, 0))
        copied = read_models(self.results / "always_small.jsonl", RunRecord)
        self.assertEqual({(r.arm, r.trace.arm) for r in copied}, {("always_small", "always_small")})

    def test_a_routed_arm_copies_the_fixed_arm_on_its_route_and_pays_for_the_rest(self) -> None:
        questions = [_question("a", "easy"), _question("b", "hard")]
        self._run("always_small", questions)
        self.answer.reset_mock()
        arm_run = self._run("oracle_routing", questions)
        repeats = self.settings.runs.repeats
        self.assertEqual((arm_run.ran, arm_run.reused), (repeats, repeats))
        self.assertEqual({call.args[4] for call in self.answer.call_args_list}, {"large"})
        saved = {r.question_id: r for r in read_models(self.results / "oracle_routing.jsonl", RunRecord) if
                 r.repeat == 0}
        self.assertEqual([step.name for step in saved["a"].trace.steps], ["route", "generate"])
        self.assertEqual(saved["a"].trace.steps[0].generator, "small")
        self.assertEqual(saved["a"].trace.steps[1].answer, "small")

    def test_a_record_from_another_build_is_not_copied(self) -> None:
        stale = _record("rerank_s1_filter", "a", 0, ingest_s1=True)
        append_jsonl(self.results / "rerank_s1_filter.jsonl", stale)
        arm_run = self._run("always_small", [_question("a")])
        self.assertEqual((arm_run.ran, arm_run.reused), (self.settings.runs.repeats, 0))

    def test_a_pilot_runs_only_the_first_questions_by_id(self) -> None:
        arm_run = self._run("closed_book_small", [_question("b"), _question("a")], limit=1)
        saved = read_models(self.results / "closed_book_small.jsonl", RunRecord)
        self.assertEqual(arm_run.ran, self.settings.runs.repeats)
        self.assertEqual({r.question_id for r in saved}, {"a"})

    def test_an_unconfigured_judge_stops_the_run_before_any_paid_call(self) -> None:
        settings = _study_settings()
        settings.models.judge.provider = "<other-provider>"
        with patch.object(runner, "run_and_save_arm") as run_arm, self.assertRaises(RuntimeError):
            run_and_save_arms(settings, ["closed_book_small"], [_question("a")], workers=1)
        run_arm.assert_not_called()


class ContaminationTests(unittest.TestCase):
    def test_any_correct_closed_book_repeat_marks_a_question_known(self) -> None:
        records = [
            _record("closed_book_small", "a", 0, "incorrect"),
            _record("closed_book_large", "a", 2, "correct"),
            _record("closed_book_large", "b", 0, "partial"),
            _record("baseline_large", "c", 0, "correct"),
        ]
        self.assertEqual(known_closed_book_ids(records), {"a"})

    def test_marking_sets_and_clears_the_flag(self) -> None:
        stale = _question("b").model_copy(update={"known_closed_book": True})
        marked = mark_known_closed_book([_question("a"), stale], {"a"})
        self.assertEqual([q.known_closed_book for q in marked], [True, False])


if __name__ == "__main__":
    unittest.main()
