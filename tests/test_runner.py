import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from s1rag.config import ArmSettings
from s1rag.evals.contamination import known_closed_book_ids, mark_known_closed_book
from s1rag.evals.judge import Judgment
from s1rag.experiments import runner
from s1rag.experiments.runner import (
    ARMS_PATH,
    RunRecord,
    check_build,
    parse_studies,
    pending_tasks,
    read_records,
    read_studies,
    routes_for_repeat,
    run_and_save_arm,
    run_and_save_arms,
    selected_arms,
    settings_with_arms,
)
from s1rag.pipeline.route import AssignedRoute, FixedRoute, S1Route
from s1rag.pipeline.trace import Trace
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


def _record(arm: str, question_id: str, repeat: int, score: str = "correct") -> RunRecord:
    return RunRecord(
        arm=arm,
        question_id=question_id,
        repeat=repeat,
        trace=Trace(question="Q?", arm=arm, ingest_s1=None, steps=[]),
        judgment=Judgment(model="judge", verdict=JudgeVerdict(score=score, reason="r"), chunks=[], cost_usd=0.1),
    )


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


class RunAndSaveTests(unittest.TestCase):
    def test_runs_only_missing_repeats_and_appends_them(self) -> None:
        settings = _study_settings()
        questions = [_question("a"), _question("b")]

        def fake(question, repeat, routed, settings_, clients):
            return _record(routed.name, question.id, repeat)

        with tempfile.TemporaryDirectory() as directory, patch.object(
                runner, "request_judged_answer", side_effect=fake
        ) as call:
            results = Path(directory)
            runner.append_record(_record("closed_book_small", "a", 0), results / "closed_book_small.jsonl")
            arm_run = run_and_save_arm(settings, "closed_book_small", questions, None, workers=2, results_dir=results)
            saved = read_records(results / "closed_book_small.jsonl")
        self.assertEqual(call.call_count, 2 * settings.runs.repeats - 1)
        self.assertEqual((arm_run.already_run, arm_run.ran), (1, 2 * settings.runs.repeats - 1))
        self.assertEqual(len({(r.question_id, r.repeat) for r in saved}), 2 * settings.runs.repeats)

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
