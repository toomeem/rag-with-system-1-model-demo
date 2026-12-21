import unittest
from unittest.mock import patch

from s1rag.config import ArmSettings
from s1rag.experiments.runner import oracle_route
from s1rag.llm.client import Choice, Decision, DecisionAnswers, Usage
from s1rag.pipeline.route import (
    AssignedRoute,
    FixedRoute,
    RoutedArm,
    S1Route,
    assigned_arm,
    config_arm,
    generator_for,
    random_routes,
    request_route,
)
from s1rag.schemas import Question, RouteDecision
from tests.support import settings_with_fake_keys


def _decision(complexity: str) -> RouteDecision:
    return RouteDecision(complexity=complexity, complexity_probabilities={complexity: 1.0}, task_type="lookup")


class GeneratorForTests(unittest.TestCase):
    def test_only_complex_goes_to_the_large_generator(self) -> None:
        choices = [generator_for(_decision(complexity)) for complexity in ("simple", "moderate", "complex")]
        self.assertEqual(choices, ["small", "small", "large"])


class RequestRouteTests(unittest.TestCase):
    def test_asks_s1_two_choice_questions_about_the_question(self) -> None:
        settings = settings_with_fake_keys()
        complexity = {"simple": 0.2, "moderate": 0.7, "complex": 0.1}
        answers = DecisionAnswers(
            choices={
                "complexity": Choice(choice="moderate", probabilities=complexity),
                "task_type": Choice(choice="table", probabilities={"table": 0.9, "lookup": 0.1}),
            }
        )
        decision = Decision(answers=answers, usage=Usage(model="nace-ai/drex-max", input_tokens=120, output_tokens=0, cost_usd=0.000004, latency_s=0.2))
        with patch("s1rag.pipeline.route.decide_cached", return_value=decision) as cached:
            route_decision, call = request_route(settings, "Which safehouse is unlocked last?")
        self.assertIs(call, decision)
        self.assertEqual(
            route_decision,
            RouteDecision(complexity="moderate", complexity_probabilities=complexity, task_type="table"),
        )
        _settings, spec, prompt, fields, questions = cached.call_args.args
        self.assertEqual(prompt.version, "route_v2")
        self.assertEqual(spec, settings.models.s1)
        options = {question["name"]: [choice["value"] for choice in question["choices"]] for question in questions}
        self.assertEqual(
            options,
            {
                "complexity": ["simple", "moderate", "complex"],
                "task_type": ["lookup", "table", "compare", "multi_step", "other"],
            },
        )
        self.assertTrue(prompt.input_text(**fields).endswith("Question: Which safehouse is unlocked last?"))

    def test_a_pick_outside_the_options_raises(self) -> None:
        settings = settings_with_fake_keys()
        answers = DecisionAnswers(
            choices={
                "complexity": Choice(choice="trivial", probabilities={"trivial": 1.0}),
                "task_type": Choice(choice="lookup", probabilities={"lookup": 1.0}),
            }
        )
        decision = Decision(answers=answers, usage=Usage(model="nace-ai/drex-max", input_tokens=120, output_tokens=0, cost_usd=0.000004, latency_s=0.2))
        with patch("s1rag.pipeline.route.decide_cached", return_value=decision):
            with self.assertRaisesRegex(ValueError, "complexity"):
                request_route(settings, "Which safehouse is unlocked last?")


class RoutedArmTests(unittest.TestCase):
    def setUp(self) -> None:
        self.settings = settings_with_fake_keys()
        self.settings.arms["random_routing"] = ArmSettings(name="random_routing", filter=True, routing="random")
        self.settings.arms["oracle_routing"] = ArmSettings(name="oracle_routing", filter=True, routing="oracle")

    def test_a_config_arm_routes_the_way_its_config_says(self) -> None:
        self.assertEqual(config_arm(self.settings, "closed_book_small").routing, FixedRoute("small"))
        self.assertEqual(config_arm(self.settings, "closed_book_large").routing, FixedRoute("large"))
        self.assertEqual(config_arm(self.settings, "all_s1").routing, S1Route())
        self.assertEqual(config_arm(self.settings, "all_s1").name, "all_s1")

    def test_a_random_or_oracle_arm_gets_its_routes_from_the_runner(self) -> None:
        for name in ("random_routing", "oracle_routing"):
            with self.subTest(arm=name), self.assertRaisesRegex(ValueError, "its routes come from the runner"):
                config_arm(self.settings, name)

    def test_an_assigned_route_takes_its_method_from_the_config(self) -> None:
        self.assertEqual(assigned_arm(self.settings, "random_routing", "large").routing,
                         AssignedRoute("large", "random"))
        self.assertEqual(assigned_arm(self.settings, "oracle_routing", "small").routing,
                         AssignedRoute("small", "oracle"))

    def test_the_runner_cannot_assign_a_route_to_an_arm_that_names_its_own(self) -> None:
        for name in ("closed_book_small", "all_s1"):
            with self.subTest(arm=name), self.assertRaisesRegex(ValueError, "runner cannot assign"):
                assigned_arm(self.settings, name, "large")

    def test_a_routing_that_contradicts_the_config_cannot_be_built(self) -> None:
        arms = self.settings.arms
        for name, routing in (
                ("closed_book_small", FixedRoute("large")),
                ("closed_book_small", AssignedRoute("large", "oracle")),
                ("closed_book_small", S1Route()),
                ("all_s1", FixedRoute("small")),
                ("random_routing", FixedRoute("large")),
                ("random_routing", S1Route()),
                ("random_routing", AssignedRoute("large", "oracle")),
                ("oracle_routing", AssignedRoute("large", "random")),
        ):
            with self.subTest(arm=name, routing=routing), self.assertRaisesRegex(ValueError, f"arm {name} routes by"):
                RoutedArm(arms[name], routing)


class RandomRoutesTests(unittest.TestCase):
    def test_exactly_the_given_count_goes_to_large_for_every_seed(self) -> None:
        questions = [f"question {number}" for number in range(150)]
        counts = {random_routes(questions, 45, seed).count("large") for seed in range(1000)}
        self.assertEqual(counts, {45})

    def test_a_rerun_routes_each_question_the_same_way(self) -> None:
        questions = [f"question {number}" for number in range(50)]
        first = random_routes(questions, 20, seed=7)
        self.assertEqual(first, random_routes(questions, 20, seed=7))
        self.assertNotEqual(first, random_routes(questions, 20, seed=8))

    def test_routes_follow_the_order_of_the_questions(self) -> None:
        questions = [f"question {number}" for number in range(30)]
        routes = dict(zip(questions, random_routes(questions, 10, seed=3), strict=True))
        reversed_routes = random_routes(questions[::-1], 10, seed=3)
        self.assertEqual(reversed_routes, [routes[question] for question in questions[::-1]])

    def test_a_count_of_zero_or_all_sends_everything_one_way(self) -> None:
        questions = [f"question {number}" for number in range(100)]
        self.assertEqual(set(random_routes(questions, 0, seed=1)), {"small"})
        self.assertEqual(set(random_routes(questions, 100, seed=1)), {"large"})

    def test_a_count_outside_the_questions_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "outside 0..2"):
            random_routes(["a", "b"], 3, seed=1)


class OracleRouteTests(unittest.TestCase):
    def test_the_reviewers_label_picks_the_generator(self) -> None:
        def question(difficulty: str) -> Question:
            return Question(
                id="q1",
                question="How many radio stations are there?",
                reference_answer="24",
                source_urls=["https://gta.wiki/w/Radio_Stations_in_GTA_VI"],
                category="lookup",
                difficulty=difficulty,
                spoiler=False,
            )

        self.assertEqual(oracle_route(question("easy")), "small")
        self.assertEqual(oracle_route(question("hard")), "large")


if __name__ == "__main__":
    unittest.main()
