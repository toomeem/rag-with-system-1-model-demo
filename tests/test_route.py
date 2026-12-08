import unittest
from unittest.mock import patch

from s1rag.experiments.oracle import oracle_route
from s1rag.llm.client import Completion
from s1rag.pipeline.route import generator_for, random_route, request_route
from s1rag.schemas import Question, RouteDecision
from tests.support import settings_with_fake_keys


def _decision(complexity: str) -> RouteDecision:
    return RouteDecision(complexity=complexity, task_type="lookup", reason="One fact.")


class GeneratorForTests(unittest.TestCase):
    def test_only_complex_goes_to_the_large_generator(self) -> None:
        choices = [generator_for(_decision(complexity)) for complexity in ("simple", "moderate", "complex")]
        self.assertEqual(choices, ["small", "small", "large"])


class RequestRouteTests(unittest.TestCase):
    def test_asks_s1_for_a_route_decision_about_the_question(self) -> None:
        settings = settings_with_fake_keys()
        reply = (_decision("moderate"), Completion("{}", "gpt-6-luna", 200, 20, 0.00003, 0.4))
        with patch("s1rag.pipeline.route.complete_structured_cached", return_value=reply) as cached:
            result = request_route(settings, "Which safehouse is unlocked last?")
        self.assertIs(result, reply)
        called_settings, spec, prompt_version, messages, schema = cached.call_args.args
        self.assertEqual(prompt_version, "route_v1")
        self.assertEqual(spec, settings.models.s1)
        self.assertIs(schema, RouteDecision)
        system, user = messages
        for word in ("simple", "moderate", "complex", "lookup", "compare", "multi_step", "table", "other"):
            self.assertIn(f"- {word}:", system["content"])
        self.assertEqual(user["content"], "Question: Which safehouse is unlocked last?")


class RandomRouteTests(unittest.TestCase):
    def test_a_rerun_routes_each_question_the_same_way(self) -> None:
        questions = [f"question {number}" for number in range(50)]
        first = [random_route(question, 0.4, seed=7) for question in questions]
        self.assertEqual(first, [random_route(question, 0.4, seed=7) for question in questions])
        self.assertNotEqual(first, [random_route(question, 0.4, seed=8) for question in questions])

    def test_about_the_given_share_goes_to_large(self) -> None:
        routes = [random_route(f"question {number}", 0.3, seed=1) for number in range(2000)]
        self.assertAlmostEqual(routes.count("large") / len(routes), 0.3, delta=0.04)

    def test_share_of_zero_or_one_sends_everything_one_way(self) -> None:
        questions = [f"question {number}" for number in range(100)]
        self.assertEqual({random_route(question, 0.0, seed=1) for question in questions}, {"small"})
        self.assertEqual({random_route(question, 1.0, seed=1) for question in questions}, {"large"})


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
