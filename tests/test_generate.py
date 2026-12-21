import unittest
from unittest.mock import patch

from s1rag.llm.client import Completion, Usage
from s1rag.pipeline.generate import (
    NOT_COVERED,
    build_context,
    cited_sources,
    read_answer,
    request_closed_book,
    request_generation,
    says_not_covered,
)
from tests.support import chunk, reranked, settings_with_fake_keys


class CitedSourcesTests(unittest.TestCase):
    def test_lists_each_source_once_in_order_of_first_use(self) -> None:
        self.assertEqual(cited_sources("Lucia [3] and Jason [1]. Both [3][2].", 4), (3, 1, 2))

    def test_reads_grouped_citations(self) -> None:
        self.assertEqual(cited_sources("They meet in Vice City [2, 4].", 4), (2, 4))

    def test_number_without_a_source_is_not_a_citation(self) -> None:
        self.assertEqual(cited_sources("Opened in 2026 [0][5][2026] per the wiki [2].", 4), (2,))


class SaysNotCoveredTests(unittest.TestCase):
    def test_missing_period_and_trailing_remark_still_count(self) -> None:
        self.assertTrue(says_not_covered("not covered in the sources"))
        self.assertTrue(says_not_covered(f"{NOT_COVERED} The sources describe another mission."))

    def test_partial_answer_does_not_count(self) -> None:
        self.assertFalse(says_not_covered("Lucia is a protagonist [1]. Her age is not covered in the sources."))


class ReadAnswerTests(unittest.TestCase):
    def test_keeps_sources_in_rank_order_with_their_citations(self) -> None:
        sources = reranked("a", "b", "c")
        answer = read_answer("From b [2].", sources)
        self.assertEqual(answer.text, "From b [2].")
        self.assertEqual(answer.citations, (2,))
        self.assertFalse(answer.not_covered)
        self.assertEqual(answer.sources, tuple(sources))

    def test_not_covered_reply_cites_nothing(self) -> None:
        answer = read_answer(NOT_COVERED, reranked("a"))
        self.assertTrue(answer.not_covered)
        self.assertEqual(answer.citations, ())


class RequestGenerationTests(unittest.TestCase):
    def test_prompt_carries_the_rules_sources_and_question(self) -> None:
        settings = settings_with_fake_keys()
        completion = Completion(text="Lucia [1].", usage=Usage(model="gpt-6.2-astra", input_tokens=10, output_tokens=5, cost_usd=0.001, latency_s=0.5))
        with patch("s1rag.pipeline.generate.complete", return_value=completion) as complete:
            result = request_generation(settings, settings.models.gen_large, "Who is Lucia?", "[1] url\n{text}", None)
        self.assertIs(result, completion)
        called_settings, generator, messages = complete.call_args.args
        self.assertIs(called_settings, settings)
        self.assertEqual(generator, settings.models.gen_large)
        system, user = messages
        self.assertEqual(system["role"], "system")
        self.assertIn(f"reply with exactly this sentence and nothing else: {NOT_COVERED}", system["content"])
        self.assertIn("square brackets, like [2]", system["content"])
        self.assertEqual(user, {"role": "user", "content": "Sources:\n\n[1] url\n{text}\n\nQuestion: Who is Lucia?"})


class RequestClosedBookTests(unittest.TestCase):
    def test_asks_with_the_question_and_no_sources(self) -> None:
        settings = settings_with_fake_keys()
        completion = Completion(text="Lucia.", usage=Usage(model="gpt-6.2-astra", input_tokens=10, output_tokens=5, cost_usd=0.001, latency_s=0.5))
        with patch("s1rag.pipeline.generate.complete", return_value=completion) as complete:
            result = request_closed_book(settings, settings.models.gen_large, "Who is Lucia?", None)
        self.assertIs(result, completion)
        _settings, generator, messages = complete.call_args.args
        self.assertEqual(generator, settings.models.gen_large)
        system, user = messages
        self.assertNotIn("source", system["content"].casefold())
        self.assertEqual(user, {"role": "user", "content": "Question: Who is Lucia?"})


class RunSampleTests(unittest.TestCase):
    def test_a_runs_repeat_goes_through_the_sample_cache(self) -> None:
        settings = settings_with_fake_keys()
        completion = Completion(text="Lucia.", usage=Usage(model="gpt-6.2-astra", input_tokens=10, output_tokens=5, cost_usd=0.001, latency_s=0.5, cached=True))
        with (
            patch("s1rag.pipeline.generate.complete_sampled", return_value=completion) as sampled,
            patch("s1rag.pipeline.generate.complete", side_effect=AssertionError("live call")),
        ):
            result = request_closed_book(settings, settings.models.gen_large, "Who is Lucia?", 2)
        self.assertIs(result, completion)
        _settings, _generator, prompt, fields, sample = sampled.call_args.args
        self.assertEqual((prompt.version, fields, sample), ("closed_book_v1", {"question": "Who is Lucia?"}, 2))


class BuildContextTests(unittest.TestCase):
    def test_numbers_sources_from_one_in_the_given_order(self) -> None:
        context = build_context([chunk("Lucia", section_path=("Lucia", "Biography")), chunk("Jason")])
        self.assertEqual(
            context,
            "[1] https://gta.wiki/w/Lucia\n"
            "Lucia › Biography\n"
            "text of Lucia\n"
            "\n"
            "[2] https://gta.wiki/w/Jason\n"
            "Page\n"
            "text of Jason",
        )

    def test_chunk_before_any_heading_has_no_section_line(self) -> None:
        context = build_context([chunk("Intro", section_path=())])
        self.assertEqual(context, "[1] https://gta.wiki/w/Intro\ntext of Intro")


if __name__ == "__main__":
    unittest.main()
