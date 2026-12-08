import unittest
from unittest.mock import patch

from s1rag.llm.client import Decision, DecisionAnswers
from s1rag.pipeline.s1_filter import kept_flags, read_filtering, request_filter
from s1rag.schemas import RelevanceVerdict
from tests.support import reranked, settings_with_fake_keys

_QUESTION = "How many stars does the wanted level go up to?"


def _decision(cached: bool = False) -> Decision:
    return Decision(DecisionAnswers(), "nace-ai/drex-max", 900, 0, 0.00003, 0.3, cached)


class KeptFlagsTests(unittest.TestCase):
    def test_three_or_more_relevant_chunks_are_the_only_ones_kept(self) -> None:
        probabilities = [0.9, 0.2, 0.5, 0.7, 0.1, 0.6]
        self.assertEqual(kept_flags(probabilities), [True, False, True, True, False, True])

    def test_the_most_probable_others_fill_up_to_three(self) -> None:
        self.assertEqual(kept_flags([0.1, 0.9, 0.4, 0.2, 0.8]), [False, True, True, False, True])
        self.assertEqual(kept_flags([0.3, 0.1, 0.4, 0.2]), [True, False, True, True])

    def test_a_tie_goes_to_the_better_ranked_chunk(self) -> None:
        self.assertEqual(kept_flags([0.9, 0.2, 0.2, 0.2]), [True, True, True, False])

    def test_fewer_than_three_chunks_are_all_kept(self) -> None:
        self.assertEqual(kept_flags([0.1, 0.9]), [True, True])
        self.assertEqual(kept_flags([]), [])


class ReadFilteringTests(unittest.TestCase):
    def test_verdicts_stay_in_rank_order_with_the_calls_cost(self) -> None:
        sources = reranked("a", "b", "c", "d")
        filtering = read_filtering(sources, [0.9, 0.3, 0.1, 0.5], _decision())
        self.assertEqual([chunk.ranked for chunk in filtering.chunks], sources)
        self.assertEqual(
            [chunk.verdict for chunk in filtering.chunks],
            [
                RelevanceVerdict(relevant=True, probability=0.9),
                RelevanceVerdict(relevant=False, probability=0.3),
                RelevanceVerdict(relevant=False, probability=0.1),
                RelevanceVerdict(relevant=True, probability=0.5),
            ],
        )
        self.assertEqual([ranked.chunk.id for ranked in filtering.kept], ["a", "b", "d"])
        self.assertEqual((filtering.input_tokens, filtering.output_tokens), (900, 0))
        self.assertEqual((filtering.cost_usd, filtering.latency_s, filtering.cached), (0.00003, 0.3, False))
        self.assertEqual(filtering.model, "nace-ai/drex-max")

    def test_a_cached_call_marks_the_filtering_cached(self) -> None:
        self.assertTrue(read_filtering(reranked("a"), [0.9], _decision(cached=True)).cached)

    def test_two_relevant_chunks_are_enough_to_answer_from(self) -> None:
        self.assertTrue(read_filtering(reranked("a", "b", "c"), [0.9, 0.2, 0.6], _decision()).covered)

    def test_one_relevant_chunk_is_enough_to_answer_from(self) -> None:
        filtering = read_filtering(reranked("a", "b", "c"), [0.2, 0.9, 0.49], _decision())
        self.assertTrue(filtering.covered)
        self.assertEqual(len(filtering.kept), 3)

    def test_no_relevant_chunk_means_not_covered(self) -> None:
        filtering = read_filtering(reranked("a", "b", "c"), [0.2, 0.4, 0.49], _decision())
        self.assertFalse(filtering.covered)
        self.assertEqual(len(filtering.kept), 3)


class RequestFilterTests(unittest.TestCase):
    def test_one_s1_call_asks_about_every_numbered_passage(self) -> None:
        settings = settings_with_fake_keys()
        sources = reranked("Wanted_Level_in_GTA_VI", "Wanted_Level_in_GTA_V", "Lucia")
        answers = DecisionAnswers(predicates={"passage_1": 0.9, "passage_2": 0.1, "passage_3": 0.3})
        decision = Decision(answers, "nace-ai/drex-max", 900, 0, 0.00003, 0.3)
        with patch("s1rag.pipeline.s1_filter.decide_cached", return_value=decision) as cached:
            filtering = request_filter(settings, _QUESTION, sources)
        self.assertEqual([chunk.verdict.probability for chunk in filtering.chunks], [0.9, 0.1, 0.3])
        cached.assert_called_once()
        _settings, spec, prompt, fields, questions = cached.call_args.args
        self.assertEqual(spec, settings.models.s1)
        self.assertEqual(prompt.version, "filter_v2")
        self.assertEqual([question["name"] for question in questions], ["passage_1", "passage_2", "passage_3"])
        self.assertEqual(questions[1]["instructions"], "Should passage [2] be given to the writer?")
        text = prompt.input_text(**fields)
        self.assertIn("about Grand Theft Auto VI unless it names another game", text)
        self.assertIn(f"Question: {_QUESTION}", text)
        self.assertIn("[3] https://gta.wiki/w/Lucia\nPage\ntext of Lucia", text)

    def test_no_chunks_means_no_call_and_not_covered(self) -> None:
        settings = settings_with_fake_keys()
        with patch("s1rag.pipeline.s1_filter.decide_cached") as cached:
            filtering = request_filter(settings, _QUESTION, [])
        cached.assert_not_called()
        self.assertEqual(filtering.kept, [])
        self.assertFalse(filtering.covered)
        self.assertEqual(filtering.latency_s, 0.0)


if __name__ == "__main__":
    unittest.main()
