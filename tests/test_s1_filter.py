import unittest
from unittest.mock import patch

from s1rag.llm.client import Completion
from s1rag.pipeline.s1_filter import kept_flags, read_filtering, request_filter
from s1rag.schemas import RelevanceVerdict
from tests.support import reranked, settings_with_fake_keys

_QUESTION = "How many stars does the wanted level go up to?"


def _reply(
        relevant: bool, reason: str = "Because.", latency_s: float = 0.4, cached: bool = False
) -> tuple[RelevanceVerdict, Completion]:
    completion = Completion("{}", "gpt-6-luna", 500, 20, 0.00006, latency_s, cached)
    return RelevanceVerdict(relevant=relevant, reason=reason), completion


class KeptFlagsTests(unittest.TestCase):
    def test_three_or_more_relevant_chunks_are_the_only_ones_kept(self) -> None:
        relevant = [True, False, True, True, False, True]
        self.assertEqual(kept_flags(relevant), relevant)

    def test_best_ranked_others_fill_up_to_three(self) -> None:
        self.assertEqual(kept_flags([False, True, False, False, True]), [True, True, False, False, True])
        self.assertEqual(kept_flags([False, False, False, False]), [True, True, True, False])

    def test_fewer_than_three_chunks_are_all_kept(self) -> None:
        self.assertEqual(kept_flags([False, True]), [True, True])
        self.assertEqual(kept_flags([]), [])


class ReadFilteringTests(unittest.TestCase):
    def test_verdicts_stay_in_rank_order_with_summed_cost(self) -> None:
        sources = reranked("a", "b", "c", "d")
        replies = [_reply(True, "On topic."), _reply(False, "About GTA V."), _reply(False), _reply(True)]
        filtering = read_filtering(sources, replies, "gpt-6-luna")
        self.assertEqual([chunk.ranked for chunk in filtering.chunks], sources)
        self.assertEqual([chunk.relevant for chunk in filtering.chunks], [True, False, False, True])
        self.assertEqual([chunk.kept for chunk in filtering.chunks], [True, True, False, True])
        self.assertEqual(filtering.chunks[1].reason, "About GTA V.")
        self.assertEqual([ranked.chunk.id for ranked in filtering.kept], ["a", "b", "d"])
        self.assertEqual((filtering.input_tokens, filtering.output_tokens), (2000, 80))
        self.assertAlmostEqual(filtering.cost_usd, 0.00024)
        self.assertEqual(filtering.model, "gpt-6-luna")

    def test_the_batch_takes_as_long_as_its_slowest_call_and_marks_cached_verdicts(self) -> None:
        replies = [_reply(True, latency_s=0.4), _reply(True, latency_s=1.1, cached=True), _reply(False, latency_s=0.7)]
        filtering = read_filtering(reranked("a", "b", "c"), replies, "gpt-6-luna")
        self.assertEqual(filtering.latency_s, 1.1)
        self.assertEqual([chunk.cached for chunk in filtering.chunks], [False, True, False])

    def test_two_relevant_chunks_are_enough_to_answer_from(self) -> None:
        filtering = read_filtering(reranked("a", "b", "c"), [_reply(True), _reply(False), _reply(True)], "gpt-6-luna")
        self.assertTrue(filtering.covered)

    def test_one_relevant_chunk_means_not_covered(self) -> None:
        filtering = read_filtering(reranked("a", "b", "c"), [_reply(False), _reply(True), _reply(False)], "gpt-6-luna")
        self.assertFalse(filtering.covered)
        self.assertEqual(len(filtering.kept), 3)


class RequestFilterTests(unittest.TestCase):
    def test_each_chunk_gets_its_own_s1_call_with_its_passage(self) -> None:
        settings = settings_with_fake_keys()
        sources = reranked("Wanted_Level_in_GTA_VI", "Wanted_Level_in_GTA_V", "Lucia")

        def fake(called_settings, spec, prompt, fields, schema):
            return _reply("GTA_VI" in fields["passage"])

        with patch("s1rag.pipeline.s1_filter.complete_structured_cached", side_effect=fake) as cached:
            filtering = request_filter(settings, _QUESTION, sources)
        self.assertEqual([chunk.relevant for chunk in filtering.chunks], [True, False, False])
        self.assertEqual(cached.call_count, 3)
        users = sorted(call.args[2].messages(**call.args[3])[1]["content"] for call in cached.call_args_list)
        self.assertEqual(
            users[0],
            f"Question: {_QUESTION}\n\nPassage:\nhttps://gta.wiki/w/Lucia\nPage\ntext of Lucia",
        )
        for call in cached.call_args_list:
            self.assertEqual(call.args[1], settings.models.s1)
            self.assertEqual(call.args[2].version, "filter_v1")
            self.assertIs(call.args[4], RelevanceVerdict)
            system = call.args[2].messages(**call.args[3])[0]["content"]
            self.assertIn("about Grand Theft Auto VI unless it names another game", system)

    def test_no_chunks_means_no_calls_and_not_covered(self) -> None:
        settings = settings_with_fake_keys()
        with patch("s1rag.pipeline.s1_filter.complete_structured_cached") as cached:
            filtering = request_filter(settings, _QUESTION, [])
        cached.assert_not_called()
        self.assertEqual(filtering.kept, [])
        self.assertFalse(filtering.covered)
        self.assertEqual(filtering.latency_s, 0.0)


if __name__ == "__main__":
    unittest.main()
