import unittest
from unittest.mock import patch

from s1rag.ingest import enrich
from s1rag.ingest.chunk import Chunk
from s1rag.ingest.enrich import (
    MAX_CALL_TOKENS,
    chunk_header,
    label_batches,
    numbered_passages,
    page_title,
    request_enriched_chunks,
)
from s1rag.llm.client import Choice, Decision, DecisionAnswers, MAX_DECISION_QUESTIONS, Usage
from tests.support import settings_with_fake_keys

URL = "https://gta.wiki/w/Sultan_RS"


def _chunk(name: str, text: str = "A sports car.", section_path: tuple[str, ...] = ("Sultan RS", "Design")) -> Chunk:
    return Chunk(name, text, f"{URL}#Design", section_path, 0, None, None, "primary")


class HeaderTests(unittest.TestCase):
    def test_the_header_is_the_game_then_the_section_path(self) -> None:
        self.assertEqual(chunk_header("gta_vi", _chunk("a")), "GTA VI › Sultan RS › Design")
        self.assertEqual(chunk_header("gta_vice_city", _chunk("a")), "GTA: Vice City › Sultan RS › Design")
        self.assertEqual(chunk_header("other_gta", _chunk("a")), "Another GTA game › Sultan RS › Design")

    def test_a_chunk_about_no_game_gets_no_game_in_its_header(self) -> None:
        self.assertEqual(chunk_header("none", _chunk("a")), "Sultan RS › Design")

    def test_text_above_the_first_heading_takes_the_pages_title_from_its_address(self) -> None:
        self.assertEqual(chunk_header("gta_vi", _chunk("a", section_path=())), "GTA VI › Sultan RS")
        self.assertEqual(page_title("https://gta.wiki/w/Brucie%27s_Races#Locations"), "Brucie's Races")


class BatchTests(unittest.TestCase):
    def test_a_page_goes_in_one_call_until_it_has_more_chunks_than_a_call_has_questions(self) -> None:
        chunks = [_chunk(str(number)) for number in range(MAX_DECISION_QUESTIONS + 1)]
        self.assertEqual([len(batch) for batch in label_batches(chunks)], [MAX_DECISION_QUESTIONS, 1])
        self.assertEqual(label_batches([]), [])

    def test_a_call_holds_no_more_than_its_token_limit_and_keeps_page_order(self) -> None:
        long = "word " * (MAX_CALL_TOKENS // 2 - 10)
        batches = label_batches([_chunk("a", long), _chunk("b", long), _chunk("c", long)])
        self.assertEqual([[chunk.id for chunk in batch] for batch in batches], [["a", "b"], ["c"]])


class RequestTests(unittest.TestCase):
    def test_one_call_labels_every_chunk_and_the_label_becomes_the_header(self) -> None:
        chunks = [_chunk("a"), _chunk("b", "A real-life racing driver.", ("Sultan RS", "Trivia"))]
        answers = DecisionAnswers(
            choices={
                "game_1": Choice(choice="gta_vi", probabilities={"gta_vi": 0.9, "other_gta": 0.1}),
                "game_2": Choice(choice="none", probabilities={"none": 0.6, "gta_vi": 0.4}),
            }
        )
        decision = Decision(answers=answers, usage=Usage(model="nace-ai/drex-max", input_tokens=300, output_tokens=0, cost_usd=0.00002, latency_s=0.3))
        with patch.object(enrich, "decide_cached", return_value=decision) as decide:
            enriched, decisions = request_enriched_chunks(settings_with_fake_keys(), chunks)
        _settings, _spec, prompt, fields, questions = decide.call_args.args
        self.assertEqual(prompt.version, "enrich_v1")
        self.assertEqual(fields, {"url": URL, "passages": numbered_passages(chunks)})
        self.assertEqual([question["name"] for question in questions], ["game_1", "game_2"])
        self.assertEqual([choice["value"] for choice in questions[0]["choices"]], list(enrich.GAME_NAMES))
        self.assertEqual([chunk.header for chunk in enriched], ["GTA VI › Sultan RS › Design", "Sultan RS › Trivia"])
        self.assertEqual([chunk.text for chunk in enriched], [chunk.text for chunk in chunks])
        self.assertEqual(decisions, [decision])

    def test_passages_are_numbered_under_their_sections(self) -> None:
        passages = numbered_passages([_chunk("a"), _chunk("b", "Intro.", ())])
        self.assertEqual(passages, "[1] Sultan RS › Design\nA sports car.\n\n[2] Intro.")

    def test_a_page_with_no_chunks_left_calls_nothing(self) -> None:
        with patch.object(enrich, "decide_cached") as decide:
            self.assertEqual(request_enriched_chunks(settings_with_fake_keys(), []), ([], []))
        decide.assert_not_called()


if __name__ == "__main__":
    unittest.main()
