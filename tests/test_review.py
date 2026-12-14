import tempfile
import unittest
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from rich.console import Console

from s1rag.evals import review
from s1rag.evals.gen_questions import QuestionDraft
from s1rag.evals.review import (
    accepted_question,
    append_rejected,
    open_quotas,
    pending_drafts,
    read_rejected,
    review_drafts_interactively,
)
from s1rag.jsonl import append_jsonl, read_models
from s1rag.schemas import Question
from tests.support import settings_with_fake_keys


def _draft(draft_id: str, category: str = "lookup") -> QuestionDraft:
    return QuestionDraft(
        id=draft_id,
        category=category,
        source_urls=[f"https://gta.wiki/w/{draft_id}"],
        question=f"Question {draft_id}?",
        reference_answer=f"Answer {draft_id}.",
        model="gpt-6.2-astra",
        prompt_version="draft_question_v1",
    )


def _accepted(draft_id: str, category: str = "lookup"):
    return accepted_question(_draft(draft_id, category), f"Answer {draft_id}.", "easy", False)


class OpenQuotasTests(unittest.TestCase):
    def test_room_left_is_the_quota_of_150_less_what_was_accepted(self) -> None:
        quotas = open_quotas([_accepted("a"), _accepted("b"), _accepted("c", "table")])
        self.assertEqual(
            quotas, {"lookup": 51, "multi_step": 38, "table": 21, "distractor_trap": 15, "unanswerable": 22}
        )


class PendingDraftsTests(unittest.TestCase):
    def test_decided_drafts_are_left_out_in_draft_order(self) -> None:
        drafts = [_draft("a"), _draft("b"), _draft("c"), _draft("d")]
        pending = pending_drafts(drafts, rejected={"b"}, accepted=[_accepted("c")])
        self.assertEqual([draft.id for draft in pending], ["a", "d"])

    def test_a_full_category_is_skipped(self) -> None:
        accepted = [_accepted(f"t{number}", "distractor_trap") for number in range(15)]
        pending = pending_drafts([_draft("x", "distractor_trap"), _draft("y")], set(), accepted)
        self.assertEqual([draft.id for draft in pending], ["y"])


class AcceptedQuestionTests(unittest.TestCase):
    def test_keeps_the_draft_id_sources_and_category_with_the_labels(self) -> None:
        question = accepted_question(_draft("q-1", "table"), "Fixed answer.", "hard", True)
        self.assertEqual(
            question.model_dump(),
            {
                "id": "q-1",
                "question": "Question q-1?",
                "reference_answer": "Fixed answer.",
                "source_urls": ["https://gta.wiki/w/q-1"],
                "category": "table",
                "difficulty": "hard",
                "spoiler": True,
                "known_closed_book": False,
            },
        )


class RejectedFileTests(unittest.TestCase):
    def test_rejections_round_trip(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "rejected.txt"
            self.assertEqual(read_rejected(path), set())
            append_rejected("q-1", path)
            append_rejected("q-2", path)
            self.assertEqual(read_rejected(path), {"q-1", "q-2"})


class ReviewLoopTests(unittest.TestCase):
    def test_each_decision_is_saved_and_quitting_stops(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for draft_id in ("a", "b", "c", "d"):
                append_jsonl(root / "drafts.jsonl", _draft(draft_id))
            settings = settings_with_fake_keys()
            settings.runs.questions = root / "questions.jsonl"
            answers = ["a", "easy", "r", "e", "Corrected.", "hard", "q"]
            with patch.object(review, "DRAFTS_PATH", root / "drafts.jsonl"), patch.object(
                    review, "REJECTED_PATH", root / "rejected.txt"
            ), patch.object(review.Prompt, "ask", side_effect=answers), patch.object(
                review.Confirm, "ask", side_effect=[False, True]
            ):
                accepted = review_drafts_interactively(settings, Console(file=StringIO()))
            questions = read_models(settings.runs.questions, Question)
            self.assertEqual(accepted, 2)
            self.assertEqual(read_rejected(root / "rejected.txt"), {"b"})
            self.assertEqual(
                [(q.id, q.reference_answer, q.difficulty, q.spoiler) for q in questions],
                [("a", "Answer a.", "easy", False), ("c", "Corrected.", "hard", True)],
            )


class ActionPromptTests(unittest.TestCase):
    def test_the_keys_in_brackets_are_printed(self) -> None:
        shown = []

        def read_input(console, prompt, password, stream=None) -> str:
            shown.append(prompt.plain)
            return "q"

        with patch.object(review.Prompt, "get_input", side_effect=read_input):
            action = review._ask_action_showing_pages(_draft("a"), Console(file=StringIO()))
        self.assertEqual(action, "quit")
        self.assertEqual(shown, ["[a]ccept [e]dit answer [r]eject [v]iew pages [q]uit [a/e/r/v/q]: "])


if __name__ == "__main__":
    unittest.main()
