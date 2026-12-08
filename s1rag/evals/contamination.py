"""Closed-book contamination check (study 0): which questions a generator answers without retrieval."""

from __future__ import annotations

from s1rag.experiments.runner import RunRecord
from s1rag.schemas import Question

CLOSED_BOOK_ARMS = ("closed_book_small", "closed_book_large")


def known_closed_book_ids(records: list[RunRecord]) -> set[str]:
    """Questions either generator got correct closed book in any repeat.

    Any one correct repeat counts, so the headline's unknown questions are ones neither model
    answered from memory even once.
    """
    return {
        record.question_id
        for record in records
        if record.arm in CLOSED_BOOK_ARMS and record.judgment.verdict.score == "correct"
    }


def mark_known_closed_book(questions: list[Question], known: set[str]) -> list[Question]:
    """Set known_closed_book from this check alone, so a rerun also clears a flag it no longer earns."""
    return [question.model_copy(update={"known_closed_book": question.id in known}) for question in questions]
