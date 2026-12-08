"""Oracle routing hook for study 2 (uses question metadata)."""

from __future__ import annotations

from s1rag.pipeline.route import Generator
from s1rag.schemas import Question


def oracle_route(question: Question) -> Generator:
    """Route by the reviewer's label, which the S1 router never sees."""
    return "large" if question.difficulty == "hard" else "small"
