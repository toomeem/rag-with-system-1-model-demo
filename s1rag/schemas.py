"""Pydantic models shared across ingest, pipeline, and evals."""

from typing import Literal

from pydantic import BaseModel

Generator = Literal["small", "large"]


class RouteDecision(BaseModel):
    complexity: Literal["simple", "moderate", "complex"]
    task_type: Literal["lookup", "compare", "multi_step", "table", "other"]
    reason: str


class ChunkVerdict(BaseModel):
    action: Literal["ok", "merge_prev", "merge_next", "split", "clean", "drop"]
    split_after_sentence: list[int] = []
    reason: str


class RelevanceVerdict(BaseModel):
    relevant: bool
    reason: str


QuestionCategory = Literal["lookup", "multi_step", "table", "distractor_trap", "unanswerable"]


class DraftedQuestion(BaseModel):
    """gen_large's reply when it drafts one question from whole pages."""

    question: str
    reference_answer: str


class Question(BaseModel):
    id: str
    question: str
    reference_answer: str
    source_urls: list[str]
    category: QuestionCategory
    difficulty: Literal["easy", "hard"]
    spoiler: bool
    known_closed_book: bool = False


class JudgeVerdict(BaseModel):
    score: Literal["correct", "partial", "incorrect"]
    reason: str
