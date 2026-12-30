"""S1 router, and random routing for study 2."""

from __future__ import annotations

import hashlib

from s1rag.config import Settings
from s1rag.llm.cache import decide_cached
from s1rag.llm.client import Decision, DecisionAnswers
from s1rag.prompts import load_decision_prompt
from s1rag.schemas import Generator, RouteDecision

PROMPT_VERSION = "route_v2"


def request_route(settings: Settings, question: str) -> tuple[RouteDecision, Decision]:
    """Ask S1 how hard the question is. It sees the question and nothing retrieved."""
    prompt = load_decision_prompt(PROMPT_VERSION)
    questions = [template.question() for template in prompt.questions]
    decision = decide_cached(settings, settings.models.s1, prompt, {"question": question}, questions)
    return read_route_decision(decision.answers), decision


def read_route_decision(answers: DecisionAnswers) -> RouteDecision:
    """S1's picks for the two choice questions. A pick outside the options fails validation."""
    complexity, task_type = answers.choices["complexity"], answers.choices["task_type"]
    return RouteDecision.model_validate(
        {
            "complexity": complexity.choice,
            "complexity_probabilities": complexity.probabilities,
            "task_type": task_type.choice,
        }
    )


def generator_for(decision: RouteDecision) -> Generator:
    """Only a complex question goes to the large generator."""
    return "large" if decision.complexity == "complex" else "small"


def random_routes(questions: list[str], large_count: int, seed: int) -> list[Generator]:
    """Send exactly large_count of the questions to the large generator, in the order given.

    Questions are ranked by a hash of the seed and the question, and the first large_count go to large,
    so a rerun with the same seed and count routes each question the same way.
    """
    if not 0 <= large_count <= len(questions):
        raise ValueError(f"large_count {large_count} is outside 0..{len(questions)}")
    ranked = sorted(range(len(questions)), key=lambda index: (_draw(seed, questions[index]), index))
    to_large = set(ranked[:large_count])
    return ["large" if index in to_large else "small" for index in range(len(questions))]


def _draw(seed: int, question: str) -> bytes:
    return hashlib.blake2b(f"{seed}\n{question}".encode("utf-8"), digest_size=8).digest()
