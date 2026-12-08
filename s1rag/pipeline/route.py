"""S1 router and fixed/random/oracle routing hooks."""

from __future__ import annotations

import hashlib
from typing import Literal

from s1rag.config import Settings
from s1rag.llm.cache import complete_structured_cached
from s1rag.llm.client import Completion
from s1rag.prompts import load_prompt
from s1rag.schemas import RouteDecision

PROMPT_VERSION = "route_v1"

Generator = Literal["small", "large"]


def request_route(settings: Settings, question: str) -> tuple[RouteDecision, Completion]:
    """Ask S1 how hard the question is. It sees the question and nothing retrieved."""
    prompt = load_prompt(PROMPT_VERSION)
    messages = prompt.messages(question=question)
    return complete_structured_cached(settings, settings.models.s1, PROMPT_VERSION, messages, RouteDecision)


def generator_for(decision: RouteDecision) -> Generator:
    """Only a complex question goes to the large generator."""
    return "large" if decision.complexity == "complex" else "small"


def random_route(question: str, large_share: float, seed: int) -> Generator:
    """Send about large_share of questions to the large generator.

    The draw is a hash of the seed and the question, so a rerun routes each question the same way.
    """
    digest = hashlib.blake2b(f"{seed}\n{question}".encode("utf-8"), digest_size=8).digest()
    return "large" if int.from_bytes(digest, "big") / 2**64 < large_share else "small"
