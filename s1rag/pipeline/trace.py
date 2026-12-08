"""What each pipeline step saw, produced and cost. Traces feed the report and the live demo."""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any, TypeVar

from pydantic import BaseModel

_T = TypeVar("_T")


class TraceStep(BaseModel):
    name: str
    # None when the step calls no model.
    model: str | None = None
    inputs: dict[str, Any]
    outputs: dict[str, Any]
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    latency_s: float


class Trace(BaseModel):
    question: str
    arm: str
    # The index build the question ran on. None for a closed-book arm, which reads no index.
    ingest_s1: bool | None
    steps: list[TraceStep]

    @property
    def cost_usd(self) -> float:
        return sum(step.cost_usd for step in self.steps)

    @property
    def latency_s(self) -> float:
        return sum(step.latency_s for step in self.steps)


def timed(call: Callable[[], _T]) -> tuple[_T, float]:
    """Run the call and return its result with the seconds it took."""
    started = time.perf_counter()
    result = call()
    return result, time.perf_counter() - started
