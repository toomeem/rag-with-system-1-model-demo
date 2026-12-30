"""What each pipeline step saw, produced and cost. Traces feed the metrics and the live demo."""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Annotated, Literal, TypeVar

from pydantic import BaseModel, Field

from s1rag.schemas import Generator, RouteDecision

_T = TypeVar("_T")
_Step = TypeVar("_Step", bound="StepBase")


class StepBase(BaseModel):
    """Fields every step has. Each step model adds what that step saw and produced."""

    # None when the step calls no model.
    model: str | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    # A cached call reports the cost and latency of the first call, so totals do not depend on run order.
    cost_usd: float = 0.0
    latency_s: float


class RetrievedRecord(BaseModel):
    id: str
    url: str
    score: float


class SourceRecord(BaseModel):
    id: str
    url: str
    section_path: list[str]
    source_role: str | None
    relevance: float


class VerdictRecord(SourceRecord):
    relevant: bool
    # S1's probability that the chunk should be given to the generator.
    probability: float
    kept: bool


class S1RouteStep(StepBase):
    name: Literal["route"] = "route"
    routing: Literal["s1"] = "s1"
    generator: Generator
    decision: RouteDecision
    prompt_version: str
    cached: bool


class AssignedRouteStep(StepBase):
    """A route the runner picked. No model was called."""

    name: Literal["route"] = "route"
    routing: Literal["random", "oracle"]
    generator: Generator


RouteStep = Annotated[S1RouteStep | AssignedRouteStep, Field(discriminator="routing")]


class RetrieveStep(StepBase):
    name: Literal["retrieve"] = "retrieve"
    dense_k: int
    sparse_k: int
    chunks: list[RetrievedRecord]
    # Whether the question's embedding was replayed from the cache.
    cached: bool


class RerankStep(StepBase):
    name: Literal["rerank"] = "rerank"
    candidate_ids: list[str]
    keep: int
    chunks: list[SourceRecord]
    cached: bool


class FilterStep(StepBase):
    name: Literal["filter"] = "filter"
    prompt_version: str
    covered: bool
    chunks: list[VerdictRecord]
    # One S1 call judges every chunk, so the verdicts are cached together or not at all.
    cached: bool


class ContextStep(StepBase):
    name: Literal["context"] = "context"
    chunk_ids: list[str]
    context: str


class GenerateStep(StepBase):
    name: Literal["generate"] = "generate"
    prompt_version: str
    answer: str
    citations: list[int]
    not_covered: bool
    # A live question is never cached; a run's repeat is when the same messages were sent for that repeat before.
    cached: bool


TraceStep = Annotated[
    RouteStep | RetrieveStep | RerankStep | FilterStep | ContextStep | GenerateStep,
    Field(discriminator="name"),
]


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

    def step(self, kind: type[_Step]) -> _Step | None:
        """The trace's step of this kind, or None when the arm skipped it."""
        return next((step for step in self.steps if isinstance(step, kind)), None)


def timed(call: Callable[[], _T]) -> tuple[_T, float]:
    """Run the call and return its result with the seconds it took."""
    started = time.perf_counter()
    result = call()
    return result, time.perf_counter() - started
