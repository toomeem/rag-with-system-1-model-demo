"""Parallel S1 RelevanceVerdict per chunk; enforces minimum keep count."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

from s1rag.config import Settings
from s1rag.llm.cache import complete_structured_cached
from s1rag.llm.client import Completion
from s1rag.pipeline.context import passage
from s1rag.pipeline.rerank import RerankedChunk
from s1rag.prompts import load_prompt
from s1rag.schemas import RelevanceVerdict

PROMPT_VERSION = "filter_v1"
# The generator is never left with less context than this, however much S1 rejects.
MIN_KEPT = 3
# Below this many relevant chunks the pipeline answers "not covered" without the generator.
MIN_RELEVANT = 2


@dataclass(frozen=True)
class FilteredChunk:
    ranked: RerankedChunk
    relevant: bool
    reason: str
    kept: bool
    # True when the verdict was replayed from the cache.
    cached: bool


@dataclass(frozen=True)
class Filtering:
    """S1's verdict on each reranked chunk, in rank order, and what the calls cost together."""

    chunks: tuple[FilteredChunk, ...]
    model: str
    input_tokens: int
    output_tokens: int
    cost_usd: float
    # The calls run side by side, so the batch takes as long as its slowest call.
    latency_s: float

    @property
    def kept(self) -> list[RerankedChunk]:
        return [chunk.ranked for chunk in self.chunks if chunk.kept]

    @property
    def covered(self) -> bool:
        return sum(chunk.relevant for chunk in self.chunks) >= MIN_RELEVANT


def request_filter(settings: Settings, question: str, reranked: list[RerankedChunk]) -> Filtering:
    """Ask S1 about every chunk at once, one call per chunk."""
    prompt = load_prompt(PROMPT_VERSION)

    def request_verdict(ranked: RerankedChunk) -> tuple[RelevanceVerdict, Completion]:
        fields = {"question": question, "passage": passage(ranked.chunk)}
        return complete_structured_cached(settings, settings.models.s1, prompt, fields, RelevanceVerdict)

    with ThreadPoolExecutor(max_workers=max(len(reranked), 1)) as pool:
        replies = list(pool.map(request_verdict, reranked))
    return read_filtering(reranked, replies, settings.models.s1.model)


def read_filtering(
    reranked: list[RerankedChunk],
    replies: list[tuple[RelevanceVerdict, Completion]],
    model: str,
) -> Filtering:
    verdicts = [verdict for verdict, _completion in replies]
    completions = [completion for _verdict, completion in replies]
    kept = kept_flags([verdict.relevant for verdict in verdicts])
    return Filtering(
        chunks=tuple(
            FilteredChunk(ranked, verdict.relevant, verdict.reason, keep, completion.cached)
            for ranked, verdict, completion, keep in zip(reranked, verdicts, completions, kept, strict=True)
        ),
        model=model,
        input_tokens=sum(completion.input_tokens for completion in completions),
        output_tokens=sum(completion.output_tokens for completion in completions),
        cost_usd=sum(completion.cost_usd for completion in completions),
        latency_s=max((completion.latency_s for completion in completions), default=0.0),
    )


def kept_flags(relevant: list[bool]) -> list[bool]:
    """Keep every relevant chunk, then the best-ranked others until MIN_KEPT are kept."""
    spare = MIN_KEPT - sum(relevant)
    kept: list[bool] = []
    for flag in relevant:
        kept.append(flag or spare > 0)
        if not flag:
            spare -= 1
    return kept
