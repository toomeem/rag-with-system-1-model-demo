"""S1 relevance verdicts on the reranked chunks, from one decision call; enforces minimum keep count."""

from __future__ import annotations

from dataclasses import dataclass

from s1rag.config import Settings
from s1rag.llm.cache import decide_cached
from s1rag.llm.client import YES_PROBABILITY, Decision
from s1rag.pipeline.rerank import RerankedChunk
from s1rag.prompts import load_decision_prompt
from s1rag.schemas import RelevanceVerdict

PROMPT_VERSION = "filter_v2"
# The generator is never left with less context than this, however much S1 rejects.
MIN_KEPT = 3
# Below this many relevant chunks the pipeline answers "not covered" without the generator. At 2 it refused questions
# whose answer is in one chunk: the judge found exactly one relevant chunk for 30 of 150 questions on the build
# without ingestion S1, and the baseline answered 26 of those.
MIN_RELEVANT = 1


@dataclass(frozen=True)
class FilteredChunk:
    ranked: RerankedChunk
    verdict: RelevanceVerdict
    kept: bool


@dataclass(frozen=True)
class Filtering:
    """S1's verdict on each reranked chunk, in rank order, and what the call cost."""

    chunks: tuple[FilteredChunk, ...]
    model: str
    input_tokens: int
    output_tokens: int
    cost_usd: float
    latency_s: float
    # True when the verdicts were replayed from the cache.
    cached: bool

    @property
    def kept(self) -> list[RerankedChunk]:
        return [chunk.ranked for chunk in self.chunks if chunk.kept]

    @property
    def covered(self) -> bool:
        return sum(chunk.verdict.relevant for chunk in self.chunks) >= MIN_RELEVANT


def request_filter(settings: Settings, question: str, reranked: list[RerankedChunk]) -> Filtering:
    """Ask S1 about every chunk in one call: the numbered passages, and one yes/no question per passage."""
    if not reranked:
        return Filtering((), settings.models.s1.model, 0, 0, 0.0, 0.0, cached=False)
    prompt = load_decision_prompt(PROMPT_VERSION)
    (template,) = prompt.questions
    questions = [template.question(number=str(number)) for number in range(1, len(reranked) + 1)]
    from s1rag.pipeline.run import build_context

    # Numbered the same way as the generator's context, so passage [n] means the same chunk to both.
    fields = {"question": question, "passages": build_context([ranked.chunk for ranked in reranked])}
    decision = decide_cached(settings, settings.models.s1, prompt, fields, questions)
    probabilities = [decision.answers.predicates[str(asked["name"])] for asked in questions]
    return read_filtering(reranked, probabilities, decision)


def read_filtering(reranked: list[RerankedChunk], probabilities: list[float], decision: Decision) -> Filtering:
    kept = kept_flags(probabilities)
    return Filtering(
        chunks=tuple(
            FilteredChunk(ranked, relevance_verdict(probability), keep)
            for ranked, probability, keep in zip(reranked, probabilities, kept, strict=True)
        ),
        model=decision.model,
        input_tokens=decision.input_tokens,
        output_tokens=decision.output_tokens,
        cost_usd=decision.cost_usd,
        latency_s=decision.latency_s,
        cached=decision.cached,
    )


def relevance_verdict(probability: float) -> RelevanceVerdict:
    return RelevanceVerdict(relevant=probability >= YES_PROBABILITY, probability=probability)


def kept_flags(probabilities: list[float]) -> list[bool]:
    """Keep every relevant chunk, then the most probable others until MIN_KEPT are kept.

    A tie goes to the better-ranked chunk.
    """
    relevant = [relevance_verdict(probability).relevant for probability in probabilities]
    spare = max(MIN_KEPT - sum(relevant), 0)
    others = sorted((index for index, flag in enumerate(relevant) if not flag), key=lambda index: -probabilities[index])
    topped_up = set(others[:spare])
    return [flag or index in topped_up for index, flag in enumerate(relevant)]
