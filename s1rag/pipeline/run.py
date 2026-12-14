"""answer(question, routed) -> Answer + Trace for one pipeline configuration."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import ExitStack, closing, contextmanager
from dataclasses import dataclass
from typing import Protocol, TypedDict, assert_never

import httpx
from openai import OpenAI
from qdrant_client import QdrantClient

from s1rag.config import ArmSettings, ModelSpec, Settings
from s1rag.ingest.chunk import SECTION_SEPARATOR
from s1rag.ingest.index import read_ingest_s1
from s1rag.ingest.qdrant_server import open_qdrant
from s1rag.llm.cache import embed_query_cached
from s1rag.llm.client import Completion
from s1rag.llm.embed import open_embedding_client
from s1rag.pipeline import route, s1_filter
from s1rag.pipeline.generate import (
    CLOSED_BOOK_PROMPT_VERSION,
    NOT_COVERED,
    PROMPT_VERSION,
    Answer,
    read_answer,
    request_closed_book,
    request_generation,
)
from s1rag.pipeline.rerank import RerankedChunk, request_rerank
from s1rag.pipeline.retrieve import RetrievedChunk, retrieve_chunks
from s1rag.pipeline.route import AssignedRoute, FixedRoute, RoutedArm, Routing, S1Route, generator_for, request_route
from s1rag.pipeline.s1_filter import Filtering, request_filter
from s1rag.pipeline.trace import (
    ContextStep,
    FilterStep,
    GenerateStep,
    RerankStep,
    RetrievedRecord,
    AssignedRouteStep,
    RetrieveStep,
    S1RouteStep,
    SourceRecord,
    Trace,
    TraceStep,
    VerdictRecord,
    timed,
)
from s1rag.schemas import Generator


def build_context(chunks: list[RetrievedChunk]) -> str:
    """Number the chunks from 1 in the order given. The generator cites these numbers."""
    return "\n\n".join(f"[{number}] {passage(chunk)}" for number, chunk in enumerate(chunks, start=1))


def passage(chunk: RetrievedChunk) -> str:
    """The chunk as a model reads it: url, section, then text."""
    # The url and section name the game and page, which the chunk text alone often does not.
    lines = [chunk.url, SECTION_SEPARATOR.join(chunk.section_path), chunk.text]
    return "\n".join(line for line in lines if line)


@dataclass(frozen=True)
class QueryClients:
    qdrant: QdrantClient
    embedder: OpenAI
    reranker: httpx.Client | None = None


@contextmanager
def open_query_clients(settings: Settings) -> Iterator[QueryClients]:
    with ExitStack() as stack:
        qdrant = stack.enter_context(closing(open_qdrant(settings)))
        embedder = stack.enter_context(closing(open_embedding_client(settings)))
        reranker = stack.enter_context(httpx.Client())
        yield QueryClients(qdrant=qdrant, embedder=embedder, reranker=reranker)


def answer(
        question: str,
        routed: RoutedArm,
        settings: Settings,
        clients: QueryClients | None,
) -> tuple[Answer, Trace]:
    """Run one live question through the arm's pipeline. Only the generator is called afresh every time.

    Build routed with config_arm, or with assigned_arm for a random or oracle arm.
    clients may be None only for a closed-book arm, which reads no index.
    """
    generator, route_steps = request_route_steps(question, settings, routed.routing)
    return answer_with_route(question, routed, settings, clients, generator, route_steps, sample=None)


def request_route_steps(question: str, settings: Settings, routing: Routing) -> tuple[Generator, list[TraceStep]]:
    """The generator, and a route step when the arm does not always use the same one. S1 routing calls S1."""
    match routing:
        case FixedRoute(generator):
            return generator, []
        case AssignedRoute(generator, by):
            return generator, [AssignedRouteStep(routing=by, generator=generator, latency_s=0.0)]
        case S1Route():
            step = _s1_route_step(question, settings)
            return step.generator, [step]
        case _:
            assert_never(routing)


def answer_with_route(
        question: str,
        routed: RoutedArm,
        settings: Settings,
        clients: QueryClients | None,
        generator_name: Generator,
        route_steps: list[TraceStep],
        sample: int | None,
) -> tuple[Answer, Trace]:
    """answer, for a route already taken by request_route_steps. Calls the paid APIs.

    sample is the run's repeat number, which caches the generator's reply; None asks the generator afresh.
    """
    arm = routed.arm
    generator = {"small": settings.models.gen_small, "large": settings.models.gen_large}[generator_name]
    if arm.rag is False:
        result, generate_step = _closed_book_step(question, settings, generator, sample)
        steps, ingest_s1 = [*route_steps, generate_step], None
    elif clients is None:
        raise ValueError(f"arm {arm.name} reads the index, so it needs query clients")
    else:
        result, rag_steps = _answer_from_index(question, arm, settings, clients, generator, sample)
        steps, ingest_s1 = [*route_steps, *rag_steps], read_ingest_s1(clients.qdrant)
    return result, Trace(question=question, arm=routed.name, ingest_s1=ingest_s1, steps=steps)


def _answer_from_index(
        question: str,
        arm: ArmSettings,
        settings: Settings,
        clients: QueryClients,
        generator: ModelSpec,
        sample: int | None,
) -> tuple[Answer, list[TraceStep]]:
    candidates, retrieve_step = _retrieve_step(question, settings, clients)
    sources, rerank_step = _rerank_step(question, settings, candidates, clients.reranker)
    steps: list[TraceStep] = [retrieve_step, rerank_step]
    if arm.filter:
        filtering, filter_step = _filter_step(question, settings, sources)
        steps.append(filter_step)
        sources = filtering.kept
        if not filtering.covered:
            # S1 found too little to answer from, so the generator is not asked.
            return read_answer(NOT_COVERED, sources), steps
    context, context_step = _context_step(sources)
    result, generate_step = _generate_step(question, settings, generator, context, sources, sample)
    return result, [*steps, context_step, generate_step]


class _CallStats(Protocol):
    model: str
    input_tokens: int
    output_tokens: int
    cost_usd: float
    latency_s: float
    cached: bool


class _StepStats(TypedDict):
    model: str
    cached: bool
    input_tokens: int
    output_tokens: int
    cost_usd: float
    latency_s: float


def _call_stats(call: _CallStats) -> _StepStats:
    return {
        "model": call.model,
        "cached": call.cached,
        "input_tokens": call.input_tokens,
        "output_tokens": call.output_tokens,
        "cost_usd": call.cost_usd,
        "latency_s": call.latency_s,
    }


def _s1_route_step(question: str, settings: Settings) -> S1RouteStep:
    route_decision, call = request_route(settings, question)
    return S1RouteStep(
        generator=generator_for(route_decision),
        decision=route_decision,
        prompt_version=route.PROMPT_VERSION,
        **_call_stats(call),
    )


def _retrieve_step(
        question: str,
        settings: Settings,
        clients: QueryClients,
) -> tuple[list[RetrievedChunk], RetrieveStep]:
    embedding = embed_query_cached(settings, clients.embedder, question)
    candidates, search_s = timed(lambda: retrieve_chunks(clients.qdrant, settings, question, embedding.vector))
    step = RetrieveStep(
        dense_k=settings.retrieval.dense_k,
        sparse_k=settings.retrieval.sparse_k,
        chunks=[RetrievedRecord(id=chunk.id, url=chunk.url, score=chunk.score) for chunk in candidates],
        model=embedding.usage.model,
        cached=embedding.cached,
        input_tokens=embedding.usage.tokens,
        cost_usd=embedding.usage.cost_usd,
        # The embedding's latency is the first call's, so a cached embedding does not make the step look faster.
        latency_s=embedding.latency_s + search_s,
    )
    return candidates, step


def _rerank_step(
        question: str,
        settings: Settings,
        candidates: list[RetrievedChunk],
        reranker: httpx.Client | None,
) -> tuple[list[RerankedChunk], RerankStep]:
    reranking = request_rerank(settings, question, candidates, client=reranker)
    step = RerankStep(
        candidate_ids=[chunk.id for chunk in candidates],
        keep=settings.reranker.keep,
        chunks=[_source_record(ranked) for ranked in reranking.chunks],
        model=reranking.model,
        cached=reranking.cached,
        input_tokens=reranking.tokens,
        cost_usd=reranking.cost_usd,
        # From the call, not a wall clock, so a cached reranking reports the latency it first took.
        latency_s=reranking.latency_s,
    )
    return reranking.chunks, step


def _source_record(ranked: RerankedChunk) -> SourceRecord:
    chunk = ranked.chunk
    return SourceRecord(
        id=chunk.id,
        url=chunk.url,
        section_path=list(chunk.section_path),
        source_role=chunk.source_role,
        relevance=ranked.relevance,
    )


def _filter_step(
        question: str,
        settings: Settings,
        reranked: list[RerankedChunk],
) -> tuple[Filtering, FilterStep]:
    filtering = request_filter(settings, question, reranked)
    step = FilterStep(
        prompt_version=s1_filter.PROMPT_VERSION,
        covered=filtering.covered,
        chunks=[
            VerdictRecord(
                **_source_record(chunk.ranked).model_dump(),
                relevant=chunk.verdict.relevant,
                probability=chunk.verdict.probability,
                kept=chunk.kept,
            )
            for chunk in filtering.chunks
        ],
        # From the call, not a wall clock, so cached verdicts report the latency they first took.
        **_call_stats(filtering),
    )
    return filtering, step


def _context_step(sources: list[RerankedChunk]) -> tuple[str, ContextStep]:
    chunks = [ranked.chunk for ranked in sources]
    context, latency_s = timed(lambda: build_context(chunks))
    step = ContextStep(chunk_ids=[chunk.id for chunk in chunks], context=context, latency_s=latency_s)
    return context, step


def _generate_step(
        question: str,
        settings: Settings,
        generator: ModelSpec,
        context: str,
        sources: list[RerankedChunk],
        sample: int | None,
) -> tuple[Answer, GenerateStep]:
    completion = request_generation(settings, generator, question, context, sample)
    result = read_answer(completion.text, sources)
    return result, _generation_record(PROMPT_VERSION, result, completion)


def _closed_book_step(
        question: str,
        settings: Settings,
        generator: ModelSpec,
        sample: int | None,
) -> tuple[Answer, GenerateStep]:
    completion = request_closed_book(settings, generator, question, sample)
    # With no sources there is nothing to cite and no agreed "not covered" sentence to look for.
    result = Answer(text=completion.text, not_covered=False, citations=(), sources=())
    return result, _generation_record(CLOSED_BOOK_PROMPT_VERSION, result, completion)


def _generation_record(prompt_version: str, result: Answer, completion: Completion) -> GenerateStep:
    return GenerateStep(
        prompt_version=prompt_version,
        answer=result.text,
        citations=list(result.citations),
        not_covered=result.not_covered,
        **_call_stats(completion),
    )
