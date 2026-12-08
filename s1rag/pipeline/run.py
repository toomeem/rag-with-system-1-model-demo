"""answer(question, arm) -> Answer + Trace for one pipeline configuration."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass

from openai import OpenAI
from qdrant_client import QdrantClient

from s1rag.config import ArmSettings, ModelSpec, Settings
from s1rag.ingest.index import read_ingest_s1
from s1rag.ingest.qdrant_server import open_qdrant
from s1rag.llm.client import Completion
from s1rag.llm.embed import open_embedding_client
from s1rag.pipeline import route, s1_filter
from s1rag.pipeline.context import build_context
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
from s1rag.pipeline.route import Generator, generator_for, request_route
from s1rag.pipeline.s1_filter import Filtering, request_filter
from s1rag.pipeline.trace import Trace, TraceStep, timed


@dataclass(frozen=True)
class QueryClients:
    qdrant: QdrantClient
    embedder: OpenAI


@contextmanager
def open_query_clients(settings: Settings) -> Iterator[QueryClients]:
    qdrant = open_qdrant(settings)
    try:
        yield QueryClients(qdrant=qdrant, embedder=open_embedding_client(settings))
    finally:
        qdrant.close()


def answer(
    question: str,
    arm_name: str,
    settings: Settings,
    clients: QueryClients,
    *,
    route_to: Generator | None = None,
) -> tuple[Answer, Trace]:
    """Run one question through the arm's pipeline, calling the paid APIs each time.

    route_to names the generator for an arm that routes by random or oracle. The caller
    decides those, because they depend on other runs and on the question's labels.
    """
    arm = settings.arms[arm_name]
    generator, route_steps = _route_step(question, arm_name, arm, settings, route_to)
    if arm.rag is False:
        result, generate_step = _closed_book_step(question, settings, generator)
        steps, ingest_s1 = [*route_steps, generate_step], None
    else:
        result, rag_steps = _answer_from_index(question, arm, settings, clients, generator)
        steps, ingest_s1 = [*route_steps, *rag_steps], read_ingest_s1(clients.qdrant)
    return result, Trace(question=question, arm=arm_name, ingest_s1=ingest_s1, steps=steps)


def _answer_from_index(
    question: str,
    arm: ArmSettings,
    settings: Settings,
    clients: QueryClients,
    generator: ModelSpec,
) -> tuple[Answer, list[TraceStep]]:
    candidates, retrieve_step = _retrieve_step(question, settings, clients)
    sources, rerank_step = _rerank_step(question, settings, candidates)
    steps = [retrieve_step, rerank_step]
    if arm.filter:
        filtering, filter_step = _filter_step(question, settings, sources)
        steps.append(filter_step)
        sources = filtering.kept
        if not filtering.covered:
            # S1 found too little to answer from, so the generator is not asked.
            return read_answer(NOT_COVERED, sources), steps
    context, context_step = _context_step(sources)
    result, generate_step = _generate_step(question, settings, generator, context, sources)
    return result, [*steps, context_step, generate_step]


def _route_step(
    question: str,
    arm_name: str,
    arm: ArmSettings,
    settings: Settings,
    route_to: Generator | None,
) -> tuple[ModelSpec, list[TraceStep]]:
    """The arm's generator, and a trace step when the arm does not always use the same one."""
    generators = {"small": settings.models.gen_small, "large": settings.models.gen_large}
    if arm.routing in ("random", "oracle"):
        if route_to is None:
            raise RuntimeError(f"arm {arm_name} routes by {arm.routing}, so the caller has to pass route_to")
        step = TraceStep(name="route", inputs={"routing": arm.routing}, outputs={"generator": route_to}, latency_s=0.0)
        return generators[route_to], [step]
    if route_to is not None:
        raise RuntimeError(f"arm {arm_name} routes by {arm.routing} and takes no route_to")
    if arm.routing == "s1":
        choice, step = _s1_route_step(question, settings)
        return generators[choice], [step]
    return generators[arm.routing], []


def _s1_route_step(question: str, settings: Settings) -> tuple[Generator, TraceStep]:
    decision, completion = request_route(settings, question)
    choice = generator_for(decision)
    step = TraceStep(
        name="route",
        model=completion.model,
        inputs={"routing": "s1", "question": question, "prompt_version": route.PROMPT_VERSION},
        outputs={"generator": choice, **decision.model_dump()},
        input_tokens=completion.input_tokens,
        output_tokens=completion.output_tokens,
        cost_usd=completion.cost_usd,
        latency_s=completion.latency_s,
    )
    return choice, step


def _retrieve_step(
    question: str,
    settings: Settings,
    clients: QueryClients,
) -> tuple[list[RetrievedChunk], TraceStep]:
    (candidates, usage), latency_s = timed(
        lambda: retrieve_chunks(clients.qdrant, clients.embedder, settings, question)
    )
    step = TraceStep(
        name="retrieve",
        model=usage.model,
        inputs={
            "question": question,
            "dense_k": settings.retrieval.dense_k,
            "sparse_k": settings.retrieval.sparse_k,
        },
        outputs={"chunks": [{"id": chunk.id, "url": chunk.url, "score": chunk.score} for chunk in candidates]},
        input_tokens=usage.tokens,
        cost_usd=usage.cost_usd,
        latency_s=latency_s,
    )
    return candidates, step


def _rerank_step(
    question: str,
    settings: Settings,
    candidates: list[RetrievedChunk],
) -> tuple[list[RerankedChunk], TraceStep]:
    reranking, latency_s = timed(lambda: request_rerank(settings, question, candidates))
    step = TraceStep(
        name="rerank",
        model=reranking.model,
        inputs={
            "question": question,
            "candidate_ids": [chunk.id for chunk in candidates],
            "keep": settings.reranker.keep,
        },
        outputs={"chunks": [_source_record(ranked) for ranked in reranking.chunks]},
        input_tokens=reranking.tokens,
        cost_usd=reranking.cost_usd,
        latency_s=latency_s,
    )
    return reranking.chunks, step


def _source_record(ranked: RerankedChunk) -> dict[str, object]:
    chunk = ranked.chunk
    return {
        "id": chunk.id,
        "url": chunk.url,
        "section_path": list(chunk.section_path),
        "source_role": chunk.source_role,
        "relevance": ranked.relevance,
    }


def _filter_step(
    question: str,
    settings: Settings,
    reranked: list[RerankedChunk],
) -> tuple[Filtering, TraceStep]:
    # The calls run side by side, so the step took as long as the batch, not the sum of the calls.
    filtering, latency_s = timed(lambda: request_filter(settings, question, reranked))
    step = TraceStep(
        name="filter",
        model=filtering.model,
        inputs={
            "question": question,
            "prompt_version": s1_filter.PROMPT_VERSION,
            "chunk_ids": [ranked.chunk.id for ranked in reranked],
        },
        outputs={
            "covered": filtering.covered,
            "chunks": [
                {**_source_record(chunk.ranked), "relevant": chunk.relevant, "reason": chunk.reason, "kept": chunk.kept}
                for chunk in filtering.chunks
            ],
        },
        input_tokens=filtering.input_tokens,
        output_tokens=filtering.output_tokens,
        cost_usd=filtering.cost_usd,
        latency_s=latency_s,
    )
    return filtering, step


def _context_step(sources: list[RerankedChunk]) -> tuple[str, TraceStep]:
    chunks = [ranked.chunk for ranked in sources]
    context, latency_s = timed(lambda: build_context(chunks))
    step = TraceStep(
        name="context",
        inputs={"chunk_ids": [chunk.id for chunk in chunks]},
        outputs={"context": context},
        latency_s=latency_s,
    )
    return context, step


def _generate_step(
    question: str,
    settings: Settings,
    generator: ModelSpec,
    context: str,
    sources: list[RerankedChunk],
) -> tuple[Answer, TraceStep]:
    completion = request_generation(settings, generator, question, context)
    result = read_answer(completion.text, sources)
    return result, _generation_record(question, PROMPT_VERSION, result, completion)


def _closed_book_step(question: str, settings: Settings, generator: ModelSpec) -> tuple[Answer, TraceStep]:
    completion = request_closed_book(settings, generator, question)
    # With no sources there is nothing to cite and no agreed "not covered" sentence to look for.
    result = Answer(text=completion.text, not_covered=False, citations=(), sources=())
    return result, _generation_record(question, CLOSED_BOOK_PROMPT_VERSION, result, completion)


def _generation_record(question: str, prompt_version: str, result: Answer, completion: Completion) -> TraceStep:
    return TraceStep(
        name="generate",
        model=completion.model,
        inputs={"question": question, "prompt_version": prompt_version},
        outputs={
            "answer": result.text,
            "citations": list(result.citations),
            "not_covered": result.not_covered,
        },
        input_tokens=completion.input_tokens,
        output_tokens=completion.output_tokens,
        cost_usd=completion.cost_usd,
        latency_s=completion.latency_s,
    )
