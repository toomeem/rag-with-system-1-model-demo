"""answer(question, arm) -> Answer + Trace for one pipeline configuration."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass

from openai import OpenAI
from qdrant_client import QdrantClient

from s1rag.config import ModelSpec, Settings
from s1rag.ingest.index import read_ingest_s1
from s1rag.ingest.qdrant_server import open_qdrant
from s1rag.llm.embed import open_embedding_client
from s1rag.pipeline.context import build_context
from s1rag.pipeline.generate import PROMPT_VERSION, Answer, read_answer, request_generation
from s1rag.pipeline.rerank import RerankedChunk, request_rerank
from s1rag.pipeline.retrieve import RetrievedChunk, retrieve_chunks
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


def answer(question: str, arm_name: str, settings: Settings, clients: QueryClients) -> tuple[Answer, Trace]:
    """Run one question through the arm's pipeline, calling the paid APIs each time."""
    generator = _generator(settings, arm_name)
    candidates, retrieve_step = _retrieve_step(question, settings, clients)
    reranked, rerank_step = _rerank_step(question, settings, candidates)
    context, context_step = _context_step(reranked)
    result, generate_step = _generate_step(question, settings, generator, context, reranked)
    trace = Trace(
        question=question,
        arm=arm_name,
        ingest_s1=read_ingest_s1(clients.qdrant),
        steps=[retrieve_step, rerank_step, context_step, generate_step],
    )
    return result, trace


def _generator(settings: Settings, arm_name: str) -> ModelSpec:
    """The arm's generator. Refuses an arm that needs closed book, the S1 filter or S1 routing."""
    arm = settings.arms[arm_name]
    generators = {"small": settings.models.gen_small, "large": settings.models.gen_large}
    # Running such an arm without its step would record baseline results under its name.
    if arm.rag is False or arm.filter or arm.routing not in generators:
        raise RuntimeError(f"arm {arm_name} needs a pipeline step that is not built yet")
    return generators[arm.routing]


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


def _context_step(reranked: list[RerankedChunk]) -> tuple[str, TraceStep]:
    chunks = [ranked.chunk for ranked in reranked]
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
    reranked: list[RerankedChunk],
) -> tuple[Answer, TraceStep]:
    completion = request_generation(settings, generator, question, context)
    result = read_answer(completion.text, reranked)
    step = TraceStep(
        name="generate",
        model=completion.model,
        inputs={"question": question, "prompt_version": PROMPT_VERSION},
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
    return result, step
