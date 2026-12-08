"""LLM judge: grades an answer against the reference answer, and marks which context chunks are relevant."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

from pydantic import BaseModel

from s1rag.config import Settings
from s1rag.llm.cache import complete_structured_cached
from s1rag.llm.client import Completion
from s1rag.pipeline.context import passage
from s1rag.pipeline.retrieve import RetrievedChunk
from s1rag.prompts import load_prompt
from s1rag.schemas import JudgeChunkVerdict, JudgeVerdict, Question

ANSWER_PROMPT_VERSION = "judge_answer_v1"
CHUNK_PROMPT_VERSION = "judge_chunk_v1"
SCORES = {"correct": 1.0, "partial": 0.5, "incorrect": 0.0}


class ChunkJudgment(BaseModel):
    id: str
    relevant: bool
    reason: str


class Judgment(BaseModel):
    """The judge's verdicts on one answer. Its cost is the evaluation's, not the pipeline's."""

    model: str
    answer_prompt_version: str = ANSWER_PROMPT_VERSION
    chunk_prompt_version: str = CHUNK_PROMPT_VERSION
    verdict: JudgeVerdict
    # The chunks the generator read. Empty when no generator read any: closed book, or S1 found too little.
    chunks: list[ChunkJudgment]
    cost_usd: float

    @property
    def score(self) -> float:
        return SCORES[self.verdict.score]


def request_judgment(
        settings: Settings,
        question: Question,
        answer_text: str,
        context_chunks: list[RetrievedChunk],
) -> Judgment:
    """Grade the answer and every context chunk. Calls are cached, so a repeated chunk or answer is free."""
    # The verdicts do not depend on each other, so a run waits for the slowest call rather than the answer's plus it.
    with ThreadPoolExecutor(max_workers=1) as pool:
        answer_call = pool.submit(request_answer_verdict, settings, question, answer_text)
        chunk_replies = request_chunk_verdicts(settings, question.question, context_chunks)
        verdict, completion = answer_call.result()
    return Judgment(
        model=completion.model,
        verdict=verdict,
        chunks=[
            ChunkJudgment(id=chunk.id, relevant=reply.relevant, reason=reply.reason)
            for chunk, (reply, _completion) in zip(context_chunks, chunk_replies, strict=True)
        ],
        cost_usd=completion.cost_usd + sum(chunk_completion.cost_usd for _reply, chunk_completion in chunk_replies),
    )


def request_answer_verdict(settings: Settings, question: Question, answer_text: str) -> tuple[JudgeVerdict, Completion]:
    fields = {"question": question.question, "reference_answer": question.reference_answer, "answer": answer_text}
    prompt = load_prompt(ANSWER_PROMPT_VERSION)
    return complete_structured_cached(settings, settings.models.judge, prompt, fields, JudgeVerdict)


def request_chunk_verdicts(
        settings: Settings,
        question_text: str,
        chunks: list[RetrievedChunk],
) -> list[tuple[JudgeChunkVerdict, Completion]]:
    """One judge call per chunk, so a chunk two arms both retrieved is judged once and cached."""
    prompt = load_prompt(CHUNK_PROMPT_VERSION)

    def request_verdict(chunk: RetrievedChunk) -> tuple[JudgeChunkVerdict, Completion]:
        fields = {"question": question_text, "passage": passage(chunk)}
        return complete_structured_cached(settings, settings.models.judge, prompt, fields, JudgeChunkVerdict)

    with ThreadPoolExecutor(max_workers=max(len(chunks), 1)) as pool:
        return list(pool.map(request_verdict, chunks))
