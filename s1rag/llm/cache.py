"""SQLite cache of paid calls: chat replies, generator samples, decision calls, reranks and query embeddings.

One table, keyed by the kind of call and a hash of everything that decides its result. A hit replays the stored
result marked cached, with the first call's cost and latency, and spends nothing.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, TypeVar

from pydantic import BaseModel

from s1rag.config import ModelSpec, Settings
from s1rag.llm.client import Billed, Completion, Decision, Usage, complete, complete_structured, decide, temperature_for
from s1rag.llm.embed import DENSE_DIMENSIONS, embed_texts, embedding_cost_usd
from s1rag.prompts import DecisionPrompt, Prompt

if TYPE_CHECKING:
    from openai import OpenAI

_Schema = TypeVar("_Schema", bound=BaseModel)
_Result = TypeVar("_Result", bound=Billed)
_LOCK = threading.Lock()
# Named apart from the tables earlier layouts left in the same file, which this code does not read.
_TABLE = "CREATE TABLE IF NOT EXISTS calls (kind TEXT, key_hash TEXT, result TEXT NOT NULL, PRIMARY KEY (kind, key_hash))"


class QueryEmbedding(Billed):
    vector: list[float]


def key_hash(*parts: object) -> str:
    """Stable SHA-256 hex digest of structured key parts."""
    return hashlib.sha256(
        json.dumps(parts, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def cached_call(
        settings: Settings,
        kind: str,
        key_parts: tuple[object, ...],
        result_type: type[_Result],
        request: Callable[[], _Result],
) -> _Result:
    """The stored result for this key, or the result of request(), stored. Calls the provider only on a miss.

    No lock is held across the request: two threads missing on one key both call, and the first stored wins.
    """
    path, digest = settings.store.llm_cache_path, key_hash(*key_parts)
    with _LOCK, _open(path) as connection:
        row = connection.execute("SELECT result FROM calls WHERE kind = ? AND key_hash = ?", (kind, digest)).fetchone()
    if row is not None:
        return result_type.model_validate_json(row[0]).replayed()
    result = request()
    with _LOCK, _open(path) as connection:
        connection.execute("INSERT OR IGNORE INTO calls VALUES (?, ?, ?)", (kind, digest, result.model_dump_json()))
    return result


def decide_cached(
        settings: Settings,
        spec: ModelSpec,
        prompt: DecisionPrompt,
        fields: dict[str, str],
        questions: list[dict[str, object]],
) -> Decision:
    """Render the input and ask the decision model, or replay the stored answers."""
    input_text = prompt.input_text(**fields)
    key = (spec.provider, spec.model, prompt.version, questions, input_text)
    return cached_call(settings, "decision", key, Decision, lambda: decide(settings, spec, input_text, questions))


def complete_structured_cached(
        settings: Settings,
        spec: ModelSpec,
        prompt: Prompt,
        fields: dict[str, str],
        schema: type[_Schema],
) -> tuple[_Schema, Completion]:
    """Render the prompt and ask for a reply in the schema, or replay the stored reply."""
    messages = prompt.messages(**fields)
    key = (*_chat_key(settings, spec, prompt, messages), schema.model_json_schema())
    completion = cached_call(
        settings, "completion", key, Completion, lambda: complete_structured(settings, spec, messages, schema)[1]
    )
    return schema.model_validate_json(completion.text), completion


def complete_sampled(settings: Settings, spec: ModelSpec, prompt: Prompt, fields: dict[str, str], sample: int) -> Completion:
    """Render the prompt and sample a reply, or replay the reply stored for this repeat."""
    messages = prompt.messages(**fields)
    key = (*_chat_key(settings, spec, prompt, messages), sample)
    return cached_call(settings, "sample", key, Completion, lambda: complete(settings, spec, messages))


def embed_query_cached(settings: Settings, client: OpenAI, text: str) -> QueryEmbedding:
    """The question's embedding, stored so a rerun ranks the same candidates the same way."""
    model = settings.embedder.model

    def request() -> QueryEmbedding:
        started = time.perf_counter()
        retries = settings.models.defaults.max_retries
        vectors, tokens = embed_texts(client, [text], model=model, max_retries=retries)
        latency_s = time.perf_counter() - started
        usage = Usage(model=model, input_tokens=tokens, cost_usd=embedding_cost_usd(tokens), latency_s=latency_s)
        return QueryEmbedding(vector=vectors[0], usage=usage)

    return cached_call(settings, "embedding", (model, DENSE_DIMENSIONS, text), QueryEmbedding, request)


def _chat_key(settings: Settings, spec: ModelSpec, prompt: Prompt, messages: list[dict[str, str]]) -> tuple[object, ...]:
    # Sampling settings are in the key so a config change never serves a stale reply.
    temperature = temperature_for(settings, spec)
    return spec.provider, spec.model, prompt.version, temperature, spec.reasoning_effort or "", messages


@contextmanager
def _open(path: Path) -> Iterator[sqlite3.Connection]:
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path, timeout=30)
    try:
        connection.execute(_TABLE)
        yield connection
        connection.commit()
    finally:
        connection.close()
