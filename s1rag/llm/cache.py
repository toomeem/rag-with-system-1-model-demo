"""SQLite cache of LLM calls keyed by the request: provider, model, prompt version, sampling, schema and input.

Generator samples, decision calls, rerank calls and query embeddings are cached in the same file. A generator
sample is keyed like a chat call plus the run's repeat number; a decision call by provider, model, prompt version,
questions and input; a rerank call by model, keep count, query and candidates; a query embedding by model,
dimensions and text.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
from array import array
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import astuple, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, TypeVar

from pydantic import BaseModel

from s1rag.config import ModelSpec, Settings
from s1rag.llm.client import (
    Completion,
    Decision,
    DecisionAnswers,
    complete,
    complete_structured,
    decide,
    temperature_for,
)
from s1rag.llm.embed import DENSE_DIMENSIONS, EmbeddingUsage, embed_texts
from s1rag.prompts import DecisionPrompt, Prompt

if TYPE_CHECKING:
    from openai import OpenAI

_Schema = TypeVar("_Schema", bound=BaseModel)
_LOCK = threading.Lock()
_INITIALIZED_INODES: dict[Path, int] = {}


@dataclass(frozen=True)
class _TableSpec:
    name: str
    key_cols: tuple[str, ...]
    value_cols: tuple[str, ...]
    ddl: str


_COMPLETIONS_TABLE = _TableSpec(
    name="completions",
    key_cols=("provider", "model", "prompt_version", "temperature", "reasoning_effort", "schema_hash", "input_hash"),
    value_cols=("text", "input_tokens", "output_tokens", "cost_usd", "latency_s"),
    ddl="""
        CREATE TABLE IF NOT EXISTS completions
        (
            provider         TEXT    NOT NULL,
            model            TEXT    NOT NULL,
            prompt_version   TEXT    NOT NULL,
            temperature      REAL    NOT NULL,
            reasoning_effort TEXT    NOT NULL,
            schema_hash      TEXT    NOT NULL,
            input_hash       TEXT    NOT NULL,
            text             TEXT    NOT NULL,
            input_tokens     INTEGER NOT NULL,
            output_tokens    INTEGER NOT NULL,
            cost_usd         REAL    NOT NULL,
            latency_s        REAL    NOT NULL,
            PRIMARY KEY (provider, model, prompt_version, temperature, reasoning_effort, schema_hash, input_hash)
        )
        """,
)

_DECISIONS_TABLE = _TableSpec(
    name="decisions",
    key_cols=("provider", "model", "prompt_version", "questions_hash", "input_hash"),
    value_cols=("answers", "input_tokens", "output_tokens", "cost_usd", "latency_s"),
    ddl="""
        CREATE TABLE IF NOT EXISTS decisions
        (
            provider       TEXT    NOT NULL,
            model          TEXT    NOT NULL,
            prompt_version TEXT    NOT NULL,
            questions_hash TEXT    NOT NULL,
            input_hash     TEXT    NOT NULL,
            answers        TEXT    NOT NULL,
            input_tokens   INTEGER NOT NULL,
            output_tokens  INTEGER NOT NULL,
            cost_usd       REAL    NOT NULL,
            latency_s      REAL    NOT NULL,
            PRIMARY KEY (provider, model, prompt_version, questions_hash, input_hash)
        )
        """,
)

_RERANKS_TABLE = _TableSpec(
    name="reranks",
    key_cols=("model", "top_n", "input_hash"),
    value_cols=("body", "latency_s"),
    ddl="""
        CREATE TABLE IF NOT EXISTS reranks
        (
            model      TEXT    NOT NULL,
            top_n      INTEGER NOT NULL,
            input_hash TEXT    NOT NULL,
            body       TEXT    NOT NULL,
            latency_s  REAL    NOT NULL,
            PRIMARY KEY (model, top_n, input_hash)
        )
        """,
)

_SAMPLES_TABLE = _TableSpec(
    name="samples",
    key_cols=("provider", "model", "prompt_version", "temperature", "reasoning_effort", "input_hash", "sample"),
    value_cols=("text", "input_tokens", "output_tokens", "cost_usd", "latency_s"),
    ddl="""
        CREATE TABLE IF NOT EXISTS samples
        (
            provider         TEXT    NOT NULL,
            model            TEXT    NOT NULL,
            prompt_version   TEXT    NOT NULL,
            temperature      REAL    NOT NULL,
            reasoning_effort TEXT    NOT NULL,
            input_hash       TEXT    NOT NULL,
            sample           INTEGER NOT NULL,
            text             TEXT    NOT NULL,
            input_tokens     INTEGER NOT NULL,
            output_tokens    INTEGER NOT NULL,
            cost_usd         REAL    NOT NULL,
            latency_s        REAL    NOT NULL,
            PRIMARY KEY (provider, model, prompt_version, temperature, reasoning_effort, input_hash, sample)
        )
        """,
)

_EMBEDDINGS_TABLE = _TableSpec(
    name="query_embeddings",
    key_cols=("model", "dimensions", "text_hash"),
    value_cols=("vector", "tokens", "latency_s"),
    ddl="""
        CREATE TABLE IF NOT EXISTS query_embeddings
        (
            model      TEXT    NOT NULL,
            dimensions INTEGER NOT NULL,
            text_hash  TEXT    NOT NULL,
            vector     BLOB    NOT NULL,
            tokens     INTEGER NOT NULL,
            latency_s  REAL    NOT NULL,
            PRIMARY KEY (model, dimensions, text_hash)
        )
        """,
)

_ALL_TABLES = (_COMPLETIONS_TABLE, _DECISIONS_TABLE, _RERANKS_TABLE, _SAMPLES_TABLE, _EMBEDDINGS_TABLE)


@dataclass(frozen=True)
class CacheKey:
    provider: str
    model: str
    prompt_version: str
    temperature: float
    # SQLite treats NULLs in a primary key as distinct, so "no reasoning_effort" is stored as "".
    reasoning_effort: str
    # A changed response schema must miss, or a stored reply could fail validation or be silently stale.
    schema_hash: str
    input_hash: str


@dataclass(frozen=True)
class DecisionKey:
    provider: str
    model: str
    prompt_version: str
    # Rendered questions, so a changed question or option misses.
    questions_hash: str
    input_hash: str


@dataclass(frozen=True)
class RerankKey:
    model: str
    top_n: int
    # The query and every candidate text in order, so a different candidate list misses.
    input_hash: str


@dataclass(frozen=True)
class StoredRerank:
    body: dict[str, object]
    latency_s: float


@dataclass(frozen=True)
class SampleKey:
    provider: str
    model: str
    prompt_version: str
    temperature: float
    reasoning_effort: str
    input_hash: str
    # The run's repeat number. Repeats of one request are separate draws, so each has its own entry.
    sample: int


@dataclass(frozen=True)
class EmbeddingKey:
    model: str
    dimensions: int
    text_hash: str


@dataclass(frozen=True)
class QueryEmbedding:
    vector: list[float]
    # A cached embedding reports the first call's tokens and latency, like the other caches.
    usage: EmbeddingUsage
    latency_s: float
    cached: bool


def input_hash(messages: list[dict[str, str]]) -> str:
    """The hash of the rendered messages. The prompt version is a separate part of the key."""
    return _sha256(json.dumps(messages, ensure_ascii=False, separators=(",", ":")))


def schema_hash(schema: type[BaseModel]) -> str:
    return _sha256(json.dumps(schema.model_json_schema(), sort_keys=True, separators=(",", ":")))


def cache_key(
        settings: Settings,
        spec: ModelSpec,
        prompt_version: str,
        messages: list[dict[str, str]],
        schema: type[BaseModel],
) -> CacheKey:
    """The key for this call. Sampling settings are in it so a config change never serves a stale reply."""
    return CacheKey(
        provider=spec.provider,
        model=spec.model,
        prompt_version=prompt_version,
        temperature=temperature_for(settings, spec),
        reasoning_effort=spec.reasoning_effort or "",
        schema_hash=schema_hash(schema),
        input_hash=input_hash(messages),
    )


def decision_key(
        spec: ModelSpec,
        prompt_version: str,
        input_text: str,
        questions: list[dict[str, object]],
) -> DecisionKey:
    return DecisionKey(
        provider=spec.provider,
        model=spec.model,
        prompt_version=prompt_version,
        questions_hash=_sha256(json.dumps(questions, ensure_ascii=False, sort_keys=True, separators=(",", ":"))),
        input_hash=_sha256(input_text),
    )


def rerank_key(model: str, top_n: int, query: str, documents: list[str]) -> RerankKey:
    payload = json.dumps({"query": query, "documents": documents}, ensure_ascii=False, separators=(",", ":"))
    return RerankKey(model=model, top_n=top_n, input_hash=_sha256(payload))


def sample_key(
        settings: Settings,
        spec: ModelSpec,
        prompt_version: str,
        messages: list[dict[str, str]],
        sample: int,
) -> SampleKey:
    return SampleKey(
        provider=spec.provider,
        model=spec.model,
        prompt_version=prompt_version,
        temperature=temperature_for(settings, spec),
        reasoning_effort=spec.reasoning_effort or "",
        input_hash=input_hash(messages),
        sample=sample,
    )


def embedding_key(model: str, text: str) -> EmbeddingKey:
    return EmbeddingKey(model=model, dimensions=DENSE_DIMENSIONS, text_hash=_sha256(text))


def read_cached_completion(path: Path, key: CacheKey) -> Completion | None:
    """The stored completion, or None. Never creates the cache file."""
    row = _read_row(path, _COMPLETIONS_TABLE, key)
    if row is None:
        return None
    text, input_tokens, output_tokens, cost_usd, latency_s = row
    # The first call's cost and latency are replayed so an arm's reported numbers do not depend on
    # which arm ran first or on the cache state. The provider is not billed again.
    return Completion(text, key.model, input_tokens, output_tokens, cost_usd, latency_s, cached=True)


def store_completion(path: Path, key: CacheKey, completion: Completion) -> None:
    """Remember one provider reply, creating the cache if needed. An already stored key keeps its reply."""
    _store_row(
        path,
        _COMPLETIONS_TABLE,
        key,
        (completion.text, completion.input_tokens, completion.output_tokens, completion.cost_usd, completion.latency_s),
    )


def read_cached_decision(path: Path, key: DecisionKey) -> Decision | None:
    """The stored decision, or None. Never creates the cache file."""
    row = _read_row(path, _DECISIONS_TABLE, key)
    if row is None:
        return None
    answers, input_tokens, output_tokens, cost_usd, latency_s = row
    return Decision(
        DecisionAnswers.model_validate_json(answers),
        key.model,
        input_tokens,
        output_tokens,
        cost_usd,
        latency_s,
        cached=True,
    )


def store_decision(path: Path, key: DecisionKey, decision: Decision) -> None:
    """Remember one decision, creating the cache if needed. An already stored key keeps its decision."""
    _store_row(
        path,
        _DECISIONS_TABLE,
        key,
        (
            decision.answers.model_dump_json(),
            decision.input_tokens,
            decision.output_tokens,
            decision.cost_usd,
            decision.latency_s,
        ),
    )


def read_cached_rerank(path: Path, key: RerankKey) -> StoredRerank | None:
    """The stored response body and first-call latency, or None. Never creates the cache file."""
    row = _read_row(path, _RERANKS_TABLE, key)
    if row is None:
        return None
    body, latency_s = row
    return StoredRerank(body=json.loads(body), latency_s=latency_s)


def store_rerank(path: Path, key: RerankKey, body: dict[str, object], latency_s: float) -> None:
    """Remember one rerank response, creating the cache if needed. An already stored key keeps its response."""
    _store_row(path, _RERANKS_TABLE, key, (json.dumps(body, ensure_ascii=False), latency_s))


def read_cached_sample(path: Path, key: SampleKey) -> Completion | None:
    """The stored reply for this request and repeat, or None. Never creates the cache file."""
    row = _read_row(path, _SAMPLES_TABLE, key)
    if row is None:
        return None
    text, input_tokens, output_tokens, cost_usd, latency_s = row
    return Completion(text, key.model, input_tokens, output_tokens, cost_usd, latency_s, cached=True)


def store_sample(path: Path, key: SampleKey, completion: Completion) -> None:
    """Remember one generator reply, creating the cache if needed. An already stored key keeps its reply."""
    _store_row(
        path,
        _SAMPLES_TABLE,
        key,
        (completion.text, completion.input_tokens, completion.output_tokens, completion.cost_usd, completion.latency_s),
    )


def read_cached_embedding(path: Path, key: EmbeddingKey) -> QueryEmbedding | None:
    """The stored vector with the first call's tokens and latency, or None. Never creates the cache file."""
    row = _read_row(path, _EMBEDDINGS_TABLE, key)
    if row is None:
        return None
    vector, tokens, latency_s = row
    usage = EmbeddingUsage(model=key.model, requests=1, tokens=tokens)
    return QueryEmbedding(vector=array("d", vector).tolist(), usage=usage, latency_s=latency_s, cached=True)


def store_embedding(path: Path, key: EmbeddingKey, embedding: QueryEmbedding) -> None:
    """Remember one query vector, creating the cache if needed. An already stored key keeps its vector."""
    _store_row(
        path,
        _EMBEDDINGS_TABLE,
        key,
        (array("d", embedding.vector).tobytes(), embedding.usage.tokens, embedding.latency_s),
    )


def decide_cached(
        settings: Settings,
        spec: ModelSpec,
        prompt: DecisionPrompt,
        fields: dict[str, str],
        questions: list[dict[str, object]],
) -> Decision:
    """Render the input and return the stored decision. Call the provider, and store the decision, only on a miss."""
    input_text = prompt.input_text(**fields)
    key = decision_key(spec, prompt.version, input_text, questions)
    path = settings.store.llm_cache_path
    stored = read_cached_decision(path, key)
    if stored is not None:
        return stored
    decision = decide(settings, spec, input_text, questions)
    store_decision(path, key, decision)
    return decision


def complete_structured_cached(
        settings: Settings,
        spec: ModelSpec,
        prompt: Prompt,
        fields: dict[str, str],
        schema: type[_Schema],
) -> tuple[_Schema, Completion]:
    """Render the prompt and return the stored reply. Call the provider, and store the reply, only on a miss."""
    messages = prompt.messages(**fields)
    key = cache_key(settings, spec, prompt.version, messages, schema)
    path = settings.store.llm_cache_path
    stored = read_cached_completion(path, key)
    if stored is not None:
        return schema.model_validate_json(stored.text), stored
    # No lock is held across the provider call: that would serialize the filter's thread pool.
    # Two threads missing on one key both call the provider, and the first stored reply wins.
    parsed, completion = complete_structured(settings, spec, messages, schema)
    store_completion(path, key, completion)
    return parsed, completion


def complete_sampled(
        settings: Settings,
        spec: ModelSpec,
        prompt: Prompt,
        fields: dict[str, str],
        sample: int,
) -> Completion:
    """Render the prompt and return the stored reply for this repeat. Call the provider only on a miss.

    Repeat r of a request is one draw, so a rerun after a rebuild that left a question's context unchanged pays
    nothing for it, and neither does another arm that sends the same messages.
    """
    messages = prompt.messages(**fields)
    key = sample_key(settings, spec, prompt.version, messages, sample)
    path = settings.store.llm_cache_path
    stored = read_cached_sample(path, key)
    if stored is not None:
        return stored
    completion = complete(settings, spec, messages)
    store_sample(path, key, completion)
    return completion


def embed_query_cached(settings: Settings, client: OpenAI, text: str) -> QueryEmbedding:
    """The stored vector for this text, or embed it and store it.

    The same text can come back with a slightly different vector, which can reorder near-tied candidates and
    miss the rerank, filter and generator caches downstream. Replaying the first vector keeps them hitting.
    """
    model = settings.embedder.model
    key = embedding_key(model, text)
    path = settings.store.llm_cache_path
    stored = read_cached_embedding(path, key)
    if stored is not None:
        return stored
    started = time.perf_counter()
    vectors, usage = embed_texts(client, [text], model=model, max_retries=settings.models.defaults.max_retries)
    embedding = QueryEmbedding(vector=vectors[0], usage=usage, latency_s=time.perf_counter() - started, cached=False)
    store_embedding(path, key, embedding)
    return embedding


def _read_row(path: Path, spec: _TableSpec, key: object) -> tuple[object, ...] | None:
    if not path.exists():
        return None
    cols = ", ".join(spec.value_cols)
    where = " AND ".join(f"{col} = ?" for col in spec.key_cols)
    with _LOCK, _open_read_only(path) as connection:
        if not _has_table(connection, spec.name):
            return None
        return connection.execute(
            f"SELECT {cols} FROM {spec.name} WHERE {where}",
            astuple(key),
        ).fetchone()


def _store_row(path: Path, spec: _TableSpec, key: object, values: tuple[object, ...]) -> None:
    cols = (*spec.key_cols, *spec.value_cols)
    placeholders = ", ".join("?" for _ in cols)
    with _LOCK, _open_creating_tables(path) as connection:
        connection.execute(
            f"INSERT OR IGNORE INTO {spec.name} ({', '.join(cols)}) VALUES ({placeholders})",
            (*astuple(key), *values),
        )


def _sha256(payload: str) -> str:
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@contextmanager
def _open_read_only(path: Path) -> Iterator[sqlite3.Connection]:
    connection = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True, timeout=30)
    try:
        yield connection
    finally:
        connection.close()


def _has_table(connection: sqlite3.Connection, name: str) -> bool:
    row = connection.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?", (name,)).fetchone()
    return row is not None


@contextmanager
def _open_creating_tables(path: Path) -> Iterator[sqlite3.Connection]:
    path.parent.mkdir(parents=True, exist_ok=True)
    resolved = path.resolve()
    existed = resolved.exists()
    connection = sqlite3.connect(path, timeout=30)
    try:
        ino = resolved.stat().st_ino
        if not existed or _INITIALIZED_INODES.get(resolved) != ino:
            for spec in _ALL_TABLES:
                connection.execute(spec.ddl)
            _INITIALIZED_INODES[resolved] = ino
        yield connection
        connection.commit()
    finally:
        connection.close()
