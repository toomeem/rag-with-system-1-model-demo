"""SQLite cache of LLM calls keyed by the request: provider, model, prompt version, sampling, schema and input.

Decision calls and rerank calls are cached in the same file. A decision call is keyed by provider, model,
prompt version, questions and input; a rerank call by model, keep count, query and candidates.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import astuple, dataclass
from pathlib import Path
from typing import TypeVar

from pydantic import BaseModel

from s1rag.config import ModelSpec, Settings
from s1rag.llm.client import Completion, Decision, DecisionAnswers, complete_structured, decide, temperature_for
from s1rag.prompts import DecisionPrompt, Prompt

_Schema = TypeVar("_Schema", bound=BaseModel)
_LOCK = threading.Lock()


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


def read_cached_completion(path: Path, key: CacheKey) -> Completion | None:
    """The stored completion, or None. Never creates the cache file."""
    if not path.exists():
        return None
    with _LOCK, _open_read_only(path) as connection:
        row = connection.execute(
            """
            SELECT text, input_tokens, output_tokens, cost_usd, latency_s
            FROM completions
            WHERE provider = ?
              AND model = ?
              AND prompt_version = ?
              AND temperature = ?
              AND reasoning_effort = ?
              AND schema_hash = ?
              AND input_hash = ?
            """,
            astuple(key),
        ).fetchone()
    if row is None:
        return None
    text, input_tokens, output_tokens, cost_usd, latency_s = row
    # The first call's cost and latency are replayed so an arm's reported numbers do not depend on
    # which arm ran first or on the cache state. The provider is not billed again.
    return Completion(text, key.model, input_tokens, output_tokens, cost_usd, latency_s, cached=True)


def store_completion(path: Path, key: CacheKey, completion: Completion) -> None:
    """Remember one provider reply, creating the cache if needed. An already stored key keeps its reply."""
    with _LOCK, _open_creating_tables(path) as connection:
        connection.execute(
            """
            INSERT OR IGNORE INTO completions
            (provider, model, prompt_version, temperature, reasoning_effort, schema_hash, input_hash,
             text, input_tokens, output_tokens, cost_usd, latency_s)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                *astuple(key),
                completion.text,
                completion.input_tokens,
                completion.output_tokens,
                completion.cost_usd,
                completion.latency_s,
            ),
        )


@dataclass(frozen=True)
class DecisionKey:
    provider: str
    model: str
    prompt_version: str
    # Rendered questions, so a changed question or option misses.
    questions_hash: str
    input_hash: str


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


def read_cached_decision(path: Path, key: DecisionKey) -> Decision | None:
    """The stored decision, or None. Never creates the cache file."""
    if not path.exists():
        return None
    with _LOCK, _open_read_only(path) as connection:
        if not _has_table(connection, "decisions"):
            return None
        row = connection.execute(
            """
            SELECT answers, input_tokens, output_tokens, cost_usd, latency_s
            FROM decisions
            WHERE provider = ?
              AND model = ?
              AND prompt_version = ?
              AND questions_hash = ?
              AND input_hash = ?
            """,
            astuple(key),
        ).fetchone()
    if row is None:
        return None
    answers, input_tokens, output_tokens, cost_usd, latency_s = row
    # As with completions, the first call's cost and latency are replayed.
    return Decision(
        DecisionAnswers.model_validate_json(answers), key.model, input_tokens, output_tokens, cost_usd, latency_s,
        cached=True,
    )


def store_decision(path: Path, key: DecisionKey, decision: Decision) -> None:
    """Remember one decision, creating the cache if needed. An already stored key keeps its decision."""
    with _LOCK, _open_creating_tables(path) as connection:
        connection.execute(
            """
            INSERT OR IGNORE INTO decisions
            (provider, model, prompt_version, questions_hash, input_hash,
             answers, input_tokens, output_tokens, cost_usd, latency_s)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                *astuple(key),
                decision.answers.model_dump_json(),
                decision.input_tokens,
                decision.output_tokens,
                decision.cost_usd,
                decision.latency_s,
            ),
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


def rerank_key(model: str, top_n: int, query: str, documents: list[str]) -> RerankKey:
    payload = json.dumps({"query": query, "documents": documents}, ensure_ascii=False, separators=(",", ":"))
    return RerankKey(model=model, top_n=top_n, input_hash=_sha256(payload))


def read_cached_rerank(path: Path, key: RerankKey) -> StoredRerank | None:
    """The stored response body and first-call latency, or None. Never creates the cache file."""
    if not path.exists():
        return None
    with _LOCK, _open_read_only(path) as connection:
        if not _has_table(connection, "reranks"):
            return None
        row = connection.execute(
            "SELECT body, latency_s FROM reranks WHERE model = ? AND top_n = ? AND input_hash = ?",
            astuple(key),
        ).fetchone()
    if row is None:
        return None
    body, latency_s = row
    return StoredRerank(body=json.loads(body), latency_s=latency_s)


def store_rerank(path: Path, key: RerankKey, body: dict[str, object], latency_s: float) -> None:
    """Remember one rerank response, creating the cache if needed. An already stored key keeps its response."""
    with _LOCK, _open_creating_tables(path) as connection:
        connection.execute(
            "INSERT OR IGNORE INTO reranks (model, top_n, input_hash, body, latency_s) VALUES (?, ?, ?, ?, ?)",
            (*astuple(key), json.dumps(body, ensure_ascii=False), latency_s),
        )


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
    # A cache file written before decision or rerank caching existed has only the completions table.
    row = connection.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?", (name,)).fetchone()
    return row is not None


_TABLES = (
    """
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
    """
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
    """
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


@contextmanager
def _open_creating_tables(path: Path) -> Iterator[sqlite3.Connection]:
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path, timeout=30)
    try:
        for table in _TABLES:
            connection.execute(table)
        yield connection
        connection.commit()
    finally:
        connection.close()
