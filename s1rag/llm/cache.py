"""SQLite cache of LLM, rerank, and query-embedding calls in a single generic `(kind, key_hash)` table."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
from array import array
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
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
_T = TypeVar("_T")
_LOCK = threading.Lock()
_INITIALIZED_INODES: dict[Path, int] = {}

_CACHE_DDL = """
             CREATE TABLE IF NOT EXISTS cache
             (
                 kind     TEXT NOT NULL,
                 key_hash TEXT NOT NULL,
                 payload  BLOB NOT NULL,
                 meta     TEXT NOT NULL,
                 PRIMARY KEY (kind, key_hash)
             ) \
             """


@dataclass(frozen=True)
class QueryEmbedding:
    vector: list[float]
    # A cached embedding reports the first call's tokens and latency, like the other caches.
    usage: EmbeddingUsage
    latency_s: float
    cached: bool


def key_hash(*parts: object) -> str:
    """Stable SHA-256 hex digest of structured key parts."""
    return hashlib.sha256(
        json.dumps(parts, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def schema_hash(schema: type[BaseModel]) -> str:
    return key_hash(schema.model_json_schema())


def _completion_key_parts(
        settings: Settings,
        spec: ModelSpec,
        prompt_version: str,
        messages: list[dict[str, str]],
        extra: object,
) -> tuple[object, ...]:
    # SQLite key includes sampling settings so a config change never serves a stale reply.
    return (
        spec.provider,
        spec.model,
        prompt_version,
        temperature_for(settings, spec),
        spec.reasoning_effort or "",
        messages,
        extra,
    )


def _as_text(payload: bytes | str) -> str:
    return payload.decode("utf-8") if isinstance(payload, bytes) else payload


def _usage_meta(entry: Completion | Decision) -> dict[str, object]:
    return {
        "input_tokens": entry.input_tokens,
        "output_tokens": entry.output_tokens,
        "cost_usd": entry.cost_usd,
        "latency_s": entry.latency_s,
    }


def _usage_fields(meta: dict[str, object]) -> tuple[int, int, float, float]:
    return (
        int(meta["input_tokens"]),  # type: ignore[arg-type]
        int(meta["output_tokens"]),  # type: ignore[arg-type]
        float(meta["cost_usd"]),  # type: ignore[arg-type]
        float(meta["latency_s"]),  # type: ignore[arg-type]
    )


def _decode_completion(payload: bytes | str, meta: dict[str, object], model: str) -> Completion:
    input_tokens, output_tokens, cost_usd, latency_s = _usage_fields(meta)
    return Completion(
        text=_as_text(payload),
        model=model,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cost_usd=cost_usd,
        latency_s=latency_s,
        cached=True,
    )


def _encode_completion(completion: Completion) -> tuple[str, dict[str, object]]:
    return completion.text, _usage_meta(completion)


def decide_cached(
        settings: Settings,
        spec: ModelSpec,
        prompt: DecisionPrompt,
        fields: dict[str, str],
        questions: list[dict[str, object]],
) -> Decision:
    """Render the input and return the stored decision. Call the provider only on a miss."""
    input_text = prompt.input_text(**fields)
    digest = key_hash(spec.provider, spec.model, prompt.version, questions, input_text)

    def decode(payload: bytes | str, meta: dict[str, object]) -> Decision:
        answers = DecisionAnswers.model_validate_json(_as_text(payload))
        return Decision(answers, spec.model, *_usage_fields(meta), cached=True)

    def encode(decision: Decision) -> tuple[str, dict[str, object]]:
        return decision.answers.model_dump_json(), _usage_meta(decision)

    return _get_or_compute(
        settings.store.llm_cache_path,
        "decision",
        digest,
        lambda: decide(settings, spec, input_text, questions),
        decode,
        encode,
    )


def complete_structured_cached(
        settings: Settings,
        spec: ModelSpec,
        prompt: Prompt,
        fields: dict[str, str],
        schema: type[_Schema],
) -> tuple[_Schema, Completion]:
    """Render the prompt and return the stored reply. Call the provider only on a miss."""
    messages = prompt.messages(**fields)
    digest = key_hash(*_completion_key_parts(settings, spec, prompt.version, messages, schema_hash(schema)))
    # No lock is held across the provider call: two threads missing on one key both call, and the first stored wins.
    completion = _get_or_compute(
        settings.store.llm_cache_path,
        "completion",
        digest,
        lambda: complete_structured(settings, spec, messages, schema)[1],
        lambda payload, meta: _decode_completion(payload, meta, spec.model),
        _encode_completion,
    )
    return schema.model_validate_json(completion.text), completion


def complete_sampled(
        settings: Settings,
        spec: ModelSpec,
        prompt: Prompt,
        fields: dict[str, str],
        sample: int,
) -> Completion:
    """Render the prompt and return the stored reply for this repeat. Call the provider only on a miss."""
    messages = prompt.messages(**fields)
    digest = key_hash(*_completion_key_parts(settings, spec, prompt.version, messages, sample))
    return _get_or_compute(
        settings.store.llm_cache_path,
        "sample",
        digest,
        lambda: complete(settings, spec, messages),
        lambda payload, meta: _decode_completion(payload, meta, spec.model),
        _encode_completion,
    )


def rerank_cached(
        settings: Settings,
        model: str,
        top_n: int,
        query: str,
        documents: list[str],
        compute: Callable[[], tuple[dict[str, object], float]],
) -> tuple[dict[str, object], float, bool]:
    """Return `(body, latency_s, cached)` for a rerank request."""
    digest = key_hash(model, top_n, query, documents)

    def run() -> tuple[dict[str, object], float, bool]:
        body, latency_s = compute()
        return body, latency_s, False

    def decode(payload: bytes | str, meta: dict[str, object]) -> tuple[dict[str, object], float, bool]:
        return json.loads(_as_text(payload)), float(meta["latency_s"]), True  # type: ignore[arg-type]

    def encode(result: tuple[dict[str, object], float, bool]) -> tuple[str, dict[str, object]]:
        body, latency_s, _cached = result
        return json.dumps(body, ensure_ascii=False), {"latency_s": latency_s}

    return _get_or_compute(settings.store.llm_cache_path, "rerank", digest, run, decode, encode)


def embed_query_cached(settings: Settings, client: OpenAI, text: str) -> QueryEmbedding:
    """The stored vector for this text, or embed it and store it."""
    model = settings.embedder.model
    digest = key_hash(model, DENSE_DIMENSIONS, text)

    def compute() -> QueryEmbedding:
        started = time.perf_counter()
        vectors, usage = embed_texts(client, [text], model=model, max_retries=settings.models.defaults.max_retries)
        return QueryEmbedding(vector=vectors[0], usage=usage, latency_s=time.perf_counter() - started, cached=False)

    def decode(payload: bytes | str, meta: dict[str, object]) -> QueryEmbedding:
        raw = payload if isinstance(payload, bytes) else payload.encode("latin1")
        usage = EmbeddingUsage(model=model, requests=1, tokens=int(meta["tokens"]))  # type: ignore[arg-type]
        return QueryEmbedding(
            vector=array("d", raw).tolist(),
            usage=usage,
            latency_s=float(meta["latency_s"]),  # type: ignore[arg-type]
            cached=True,
        )

    def encode(embedding: QueryEmbedding) -> tuple[bytes, dict[str, object]]:
        return array("d", embedding.vector).tobytes(), {
            "tokens": embedding.usage.tokens,
            "latency_s": embedding.latency_s,
        }

    return _get_or_compute(settings.store.llm_cache_path, "embedding", digest, compute, decode, encode)


def _get_or_compute(
        path: Path,
        kind: str,
        digest: str,
        compute: Callable[[], _T],
        decode: Callable[[bytes | str, dict[str, object]], _T],
        encode: Callable[[_T], tuple[bytes | str, dict[str, object]]],
) -> _T:
    hit = _read_entry(path, kind, digest)
    if hit is not None:
        return decode(*hit)
    value = compute()
    payload, meta = encode(value)
    _store_entry(path, kind, digest, payload, meta)
    return value


def _read_entry(path: Path, kind: str, digest: str) -> tuple[bytes | str, dict[str, object]] | None:
    if not path.exists():
        return None
    with _LOCK, _open_read_only(path) as connection:
        row = connection.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'cache'").fetchone()
        if row is None:
            return None
        hit = connection.execute(
            "SELECT payload, meta FROM cache WHERE kind = ? AND key_hash = ?",
            (kind, digest),
        ).fetchone()
    if hit is None:
        return None
    return hit[0], json.loads(hit[1])


def _store_entry(path: Path, kind: str, digest: str, payload: bytes | str, meta: dict[str, object]) -> None:
    with _LOCK, _open_creating_table(path) as connection:
        connection.execute(
            "INSERT OR IGNORE INTO cache (kind, key_hash, payload, meta) VALUES (?, ?, ?, ?)",
            (kind, digest, payload, json.dumps(meta, ensure_ascii=False)),
        )


@contextmanager
def _open_read_only(path: Path) -> Iterator[sqlite3.Connection]:
    connection = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True, timeout=30)
    try:
        yield connection
    finally:
        connection.close()


@contextmanager
def _open_creating_table(path: Path) -> Iterator[sqlite3.Connection]:
    path.parent.mkdir(parents=True, exist_ok=True)
    resolved = path.resolve()
    existed = resolved.exists()
    connection = sqlite3.connect(path, timeout=30)
    try:
        ino = resolved.stat().st_ino
        if not existed or _INITIALIZED_INODES.get(resolved) != ino:
            connection.execute(_CACHE_DDL)
            _INITIALIZED_INODES[resolved] = ino
        yield connection
        connection.commit()
    finally:
        connection.close()
