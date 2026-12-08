"""SQLite cache of LLM calls keyed by (model, prompt_version, temperature, reasoning_effort, input hash)."""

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

from s1rag.config import REPO_ROOT, ModelSpec, Settings
from s1rag.llm.client import Completion, complete_structured, temperature_for

_Schema = TypeVar("_Schema", bound=BaseModel)
_LOCK = threading.Lock()


@dataclass(frozen=True)
class CacheKey:
    model: str
    prompt_version: str
    temperature: float
    # SQLite treats NULLs in a primary key as distinct, so "no reasoning_effort" is stored as "".
    reasoning_effort: str
    input_hash: str


def llm_cache_path() -> Path:
    return REPO_ROOT / "s1rag/data/llm_cache.sqlite"


def input_hash(messages: list[dict[str, str]]) -> str:
    """The hash of the rendered messages. The prompt version is a separate part of the key."""
    payload = json.dumps(messages, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def cache_key(
        settings: Settings,
        spec: ModelSpec,
        prompt_version: str,
        messages: list[dict[str, str]],
) -> CacheKey:
    """The key for this call. Sampling settings are in it so a config change never serves a stale reply."""
    return CacheKey(
        model=spec.model,
        prompt_version=prompt_version,
        temperature=temperature_for(settings, spec),
        reasoning_effort=spec.reasoning_effort or "",
        input_hash=input_hash(messages),
    )


def read_cached_completion(key: CacheKey) -> Completion | None:
    """The stored completion, or None."""
    with _LOCK, _connection() as connection:
        row = connection.execute(
            """
            SELECT text, input_tokens, output_tokens
            FROM completions
            WHERE model = ?
              AND prompt_version = ?
              AND temperature = ?
              AND reasoning_effort = ?
              AND input_hash = ?
            """,
            astuple(key),
        ).fetchone()
    if row is None:
        return None
    text, input_tokens, output_tokens = row
    return Completion(
        text=text,
        model=key.model,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        # The first run already reported this call's cost. Reporting it again on a re-run would
        # bill the same provider call twice. Token counts stay, since they describe the prompt.
        cost_usd=0.0,
        latency_s=0.0,
    )


def store_completion(key: CacheKey, completion: Completion) -> None:
    """Remember one provider reply. If the key is already stored, the earlier reply is kept."""
    with _LOCK, _connection() as connection:
        connection.execute(
            """
            INSERT OR IGNORE INTO completions
            (model, prompt_version, temperature, reasoning_effort, input_hash,
             text, input_tokens, output_tokens)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (*astuple(key), completion.text, completion.input_tokens, completion.output_tokens),
        )


def complete_structured_cached(
        settings: Settings,
        spec: ModelSpec,
        prompt_version: str,
        messages: list[dict[str, str]],
        schema: type[_Schema],
) -> tuple[_Schema, Completion]:
    """Return the stored reply for this call. Call the provider, and store the reply, only on a miss."""
    key = cache_key(settings, spec, prompt_version, messages)
    stored = read_cached_completion(key)
    if stored is not None:
        return schema.model_validate_json(stored.text), stored
    # No lock is held across the provider call: that would serialize the filter's thread pool.
    # Two threads missing on one key both call the provider, and the first stored reply wins.
    parsed, completion = complete_structured(settings, spec, messages, schema)
    store_completion(key, completion)
    return parsed, completion


@contextmanager
def _connection() -> Iterator[sqlite3.Connection]:
    path = llm_cache_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path, timeout=30)
    try:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS completions
            (
                model            TEXT    NOT NULL,
                prompt_version   TEXT    NOT NULL,
                temperature      REAL    NOT NULL,
                reasoning_effort TEXT    NOT NULL,
                input_hash       TEXT    NOT NULL,
                text             TEXT    NOT NULL,
                input_tokens     INTEGER NOT NULL,
                output_tokens    INTEGER NOT NULL,
                PRIMARY KEY (model, prompt_version, temperature, reasoning_effort, input_hash)
            )
            """
        )
        yield connection
        connection.commit()
    finally:
        connection.close()
