"""Shared fixtures for the query pipeline tests."""

from __future__ import annotations

from s1rag.config import Settings
from s1rag.pipeline.rerank import RerankedChunk
from s1rag.pipeline.retrieve import RetrievedChunk


def settings_with_fake_keys() -> Settings:
    """config.yaml with made-up keys, so no test reads the developer's .env."""
    return Settings(openai_api_key="openai-test-key", openrouter_api_key="openrouter-test-key")


def chunk(name: str, *, section_path: tuple[str, ...] = ("Page",), source_role: str = "primary") -> RetrievedChunk:
    return RetrievedChunk(
        id=name,
        score=0.5,
        text=f"text of {name}",
        url=f"https://gta.wiki/w/{name}",
        section_path=section_path,
        position=0,
        prev_id=None,
        next_id=None,
        source_role=source_role,
    )


def reranked(*names: str) -> list[RerankedChunk]:
    """Chunks in rank order with falling relevance: 0.9, 0.8, ..."""
    return [RerankedChunk(chunk(name), round(0.9 - 0.1 * rank, 1)) for rank, name in enumerate(names)]
