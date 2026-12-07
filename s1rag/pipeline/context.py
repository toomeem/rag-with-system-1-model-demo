"""Assemble numbered source context from filtered chunks."""

from __future__ import annotations

from s1rag.pipeline.retrieve import RetrievedChunk

SECTION_SEPARATOR = " › "


def build_context(chunks: list[RetrievedChunk]) -> str:
    """Number the chunks from 1 in the order given. The generator cites these numbers."""
    return "\n\n".join(_source(number, chunk) for number, chunk in enumerate(chunks, start=1))


def _source(number: int, chunk: RetrievedChunk) -> str:
    # The url and section name the game and page, which the chunk text alone often does not.
    lines = [f"[{number}] {chunk.url}", SECTION_SEPARATOR.join(chunk.section_path), chunk.text]
    return "\n".join(line for line in lines if line)
