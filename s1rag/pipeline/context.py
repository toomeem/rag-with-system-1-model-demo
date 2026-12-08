"""Assemble numbered source context from filtered chunks."""

from __future__ import annotations

from s1rag.ingest.chunk import SECTION_SEPARATOR
from s1rag.pipeline.retrieve import RetrievedChunk


def build_context(chunks: list[RetrievedChunk]) -> str:
    """Number the chunks from 1 in the order given. The generator cites these numbers."""
    return "\n\n".join(f"[{number}] {passage(chunk)}" for number, chunk in enumerate(chunks, start=1))


def passage(chunk: RetrievedChunk) -> str:
    """The chunk as a model reads it: url, section, then text."""
    # The url and section name the game and page, which the chunk text alone often does not.
    lines = [chunk.url, SECTION_SEPARATOR.join(chunk.section_path), chunk.text]
    return "\n".join(line for line in lines if line)
