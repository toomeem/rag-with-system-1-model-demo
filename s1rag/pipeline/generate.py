"""Citation-required generation with explicit not-covered handling."""

from __future__ import annotations

import re
from dataclasses import dataclass

from s1rag.config import ModelSpec, Settings
from s1rag.ingest.chunk import SECTION_SEPARATOR
from s1rag.llm.cache import complete_sampled
from s1rag.llm.client import Completion, complete
from s1rag.pipeline.rerank import RerankedChunk
from s1rag.pipeline.retrieve import RetrievedChunk
from s1rag.prompts import Prompt, load_prompt

PROMPT_VERSION = "generate_v1"
CLOSED_BOOK_PROMPT_VERSION = "closed_book_v1"
NOT_COVERED = "Not covered in the sources."

# [2], and [1, 4] for the generators that group their citations.
_CITATION = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")


@dataclass(frozen=True)
class Answer:
    """The generator's reply. Citations are numbers into sources, counted from 1."""

    text: str
    not_covered: bool
    citations: tuple[int, ...]
    sources: tuple[RerankedChunk, ...]


def build_context(chunks: list[RetrievedChunk]) -> str:
    """Number the chunks from 1 in the order given. The generator cites these numbers."""
    return "\n\n".join(f"[{number}] {passage(chunk)}" for number, chunk in enumerate(chunks, start=1))


def passage(chunk: RetrievedChunk) -> str:
    """The chunk as a model reads it: url, section, then text."""
    # The url and section name the game and page, which the chunk text alone often does not.
    lines = [chunk.url, SECTION_SEPARATOR.join(chunk.section_path), chunk.text]
    return "\n".join(line for line in lines if line)


def request_generation(
        settings: Settings,
        generator: ModelSpec,
        question: str,
        context: str,
        sample: int | None,
) -> Completion:
    """sample is the run's repeat number, or None for a live question (see request_sample)."""
    fields = {"question": question, "sources": context, "not_covered": NOT_COVERED}
    return request_sample(settings, generator, load_prompt(PROMPT_VERSION), fields, sample)


def request_closed_book(settings: Settings, generator: ModelSpec, question: str, sample: int | None) -> Completion:
    """Ask the generator with no sources, to see what it answers without retrieval."""
    return request_sample(settings, generator, load_prompt(CLOSED_BOOK_PROMPT_VERSION), {"question": question}, sample)


def request_sample(
        settings: Settings,
        generator: ModelSpec,
        prompt: Prompt,
        fields: dict[str, str],
        sample: int | None,
) -> Completion:
    """A run's repeat comes from the cache when one was stored; a live question (sample None) is always asked."""
    if sample is None:
        return complete(settings, generator, prompt.messages(**fields))
    return complete_sampled(settings, generator, prompt, fields, sample)


def read_answer(text: str, sources: list[RerankedChunk]) -> Answer:
    return Answer(
        text=text,
        not_covered=says_not_covered(text),
        citations=cited_sources(text, len(sources)),
        sources=tuple(sources),
    )


def says_not_covered(text: str) -> bool:
    """True when the reply opens with the not-covered sentence, with or without its period."""
    return text.strip().casefold().startswith(NOT_COVERED.rstrip(".").casefold())


def cited_sources(text: str, source_count: int) -> tuple[int, ...]:
    """Source numbers the reply cites, in order of first use.

    A bracketed number with no matching source is not a citation. Wiki text
    carries its own footnote markers, and a reply can quote them.
    """
    numbers = (int(number) for group in _CITATION.findall(text) for number in group.split(","))
    return tuple(dict.fromkeys(number for number in numbers if 1 <= number <= source_count))
