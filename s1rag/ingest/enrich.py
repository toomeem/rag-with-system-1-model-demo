"""S1 enrich: a one-line header for each chunk, naming the game it is about, its page and its section.

The header is embedded and reranked with the chunk. S1 picks the game; code writes the line.
"""

from __future__ import annotations

from dataclasses import replace
from urllib.parse import unquote, urlsplit

from s1rag.config import Settings
from s1rag.ingest.chunk import SECTION_SEPARATOR, Chunk, token_count
from s1rag.llm.cache import decide_cached
from s1rag.llm.client import MAX_DECISION_QUESTIONS, Decision, DecisionAnswers
from s1rag.prompts import load_decision_prompt
from s1rag.schemas import Game, GameLabel

PROMPT_VERSION = "enrich_v1"
# Chunk tokens sent in one call. The S1 model's input limit is not published, and the largest call the query
# pipeline makes, a filter call of 12 chunks, is about 5,000 tokens.
MAX_CALL_TOKENS = 8000
# How the header names each game. A chunk about no game in particular gets no game in its header.
GAME_NAMES: dict[Game, str | None] = {
    "gta_vi": "GTA VI",
    "gta_vice_city": "GTA: Vice City",
    "other_gta": "Another GTA game",
    "none": None,
}


def label_batches(chunks: list[Chunk]) -> list[list[Chunk]]:
    """The page's chunks in order, in as few calls as the question and token limits allow."""
    batches: list[list[Chunk]] = []
    tokens = 0
    for chunk in chunks:
        size = token_count(chunk.text)
        full = not batches or len(batches[-1]) == MAX_DECISION_QUESTIONS or tokens + size > MAX_CALL_TOKENS
        if full:
            batches.append([])
            tokens = 0
        batches[-1].append(chunk)
        tokens += size
    return batches


def request_game_labels(settings: Settings, chunks: list[Chunk]) -> tuple[list[GameLabel], list[Decision]]:
    """Ask S1 which game each chunk of one page is about: one choice question per chunk. Calls are cached.

    A call sees only its own batch of chunks, so a later batch of a long page has the address and the section
    paths to go on, not the page's opening.
    """
    prompt = load_decision_prompt(PROMPT_VERSION)
    (template,) = prompt.questions
    labels: list[GameLabel] = []
    decisions: list[Decision] = []
    for batch in label_batches(chunks):
        questions = [template.question(number=str(number)) for number in range(1, len(batch) + 1)]
        fields = {"url": page_url(batch[0].url), "passages": numbered_passages(batch)}
        decision = decide_cached(settings, settings.models.s1, prompt, fields, questions)
        labels += read_game_labels(decision.answers, len(batch))
        decisions.append(decision)
    return labels, decisions


def numbered_passages(chunks: list[Chunk]) -> str:
    """Each chunk under its number and section, which often names the game when the text does not."""
    passages = (
        "\n".join(line for line in (SECTION_SEPARATOR.join(chunk.section_path), chunk.text) if line)
        for chunk in chunks
    )
    return "\n\n".join(f"[{number}] {passage}" for number, passage in enumerate(passages, start=1))


def read_game_labels(answers: DecisionAnswers, count: int) -> list[GameLabel]:
    """S1's pick for each chunk, in order. A pick outside the games fails validation."""
    picks = (answers.choices[f"game_{number}"] for number in range(1, count + 1))
    return [GameLabel.model_validate({"game": pick.choice, "probabilities": pick.probabilities}) for pick in picks]


def page_url(chunk_url: str) -> str:
    return chunk_url.split("#", 1)[0]


def page_title(chunk_url: str, *, keep_subpath: bool = False) -> str:
    """The wiki's title for the page."""
    path = urlsplit(chunk_url).path
    name = path.removeprefix("/w/") if keep_subpath and path.startswith("/w/") else path.rsplit("/", 1)[-1]
    return unquote(name).replace("_", " ")


def chunk_header(game: Game, chunk: Chunk) -> str:
    """Game, page and section on one line, such as "GTA VI › Vehicles › Sports"."""
    # A page's section path starts with its title. Text above the first heading has no path.
    path = chunk.section_path or (page_title(chunk.url),)
    return SECTION_SEPARATOR.join(part for part in (GAME_NAMES[game], *path) if part)


def enrich_chunks(chunks: list[Chunk], labels: list[GameLabel]) -> list[Chunk]:
    return [
        replace(chunk, header=chunk_header(label.game, chunk)) for chunk, label in zip(chunks, labels, strict=True)
    ]


def request_enriched_chunks(settings: Settings, chunks: list[Chunk]) -> tuple[list[Chunk], list[Decision]]:
    """One page's chunks with their headers. Calls S1 (cached)."""
    labels, decisions = request_game_labels(settings, chunks)
    return enrich_chunks(chunks, labels), decisions
