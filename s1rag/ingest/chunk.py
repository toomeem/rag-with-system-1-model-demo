"""Heading-aware split (h1–h3), then 350–500 tokens with overlap; chunk metadata."""

from __future__ import annotations

import re
import uuid
from dataclasses import dataclass, replace
from urllib.parse import quote

import tiktoken
from pydantic import TypeAdapter

from s1rag.schemas import QcFlag

# text-embedding-3-large uses cl100k_base, so window sizes match what we embed.
_ENCODING_NAME = "cl100k_base"
MIN_TOKENS = 350
MAX_TOKENS = 500
OVERLAP_TOKENS = 50
# Between the parts of a section path wherever a model or a person reads one.
SECTION_SEPARATOR = " › "

_HEADING = re.compile(r"^(#{1,3})[ \t]+(.+?)\s*$")


@dataclass(frozen=True)
class Chunk:
    id: str
    text: str
    url: str
    section_path: tuple[str, ...]
    position: int
    prev_id: str | None
    next_id: str | None
    source_role: str | None
    # Set by heuristic QC (ingest/quality.py), which runs after chunking.
    qc_flags: tuple[QcFlag, ...] = ()
    # One line naming the game and section, set by S1 enrich. None in a build without ingestion S1.
    header: str | None = None

    @property
    def indexed_text(self) -> str:
        """What both vectors are made from."""
        return indexed_text(self.header, self.text)


# Converts a chunk to and from what the index and chunk_lineage store.
STORED_CHUNK = TypeAdapter(Chunk)


def chunk_payload(chunk: Chunk) -> dict[str, object]:
    """The chunk's Qdrant payload: every field but the id, which is the point's id."""
    return STORED_CHUNK.dump_python(chunk, mode="json", exclude={"id"})


def chunk_from_payload(point_id: object, payload: dict[str, object] | None) -> Chunk:
    return STORED_CHUNK.validate_python({**(payload or {}), "id": str(point_id)})


def indexed_text(header: str | None, text: str) -> str:
    """The text as it is embedded and reranked: under its header when it has one."""
    return text if header is None else f"{header}\n{text}"


def token_count(text: str) -> int:
    """Tokens as the embedder counts them."""
    return len(tiktoken.get_encoding(_ENCODING_NAME).encode_ordinary(text))


@dataclass(frozen=True)
class _Section:
    path: tuple[str, ...]
    anchor: str | None
    text: str


def chunk_markdown(markdown: str, page_url: str, source_role: str | None) -> list[Chunk]:
    """Split one page into linked chunks. Ids are stable for a url and position."""
    encoding = tiktoken.get_encoding(_ENCODING_NAME)
    drafts: list[Chunk] = []
    for section in _split_sections(markdown):
        for text in _section_pieces(section.text, encoding):
            position = len(drafts)
            drafts.append(
                Chunk(
                    id=_chunk_id(page_url, position),
                    text=text,
                    url=_chunk_url(page_url, section.anchor),
                    section_path=section.path,
                    position=position,
                    prev_id=None,
                    next_id=None,
                    source_role=source_role,
                )
            )
    return link_neighbors(drafts)


def _split_sections(markdown: str) -> list[_Section]:
    path: tuple[str, ...] = ()
    anchor: str | None = None
    buffer: list[str] = []
    sections: list[_Section] = []
    used: dict[str, int] = {}
    fenced = False

    def flush() -> None:
        text = "\n".join(buffer).strip()
        if text:
            sections.append(_Section(path, anchor, text))

    for line in markdown.splitlines():
        if line.startswith("```"):
            fenced = not fenced
            buffer.append(line)
            continue
        match = None if fenced else _HEADING.match(line)
        title = _plain_heading(match.group(2)) if match else ""
        if match is None or not title:
            buffer.append(line)
            continue
        flush()
        buffer = [line]
        level = len(match.group(1))
        path = path[: level - 1] + (title,)
        anchor = _next_anchor(title, used)
    flush()
    return sections


def _plain_heading(raw: str) -> str:
    text = re.sub(r"\s+#+\s*$", "", raw.strip())
    return text.replace("*", "").strip()


def _next_anchor(title: str, used: dict[str, int]) -> str:
    base = re.sub(r"\s+", "_", title)
    used[base] = used.get(base, 0) + 1
    if used[base] == 1:
        return base
    return f"{base}_{used[base]}"


def _section_pieces(text: str, encoding: tiktoken.Encoding) -> list[str]:
    tokens = encoding.encode_ordinary(text)
    if len(tokens) <= MAX_TOKENS:
        stripped = text.strip()
        return [stripped] if stripped else []
    pieces: list[str] = []
    start = 0
    while start < len(tokens):
        end = _window_end(tokens, start, encoding)
        piece = _decode_window(tokens, start, end, encoding)
        if piece:
            pieces.append(piece)
        if end >= len(tokens):
            break
        # Overlap has to advance; a window shorter than the overlap would spin.
        start = max(end - OVERLAP_TOKENS, start + 1)
    return pieces


def _decode_window(tokens: list[int], start: int, end: int, encoding: tiktoken.Encoding) -> str:
    """Drop edge tokens when decoding a slice retokenizes above the max."""
    while end > start:
        piece = encoding.decode(tokens[start:end]).strip()
        if len(encoding.encode_ordinary(piece)) <= MAX_TOKENS:
            return piece
        end -= 1
    return ""


def _window_end(tokens: list[int], start: int, encoding: tiktoken.Encoding) -> int:
    """End of the next window, on a paragraph break inside 350–500 when there is one."""
    last = len(tokens)
    if last - start <= MAX_TOKENS:
        return last
    floor = start + MIN_TOKENS
    hard = start + MAX_TOKENS
    raw = b"".join(encoding.decode_single_token_bytes(token) for token in tokens[floor:hard])
    cut = _cut_byte(raw)
    if cut is None:
        return hard
    return floor + _tokens_until(tokens[floor:hard], encoding, cut)


def _cut_byte(raw: bytes) -> int | None:
    paragraph = raw.rfind(b"\n\n")
    if paragraph != -1:
        return paragraph + 2
    whitespace = max(raw.rfind(b" "), raw.rfind(b"\n"), raw.rfind(b"\t"))
    if whitespace == -1:
        return None
    return whitespace + 1


def _tokens_until(tokens: list[int], encoding: tiktoken.Encoding, nbytes: int) -> int:
    total = 0
    for offset, token in enumerate(tokens):
        total += len(encoding.decode_single_token_bytes(token))
        if total >= nbytes:
            return offset + 1
    return len(tokens)


def _chunk_url(page_url: str, anchor: str | None) -> str:
    if anchor is None:
        return page_url
    return f"{page_url}#{quote(anchor)}"


def _chunk_id(page_url: str, position: int) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"{page_url}\n{position}"))


def split_chunk_id(chunk_id: str, piece: int) -> str:
    """The id of a later piece of a chunk S1 repair split. The first piece keeps the chunk's id."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"{chunk_id}\n{piece}"))


def link_neighbors(chunks: list[Chunk]) -> list[Chunk]:
    """Point prev_id and next_id at the chunks beside each one in this list."""
    linked: list[Chunk] = []
    for index, chunk in enumerate(chunks):
        previous = chunks[index - 1].id if index else None
        nxt = chunks[index + 1].id if index + 1 < len(chunks) else None
        linked.append(replace(chunk, prev_id=previous, next_id=nxt))
    return linked
