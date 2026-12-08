"""Heuristic QC: flags that say what may be wrong with a chunk.

A flag changes nothing by itself. It is stored with the chunk in every build, and with ingest.s1 on, S1 repair
judges the flagged chunks. Thresholds were set in one pass over a 3,000-page sample and are not tuned further.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Mapping, Set
from dataclasses import replace
from typing import get_args

import numpy as np

from s1rag.ingest.chunk import Chunk, token_count
from s1rag.schemas import QcFlag

SHORT_TOKENS = 60
# Share of a chunk's characters that sit in cells or list items that are a link and nothing else.
LINK_HEAVY_RATIO = 0.5
# Share of a chunk's lines that list links the way a navbox row does: "A \| B \| C".
NAVBOX_LINE_RATIO = 0.5
NAVIGATION_SECTION = "Navigation"
# Two chunks are near-duplicates when their 64-bit simhashes differ in at most this many bits.
NEAR_DUPLICATE_BITS = 3
_SIMHASH_BANDS = 4
_BAND_BITS = 64 // _SIMHASH_BANDS

_FLAG_ORDER: tuple[QcFlag, ...] = get_args(QcFlag)
# The wiki's own page furniture, and the banners the design names. Each pattern is a whole line.
_BANNER = re.compile(
    r"\\?\[edit(?: \| edit source| source)?\\?\]"
    r"|jump to (?:navigation|search)"
    r'|retrieved from ".*"'
    r"|advertisement"
    r"|.*\b(?:contains?|warning)\b.*\bspoilers?\b.*"
    r"|.*\bspoilers?\b.*\b(?:warning|ahead|follow)\b.*",
    re.IGNORECASE,
)
_HEADING = re.compile(r"#{1,6}\s")
_LIST_ITEM = re.compile(r"(?:[-*+]|\d+\.)\s")
_NAVBOX_SEPARATOR = r" \| "
# Markers that open a line, the pipes and semicolons that divide cells and infobox values, and emphasis.
_LINE_MARKER = re.compile(r"^\s*(?:#{1,6}|[-*+>]|\d+\.)\s+")
_ITEM_BREAK = re.compile(r"\\?\||;")
_EMPHASIS = re.compile(r"[*_`]|<[^>]+>")
_SEPARATOR_ROW = re.compile(r"[\s|:-]+")
_SENTENCE_START = re.compile(r"[a-z,;:)\]]")
# A sentence ends on its punctuation, then any closing quote, bracket, emphasis or footnote marker.
_SENTENCE_END = re.compile(r"[.!?:…](?:[\"'”’)\]*_]|<sup>.*?</sup>|\\?\[[^\]]*\\?\])*$")
_WORD = re.compile(r"\w+")

# Band number and band value -> the simhashes filed under it.
Bands = dict[tuple[int, int], list[int]]


def flag_chunks(chunks: list[Chunk], link_texts: Set[str]) -> list[Chunk]:
    """One page's chunks in page order, each with the flags its text and its neighbours raise.

    near_duplicate is not among them: it compares against every earlier page (see flag_near_duplicates).
    """
    flagged: list[Chunk] = []
    for index, chunk in enumerate(chunks):
        before = chunks[index - 1].text if index else None
        after = chunks[index + 1].text if index + 1 < len(chunks) else None
        flags = text_flags(chunk.text, chunk.section_path, link_texts)
        if split_table(chunk.text, before, after):
            flags.add("split_table")
        flagged.append(replace(chunk, qc_flags=ordered_flags(flags)))
    return flagged


def ordered_flags(flags: Set[QcFlag]) -> tuple[QcFlag, ...]:
    return tuple(flag for flag in _FLAG_ORDER if flag in flags)


def text_flags(text: str, section_path: tuple[str, ...], link_texts: Set[str]) -> set[QcFlag]:
    """The flags that depend on the chunk alone."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    body = [line for line in lines if not is_banner_line(line)]
    checks: dict[QcFlag, bool] = {
        "short": token_count(text) < SHORT_TOKENS,
        "mid_sentence": starts_mid_sentence(body) or ends_mid_sentence(body),
        "heading_only": all(_HEADING.match(line) for line in body),
        "link_heavy": link_text_ratio(body, link_texts) >= LINK_HEAVY_RATIO,
        "banner": len(body) < len(lines),
        "navbox": is_navbox(body, section_path),
    }
    return {flag for flag, raised in checks.items() if raised}


def is_banner_line(line: str) -> bool:
    """Site chrome: the wiki's edit and skip links, its footer, and spoiler or ad banners."""
    return _BANNER.fullmatch(line.strip()) is not None


def is_prose(line: str) -> bool:
    """A line of running text, not a heading, table row, list item, quote or code fence."""
    structured = line.startswith(("|", ">", "```")) or _HEADING.match(line) or _LIST_ITEM.match(line)
    return not structured and " | " not in line


def starts_mid_sentence(body: list[str]) -> bool:
    return bool(body) and is_prose(body[0]) and _SENTENCE_START.match(body[0]) is not None


def ends_mid_sentence(body: list[str]) -> bool:
    """The last line is running text of more than a few words that stops without ending a sentence.

    Short lines are left alone: speaker names, captions and one-word cells end that way on purpose.
    """
    if not body or not is_prose(body[-1]):
        return False
    return len(body[-1].split()) >= 8 and _SENTENCE_END.search(body[-1]) is None


def link_text_ratio(body: list[str], link_texts: Set[str]) -> float:
    """The share of the text that is cells, infobox values or list items made of a link and nothing else.

    Headings are left out: the page's table of contents links to each one by its own text.
    """
    items = [item for line in body if not _HEADING.match(line) for item in _items(line)]
    total = sum(len(item) for item in items)
    if total == 0:
        return 0.0
    return sum(len(item) for item in items if item in link_texts) / total


def _items(line: str) -> list[str]:
    if _SEPARATOR_ROW.fullmatch(line):
        return []
    plain = _EMPHASIS.sub("", _LINE_MARKER.sub("", line))
    items = (" ".join(item.split()) for item in _ITEM_BREAK.split(plain))
    return [item for item in items if item]


def is_navbox(body: list[str], section_path: tuple[str, ...]) -> bool:
    """A chunk of the wiki's Navigation section, or one whose rows are mostly lists of links."""
    if section_path and section_path[-1] == NAVIGATION_SECTION:
        return True
    rows = [line for line in body if not _HEADING.match(line)]
    listing = sum(_NAVBOX_SEPARATOR in line for line in rows)
    return bool(rows) and listing / len(rows) >= NAVBOX_LINE_RATIO


def split_table(text: str, before: str | None, after: str | None) -> bool:
    """A table that runs on from the chunk before, or on into the chunk after."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return False
    runs_on_from = before is not None and _in_table(lines[0]) and _in_table(_edge_line(before, last=True))
    runs_on_into = after is not None and _in_table(lines[-1]) and _in_table(_edge_line(after, last=False))
    return runs_on_from or runs_on_into


def _edge_line(text: str, *, last: bool) -> str:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return ""
    return lines[-1] if last else lines[0]


def _in_table(line: str) -> bool:
    # A window can open or close partway through a row, where the line has a cell break but no leading pipe.
    return line.startswith("|") or " | " in line


def simhash(text: str) -> int:
    """64 bits that agree for texts sharing most of their three-word runs."""
    words = _WORD.findall(text.lower())
    shingles = {" ".join(words[start: start + 3]) for start in range(max(len(words) - 2, 1))}
    digests = b"".join(hashlib.blake2b(shingle.encode("utf-8"), digest_size=8).digest() for shingle in shingles)
    bits = np.unpackbits(np.frombuffer(digests, dtype=np.uint8).reshape(-1, 8), axis=1)
    majority = bits.sum(axis=0) * 2 > len(shingles)
    return int.from_bytes(np.packbits(majority).tobytes(), "big")


def band_keys(value: int) -> list[tuple[int, int]]:
    """The hash cut into bands. Two hashes within NEAR_DUPLICATE_BITS of each other share at least one band."""
    mask = (1 << _BAND_BITS) - 1
    return [(band, (value >> (band * _BAND_BITS)) & mask) for band in range(_SIMHASH_BANDS)]


def is_near_duplicate(value: int, seen: Mapping[tuple[int, int], list[int]]) -> bool:
    return any(
        (value ^ other).bit_count() <= NEAR_DUPLICATE_BITS for key in band_keys(value) for other in seen.get(key, ())
    )


def flag_near_duplicates(chunks: list[Chunk], seen: Mapping[tuple[int, int], list[int]]) -> tuple[list[Chunk], Bands]:
    """Flag each chunk that nearly repeats an earlier page's chunk or an earlier one on this page.

    Also returns the simhashes of the chunks that were not flagged, banded, for the caller to add to `seen`.
    A near-duplicate is not added: its original already stands for it, which keeps the bands short.
    """
    flagged: list[Chunk] = []
    new: Bands = {}
    for chunk in chunks:
        value = simhash(chunk.text)
        if is_near_duplicate(value, seen) or is_near_duplicate(value, new):
            flagged.append(replace(chunk, qc_flags=ordered_flags({*chunk.qc_flags, "near_duplicate"})))
            continue
        flagged.append(chunk)
        for key in band_keys(value):
            new.setdefault(key, []).append(value)
    return flagged, new
