"""One copy of each page and of each chunk text.

The wiki serves a redirect under the redirect's own URL, so the crawl saved the same page
several times. Pages also share boilerplate, such as a navbox, that chunks to identical text.
"""

from __future__ import annotations

import hashlib
from collections.abc import Set

from s1rag.ingest.chunk import Chunk, link_neighbors


def canonical_pages(canonical_of: dict[str, str | None]) -> set[str]:
    """One saved URL per page, given each saved URL's canonical URL in crawl order.

    A page is indexed under its canonical URL when that URL was saved, and under the first
    saved URL that names it otherwise.
    """
    kept: dict[str, str] = {}
    for url in canonical_of:
        canonical = _end_of_chain(url, canonical_of)
        if canonical in canonical_of:
            kept[canonical] = canonical
        else:
            kept.setdefault(canonical, url)
    return set(kept.values())


def _end_of_chain(url: str, canonical_of: dict[str, str | None]) -> str:
    """Follow canonical URLs through saved pages. A page renamed during the crawl leaves a chain."""
    visited = {url}
    while True:
        target = canonical_of[url] or url
        # Two pages that name each other each end at themselves, so neither is dropped.
        if target not in canonical_of or target in visited:
            return target
        visited.add(target)
        url = target


def text_key(text: str) -> bytes:
    """A digest in place of the text, so a build does not hold every chunk text in memory."""
    return hashlib.blake2b(text.encode("utf-8"), digest_size=16).digest()


def first_copies(chunks: list[Chunk], seen: Set[bytes]) -> list[Chunk]:
    """One page's chunks, minus texts in `seen` or repeated on the page, linked to each other."""
    kept: list[Chunk] = []
    keys: set[bytes] = set()
    for chunk in chunks:
        key = text_key(chunk.text)
        if key not in seen and key not in keys:
            keys.add(key)
            kept.append(chunk)
    return link_neighbors(kept)
