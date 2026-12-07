"""trafilatura extraction to Markdown, keeping infoboxes as tables."""

from __future__ import annotations

import re
from html import unescape

import trafilatura

from s1rag.ingest.snapshot import normalize_url

# A regex, not a parser: the build reads this one tag from every saved page before it extracts any.
_CANONICAL_LINK = re.compile(rb"<link\b[^>]*\brel=[\"']canonical[\"'][^>]*>", re.IGNORECASE)
_HREF = re.compile(rb"\bhref=[\"']([^\"']+)[\"']", re.IGNORECASE)


def extract_markdown(html: bytes, url: str | None = None) -> str | None:
    """Main-content Markdown for one saved page, or None if nothing was extracted."""
    return trafilatura.extract(html, url=url, output_format="markdown")


def canonical_url(html: bytes, page_url: str) -> str | None:
    """The URL the page names as its canonical one, written the way the manifest writes URLs."""
    link = _CANONICAL_LINK.search(html)
    href = _HREF.search(link.group(0)) if link else None
    if href is None:
        return None
    return normalize_url(unescape(href.group(1).decode("utf-8")), page_url)
