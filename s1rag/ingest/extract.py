"""trafilatura extraction to Markdown, keeping infoboxes as tables."""

from __future__ import annotations

import trafilatura


def extract_markdown(html: bytes, url: str | None = None) -> str | None:
    """Main-content Markdown for one saved page, or None if nothing was extracted."""
    return trafilatura.extract(html, url=url, output_format="markdown")
