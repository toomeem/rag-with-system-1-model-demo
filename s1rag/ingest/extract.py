"""trafilatura extraction to Markdown, keeping infoboxes as tables."""

from __future__ import annotations

import re
from dataclasses import dataclass
from html import unescape

import trafilatura
from lxml.html import HtmlElement

from s1rag.ingest.snapshot import normalize_url

# A regex, not a parser: the build reads this one tag from every saved page before it extracts any.
_CANONICAL_LINK = re.compile(rb"<link\b[^>]*\brel=[\"']canonical[\"'][^>]*>", re.IGNORECASE)
_HREF = re.compile(rb"\bhref=[\"']([^\"']+)[\"']", re.IGNORECASE)


def _has_class(name: str) -> str:
    return f'contains(concat(" ", normalize-space(@class), " "), " {name} ")'


# The wiki ships each infobox's and navbox's template data as hidden JSON next to the rendered box.
# Extracted, it was about one chunk in seven, nearly identical across thousands of pages.
_DATA_DUMPS = f'//pre[{_has_class("infobox-json")} or {_has_class("navbox-json")}]'
_INFOBOXES = f'//div[{_has_class("infobox-root")}]'
_INFOBOX_TITLE = f'.//div[{_has_class("infobox-title")}]'
_INFOBOX_SUBTITLE = f'.//div[{_has_class("infobox-subtitle")}]'
_INFOBOX_ENTRIES = f'.//div[{_has_class("infobox-header")} or {_has_class("infobox-row-container")}]'
_ROW_LABEL = f'./div[{_has_class("infobox-row-label")}]'
_ROW_VALUE = f'./div[{_has_class("infobox-row-value")}]'
_CELL_BREAKS = ("br", "li", "p")
# Private-use character: marks where a line break was, so it can't collide with page text.
_BREAK_MARK = ""


@dataclass(frozen=True)
class ExtractedPage:
    markdown: str
    # The Markdown keeps no links, and heuristic QC measures how much of a chunk is link text.
    link_texts: frozenset[str]


def extract_page(html: bytes, url: str | None = None) -> ExtractedPage | None:
    """Main-content Markdown and the page's link texts, or None if nothing was extracted."""
    tree = trafilatura.load_html(html)
    if tree is None:
        return None
    _remove_data_dumps(tree)
    # Read before the infoboxes are rewritten as tables, which keeps their text and drops their links.
    links = link_texts(tree)
    _replace_infoboxes_with_tables(tree)
    markdown = trafilatura.extract(tree, url=url, output_format="markdown")
    return None if markdown is None else ExtractedPage(markdown, links)


def extract_markdown(html: bytes, url: str | None = None) -> str | None:
    """Main-content Markdown for one saved page, or None if nothing was extracted."""
    page = extract_page(html, url)
    return None if page is None else page.markdown


def link_texts(tree: HtmlElement) -> frozenset[str]:
    """The text of every link, with runs of whitespace as one space."""
    texts = (" ".join(link.text_content().split()) for link in tree.iter("a"))
    return frozenset(text for text in texts if text)


def _remove_data_dumps(tree: HtmlElement) -> None:
    for dump in tree.xpath(_DATA_DUMPS):
        dump.drop_tree()


def _replace_infoboxes_with_tables(tree: HtmlElement) -> None:
    # trafilatura drops the rendered infobox's divs once the JSON dump beside it is gone.
    for infobox in tree.xpath(_INFOBOXES):
        parent = infobox.getparent()
        if parent is not None:
            parent.replace(infobox, infobox_table(infobox))


def infobox_table(infobox: HtmlElement) -> HtmlElement:
    """A two-column table: title and subtitle, then each group header and label/value row."""
    table = infobox.makeelement("table", {})
    for label, value in infobox_rows(infobox):
        row = table.makeelement("tr", {})
        for text in (label, value):
            cell = row.makeelement("td", {})
            cell.text = text
            row.append(cell)
        table.append(row)
    return table


def infobox_rows(infobox: HtmlElement) -> list[tuple[str, str]]:
    """Label/value pairs in page order. A group header with no rows under it is left out."""
    title = _first_text(infobox, _INFOBOX_TITLE)
    subtitle = _first_text(infobox, _INFOBOX_SUBTITLE)
    rows = [(title, subtitle)] if title or subtitle else []
    header: str | None = None
    for entry in infobox.xpath(_INFOBOX_ENTRIES):
        if "infobox-header" in entry.get("class", "").split():
            header = cell_text(entry)
            continue
        if header:
            rows.append((header, ""))
            header = None
        rows.append((_first_text(entry, _ROW_LABEL), _first_text(entry, _ROW_VALUE)))
    return rows


def _first_text(element: HtmlElement, xpath: str) -> str:
    found = element.xpath(xpath)
    return cell_text(found[0]) if found else ""


def cell_text(element: HtmlElement) -> str:
    """The element's text on one line; list items and line breaks become "; "."""
    text = "".join(_text_pieces(element))
    parts = (" ".join(part.split()) for part in text.split(_BREAK_MARK))
    return "; ".join(part for part in parts if part)


def _text_pieces(element: HtmlElement) -> list[str]:
    pieces = [_BREAK_MARK] if element.tag in _CELL_BREAKS else []
    pieces.append(element.text or "")
    for child in element:
        pieces.extend(_text_pieces(child))
        pieces.append(child.tail or "")
    return pieces


def canonical_url(html: bytes, page_url: str) -> str | None:
    """The URL the page names as its canonical one, written the way the manifest writes URLs."""
    link = _CANONICAL_LINK.search(html)
    href = _HREF.search(link.group(0)) if link else None
    if href is None:
        return None
    return normalize_url(unescape(href.group(1).decode("utf-8")), page_url)
