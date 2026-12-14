"""Read-only access to the frozen HTML snapshot and manifest under data/snapshot/."""

from __future__ import annotations

import hashlib
from collections.abc import Iterator
from pathlib import Path
from urllib.parse import quote, urldefrag, urljoin, urlparse

from s1rag.jsonl import read_jsonl

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT_DIR = PACKAGE_ROOT / "data" / "snapshot"
HTML_DIR = SNAPSHOT_DIR / "html"
MANIFEST_PATH = SNAPSHOT_DIR / "manifest.jsonl"


def url_to_storage_key(url: str) -> str:
    """sha256 hex of the normalized URL; manifest maps keys back to URLs."""
    return hashlib.sha256(url.encode("utf-8")).hexdigest()


def html_path_for_url(url: str) -> Path:
    return HTML_DIR / f"{url_to_storage_key(url)}.html"


def normalize_url(url: str, parent_url: str | None = None) -> str:
    if parent_url:
        url = urljoin(parent_url, url)
    url, _ = urldefrag(url)
    url = quote(url, safe=":/?&=%+@!$'()*,;~")
    if urlparse(url).path == "":
        url += "/"
    return url


def iter_snapshot_pages() -> Iterator[tuple[str, Path]]:
    """Yield (final_url, html_path) for manifest rows whose HTML file exists."""
    seen: set[str] = set()
    for row in read_jsonl(MANIFEST_PATH):
        final_url = normalize_url(row["final_url"])
        if final_url in seen:
            continue
        seen.add(final_url)
        html_path = html_path_for_url(final_url)
        if html_path.is_file():
            yield final_url, html_path


def roles_by_url() -> dict[str, str | None]:
    roles: dict[str, str | None] = {}
    for row in read_jsonl(MANIFEST_PATH):
        final_url = normalize_url(row["final_url"])
        role = row.get("source_role") or None
        if final_url not in roles or roles[final_url] is None:
            roles[final_url] = role
    return roles
