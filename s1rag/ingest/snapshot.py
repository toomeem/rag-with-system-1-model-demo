"""Crawl once into data/snapshot/ (gzip HTML + manifest with source role)."""

from __future__ import annotations

import concurrent.futures
import json
import time
import urllib.request
from collections import deque
from collections.abc import Iterator
from pathlib import Path
from urllib.parse import quote, urldefrag, urljoin, urlparse

from bs4 import BeautifulSoup

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_URLS_PATH = PACKAGE_ROOT / "data" / "urls.json"

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/58.0.3029.110 Safari/537.36 Edge/16.16299"
    ),
}

REQUEST_TIMEOUT_SECONDS = 30
MAX_THREAD_COUNT = 10
SKIPPED_EXTENSIONS = (
    ".pdf",
    ".ashx",
    ".jpg",
    ".jpeg",
    ".png",
    ".gif",
    ".svg",
    ".webp",
    ".ico",
    ".css",
    ".js",
    ".zip",
    ".mp3",
    ".mp4",
    ".webm",
)
SKIPPED_PATH_PREFIXES = ("/login",)


def normalize_url(url: str, parent_url: str | None = None) -> str:
    if parent_url:
        url = urljoin(parent_url, url)
    url, _ = urldefrag(url)
    url = quote(url, safe=":/?&=%+@!$'()*,;~")
    if urlparse(url).path == "":
        url += "/"
    return url


def is_same_site(url: str, base_url: str) -> bool:
    parsed = urlparse(url)
    return parsed.scheme in ("http", "https") and parsed.netloc.lower() == urlparse(
        base_url
    ).netloc.lower()


def should_skip(url: str) -> bool:
    parsed = urlparse(url)
    path = parsed.path.lower()
    return (
            parsed.query != ""
            or path.endswith(SKIPPED_EXTENSIONS)
            or path.startswith(SKIPPED_PATH_PREFIXES)
            or "pagenotfound" in url.lower()
    )


def fetch_page(url: str) -> tuple[str, str] | None:
    req = urllib.request.Request(url=url, headers=HEADERS)
    try:
        with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT_SECONDS) as page:
            if "text/html" not in page.headers.get("Content-Type", ""):
                return None
            print(page.geturl())
            html = page.read().decode("utf-8", errors="ignore")
            return html, page.geturl()
    except Exception as exc:
        print(f"Error: {url} -> {exc}")
        return None


def is_not_found_page(soup: BeautifulSoup) -> bool:
    return soup.title is not None and "not found" in soup.title.get_text().lower()


def extract_links(soup: BeautifulSoup, page_url: str, base_url: str) -> Iterator[str]:
    for anchor in soup.find_all("a", href=True):
        link = normalize_url(anchor["href"], page_url)
        if is_same_site(link, base_url) and not should_skip(link):
            yield link


def collect_urls(base_url: str, max_pages: int | None = None) -> list[str]:
    print(f"Collecting URLs for {base_url}...")
    start_url = normalize_url(base_url)
    queue = deque([start_url])
    seen = {start_url}
    visited: set[str] = set()
    visited_urls: list[str] = []

    while queue and (max_pages is None or len(visited_urls) < max_pages):
        url = queue.popleft()
        if url in visited:
            continue
        result = fetch_page(url)
        if result is None:
            continue
        html, final_url = result
        final_url = normalize_url(final_url)
        if final_url != url:
            if (
                    not is_same_site(final_url, base_url)
                    or should_skip(final_url)
                    or final_url in visited
            ):
                continue
            seen.add(final_url)
        soup = BeautifulSoup(html, "html.parser")
        if is_not_found_page(soup):
            continue
        visited.add(final_url)
        visited_urls.append(final_url)
        print(f"[{len(visited_urls)}] {final_url}")
        for link in extract_links(soup, final_url, base_url):
            if link not in seen:
                seen.add(link)
                queue.append(link)

    return visited_urls


def discover_urls(
        base_urls: list[str],
        *,
        max_pages: int | None = None,
        max_threads: int = MAX_THREAD_COUNT,
) -> dict[str, list[str]]:
    """Breadth-first same-site URL discovery from one or more seed URLs."""
    start = time.time()
    thread_count = min(max_threads, len(base_urls))
    with concurrent.futures.ThreadPoolExecutor(max_workers=thread_count) as executor:
        results = list(executor.map(lambda u: collect_urls(u, max_pages), base_urls))
    catalog = dict(zip(base_urls, results, strict=True))
    total = sum(len(urls) for urls in catalog.values())
    print(f"\nTotal URLs: {total}")
    print(f"\nTime taken: {time.time() - start:.2f} seconds")
    return catalog


def write_url_catalog(catalog: dict[str, list[str]], path: Path = DEFAULT_URLS_PATH) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(catalog, indent=2), encoding="utf-8")
    return path


def load_url_catalog(path: Path = DEFAULT_URLS_PATH) -> dict[str, list[str]]:
    return json.loads(path.read_text(encoding="utf-8"))


def run_discover(
        base_urls: list[str],
        output: Path = DEFAULT_URLS_PATH,
        max_pages: int | None = None,
) -> Path:
    catalog = discover_urls(base_urls, max_pages=max_pages)
    return write_url_catalog(catalog, output)
