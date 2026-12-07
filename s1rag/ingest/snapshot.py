"""Crawl once into data/snapshot/ (raw HTML on disk + manifest)."""

from __future__ import annotations

import hashlib
import json
import time
import urllib.error
import urllib.request
from collections import deque
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import Enum
from pathlib import Path
from urllib.parse import quote, urldefrag, urljoin, urlparse

from bs4 import BeautifulSoup

from s1rag.ingest import crawl_settings as cfg

HEADERS = {"User-Agent": cfg.USER_AGENT}


class FetchStatus(Enum):
    OK = "ok"
    FORBIDDEN = "forbidden"
    ERROR = "error"


@dataclass
class FetchResult:
    status: FetchStatus
    html: bytes | None = None
    final_url: str | None = None


def url_to_storage_key(url: str) -> str:
    """sha256 hex of the normalized URL; manifest maps keys back to URLs."""
    return hashlib.sha256(url.encode("utf-8")).hexdigest()


def html_path_for_url(url: str) -> Path:
    return cfg.HTML_DIR / f"{url_to_storage_key(url)}.html"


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


def url_is_excluded(url: str) -> bool:
    """True when url contains an exclude pattern from config.yaml."""
    return any(pattern in url for pattern in cfg.EXCLUDE_PATTERNS)


def should_skip_link(url: str) -> bool:
    normalized = normalize_url(url)
    if url_is_excluded(normalized):
        return True
    parsed = urlparse(normalized)
    path = parsed.path.lower()
    return (
            parsed.query != ""
            or path.endswith(cfg.SKIPPED_EXTENSIONS)
            or path.startswith(cfg.SKIPPED_PATH_PREFIXES)
            or "pagenotfound" in normalized.lower()
    )


def purge_excluded_urls(queue: deque[str], seen: set[str]) -> int:
    """Drop excluded URLs from the queue and seen set; return count removed from queue."""
    removed = 0
    kept: deque[str] = deque()
    for url in queue:
        if should_skip_link(url):
            removed += 1
            seen.discard(normalize_url(url))
            continue
        kept.append(normalize_url(url))
    queue.clear()
    queue.extend(kept)

    excluded_seen = {normalize_url(u) for u in seen if should_skip_link(u)}
    seen -= excluded_seen
    return removed


@dataclass
class RateLimitState:
    consecutive: int = 0


def parse_retry_after(headers: object) -> float | None:
    raw = headers.get("Retry-After") if headers else None
    if raw is None:
        return None
    try:
        return max(0.0, float(raw))
    except (TypeError, ValueError):
        return None


def exponential_backoff_sleep(state: RateLimitState, retry_after: float | None) -> float:
    if retry_after is not None:
        delay = retry_after
    else:
        delay = min(
            cfg.RATE_LIMIT_BACKOFF_MAX_S,
            cfg.RATE_LIMIT_BACKOFF_BASE_S * (2 ** state.consecutive),
        )
    state.consecutive += 1
    print(f"Rate limited; sleeping {delay:.2f}s (attempt {state.consecutive})")
    time.sleep(delay)
    return delay


def pace_after_page(page_started_at: float) -> None:
    elapsed = time.monotonic() - page_started_at
    remaining = cfg.MIN_REQUEST_INTERVAL_S - elapsed
    if remaining > 0:
        time.sleep(remaining)


def fetch_page_bytes(url: str, rate_state: RateLimitState) -> FetchResult:
    for attempt in range(cfg.MAX_RATE_LIMIT_RETRIES + 1):
        req = urllib.request.Request(url=url, headers=HEADERS)
        try:
            with urllib.request.urlopen(req, timeout=cfg.REQUEST_TIMEOUT_S) as page:
                if "text/html" not in page.headers.get("Content-Type", ""):
                    rate_state.consecutive = 0
                    return FetchResult(FetchStatus.ERROR)
                rate_state.consecutive = 0
                return FetchResult(
                    FetchStatus.OK,
                    html=page.read(),
                    final_url=page.geturl(),
                )
        except urllib.error.HTTPError as exc:
            if exc.code in (403, 404):
                return FetchResult(FetchStatus.FORBIDDEN)
            if exc.code in cfg.RATE_LIMIT_HTTP_CODES and attempt < cfg.MAX_RATE_LIMIT_RETRIES:
                exponential_backoff_sleep(rate_state, parse_retry_after(exc.headers))
                continue
            print(f"Error: {url} -> HTTP {exc.code}")
            return FetchResult(FetchStatus.ERROR)
        except Exception as exc:
            print(f"Error: {url} -> {exc}")
            return FetchResult(FetchStatus.ERROR)
    print(f"Error: {url} -> exceeded rate-limit retries")
    return FetchResult(FetchStatus.ERROR)


def is_not_found_page(soup: BeautifulSoup) -> bool:
    return soup.title is not None and "not found" in soup.title.get_text().lower()


def extract_links(soup: BeautifulSoup, page_url: str, base_url: str) -> Iterator[str]:
    for anchor in soup.find_all("a", href=True):
        link = normalize_url(anchor["href"], page_url)
        if is_same_site(link, base_url) and not should_skip_link(link):
            yield link


def append_manifest(record: dict) -> None:
    cfg.MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    with cfg.MANIFEST_PATH.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def load_forbidden_urls() -> set[str]:
    if not cfg.FORBIDDEN_URLS_PATH.is_file():
        return set()
    lines = cfg.FORBIDDEN_URLS_PATH.read_text(encoding="utf-8").splitlines()
    return {normalize_url(line.strip()) for line in lines if line.strip()}


def record_forbidden_url(url: str, forbidden: set[str]) -> None:
    url = normalize_url(url)
    if url in forbidden:
        return
    forbidden.add(url)
    cfg.FORBIDDEN_URLS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with cfg.FORBIDDEN_URLS_PATH.open("a", encoding="utf-8") as fh:
        fh.write(url + "\n")


def reconcile_manifest() -> None:
    """Drop junk requests and excluded stored pages.

    A missing source_role is filled with the primary role. An existing role,
    including distractor, is left as stored. HTML is deleted only when final_url
    is excluded and no kept row uses that file.
    """
    if not cfg.MANIFEST_PATH.is_file():
        return
    kept_lines: list[str] = []
    kept_files: set[str] = set()
    excluded_files: set[Path] = set()
    changed = False
    dropped = 0
    for line in cfg.MANIFEST_PATH.open(encoding="utf-8"):
        stripped = line.strip()
        if not stripped:
            continue
        row = json.loads(stripped)
        final_url = normalize_url(row["final_url"])
        request_url = normalize_url(row.get("url") or final_url)
        page_path = html_path_for_url(final_url)
        if url_is_excluded(final_url):
            excluded_files.add(page_path)
            dropped += 1
            changed = True
            continue
        if request_url != final_url and url_is_excluded(request_url):
            dropped += 1
            changed = True
            continue
        if not row.get("source_role"):
            row["source_role"] = cfg.PRIMARY_ROLE
            stripped = json.dumps(row, ensure_ascii=False)
            changed = True
        kept_lines.append(stripped + "\n")
        kept_files.add(page_path.name)
        recorded = row.get("file")
        if isinstance(recorded, str):
            kept_files.add(recorded)
    deleted = 0
    for path in excluded_files:
        if path.name in kept_files or not path.is_file():
            continue
        path.unlink()
        deleted += 1
    if changed:
        tmp_path = cfg.MANIFEST_PATH.with_name(cfg.MANIFEST_PATH.name + ".tmp")
        tmp_path.write_text("".join(kept_lines), encoding="utf-8")
        tmp_path.replace(cfg.MANIFEST_PATH)
    if dropped or deleted:
        print(f"Manifest reconcile: dropped {dropped} row(s), deleted {deleted} HTML file(s)")


def record_snapshot() -> None:
    """Write the snapshot date, sources, and index path next to the manifest."""
    cfg.SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "snapshot_date": cfg.SNAPSHOT_DATE,
        "qdrant_path": str(cfg.QDRANT_PATH),
        "sources": [
            {
                "name": source.name,
                "seeds": list(source.seeds),
                "role": source.role,
                "max_pages": source.max_pages,
            }
            for source in cfg.SOURCES
        ],
    }
    path = cfg.SNAPSHOT_DIR / "snapshot.json"
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def iter_snapshot_pages() -> Iterator[tuple[str, Path]]:
    """Yield (final_url, html_path) for manifest rows whose HTML file exists."""
    if not cfg.MANIFEST_PATH.is_file():
        return
    seen: set[str] = set()
    with cfg.MANIFEST_PATH.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            final_url = normalize_url(row["final_url"])
            if final_url in seen:
                continue
            seen.add(final_url)
            html_path = html_path_for_url(final_url)
            if not html_path.is_file():
                continue
            yield final_url, html_path


def urls_with_saved_html() -> set[str]:
    return {final_url for final_url, _html_path in iter_snapshot_pages()}


def save_crawl_queue_state(base_url: str, queue: deque[str], seen: set[str]) -> None:
    cfg.CRAWL_QUEUE_STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "base_url": base_url,
        "queue": list(queue),
        "seen": sorted(seen),
        "updated_at": datetime.now(UTC).isoformat(),
    }
    tmp_path = cfg.CRAWL_QUEUE_STATE_PATH.with_suffix(".tmp")
    tmp_path.write_text(json.dumps(payload), encoding="utf-8")
    tmp_path.replace(cfg.CRAWL_QUEUE_STATE_PATH)


def load_crawl_queue_state(base_url: str) -> tuple[deque[str], set[str]] | None:
    path = cfg.CRAWL_QUEUE_STATE_PATH
    if not path.is_file():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    if normalize_url(payload.get("base_url", "")) != base_url:
        return None
    return deque(payload["queue"]), set(payload["seen"])


def clear_crawl_queue_state() -> None:
    cfg.CRAWL_QUEUE_STATE_PATH.unlink(missing_ok=True)
    cfg.CRAWL_QUEUE_STATE_PATH.with_suffix(".tmp").unlink(missing_ok=True)


def rebuild_queue_from_saved_html(
        base_url: str,
        saved_urls: set[str],
) -> tuple[deque[str], set[str]]:
    seen = set(saved_urls)
    queue: deque[str] = deque()
    for url in sorted(saved_urls):
        path = html_path_for_url(url)
        if not path.is_file():
            continue
        soup = BeautifulSoup(path.read_bytes(), "html.parser")
        for link in extract_links(soup, url, base_url):
            if link not in seen:
                seen.add(link)
                queue.append(link)
    return queue, seen


def enqueue_links_from_disk(
        url: str,
        base_url: str,
        queue: deque[str],
        seen: set[str],
) -> None:
    path = html_path_for_url(url)
    if not path.is_file():
        return
    soup = BeautifulSoup(path.read_bytes(), "html.parser")
    for link in extract_links(soup, url, base_url):
        if link not in seen:
            seen.add(link)
            queue.append(link)


def write_html(url: str, html: bytes) -> Path:
    cfg.HTML_DIR.mkdir(parents=True, exist_ok=True)
    path = html_path_for_url(url)
    path.write_bytes(html)
    return path


@dataclass
class CrawlStats:
    saved: int = 0
    skipped_existing: int = 0
    skipped_forbidden: int = 0
    fetch_errors: int = 0
    not_found: int = 0


def crawl_and_save(
        base_url: str,
        source_role: str = cfg.PRIMARY_ROLE,
        max_pages: int | None = None,
) -> CrawlStats:
    """
    Breadth-first crawl with HTML on disk as the resume boundary.

    HTML on disk marks completed pages. crawl_queue.json restores the BFS
    frontier on restart (fallback: rebuild from saved HTML if no queue file).
    """
    base_url = normalize_url(base_url)
    stats = CrawlStats()
    rate_state = RateLimitState()
    forbidden = load_forbidden_urls()
    saved_urls = urls_with_saved_html()

    loaded_queue = load_crawl_queue_state(base_url)
    if loaded_queue is not None:
        queue, seen = loaded_queue
        print(
            f"Resumed queue file: queue={len(queue)} seen={len(seen)} "
            f"html={len(saved_urls)} forbidden={len(forbidden)}"
        )
    elif saved_urls:
        queue, seen = rebuild_queue_from_saved_html(base_url, saved_urls)
        print(
            f"Rebuilt queue from HTML: queue={len(queue)} seen={len(seen)} "
            f"html={len(saved_urls)} forbidden={len(forbidden)}"
        )
    else:
        queue = deque([base_url])
        seen = {base_url}
        print(f"Starting fresh crawl from {base_url}")

    removed = purge_excluded_urls(queue, seen)
    if removed:
        print(f"Purged {removed} excluded URL(s) from queue on startup")
        save_crawl_queue_state(base_url, queue, seen)

    if base_url not in seen and base_url not in forbidden:
        seen.add(base_url)
        if not html_path_for_url(base_url).is_file():
            queue.appendleft(base_url)

    saved_count = len(saved_urls)
    pages_this_run = 0
    loop_iterations = 0

    def maybe_persist_queue() -> None:
        if cfg.CRAWL_STATE_SAVE_EVERY <= 0:
            return
        if loop_iterations % cfg.CRAWL_STATE_SAVE_EVERY != 0:
            return
        save_crawl_queue_state(base_url, queue, seen)

    try:
        while queue and (max_pages is None or pages_this_run < max_pages):
            loop_iterations += 1
            url = normalize_url(queue.popleft())

            if url in forbidden:
                stats.skipped_forbidden += 1
                maybe_persist_queue()
                continue

            if should_skip_link(url):
                seen.add(url)
                maybe_persist_queue()
                continue

            if html_path_for_url(url).is_file():
                stats.skipped_existing += 1
                if url not in saved_urls:
                    saved_urls.add(url)
                enqueue_links_from_disk(url, base_url, queue, seen)
                maybe_persist_queue()
                continue

            page_started_at = time.monotonic()
            result = fetch_page_bytes(url, rate_state)

            if result.status is FetchStatus.FORBIDDEN:
                record_forbidden_url(url, forbidden)
                stats.skipped_forbidden += 1
                seen.add(url)
                pace_after_page(page_started_at)
                maybe_persist_queue()
                continue

            if (
                    result.status is not FetchStatus.OK
                    or result.html is None
                    or result.final_url is None
            ):
                stats.fetch_errors += 1
                pace_after_page(page_started_at)
                maybe_persist_queue()
                continue

            html_bytes = result.html
            final_url = normalize_url(result.final_url)

            if final_url != url:
                if (
                    not is_same_site(final_url, base_url)
                        or should_skip_link(final_url)
                        or final_url in forbidden
                        or html_path_for_url(final_url).is_file()
                ):
                    pace_after_page(page_started_at)
                    maybe_persist_queue()
                    continue

            if html_path_for_url(final_url).is_file():
                stats.skipped_existing += 1
                enqueue_links_from_disk(final_url, base_url, queue, seen)
                pace_after_page(page_started_at)
                maybe_persist_queue()
                continue

            soup = BeautifulSoup(html_bytes, "html.parser")
            if is_not_found_page(soup):
                record_forbidden_url(final_url, forbidden)
                stats.not_found += 1
                stats.skipped_forbidden += 1
                seen.add(final_url)
                pace_after_page(page_started_at)
                maybe_persist_queue()
                continue

            path = write_html(final_url, html_bytes)
            append_manifest(
                {
                    "url": url,
                    "final_url": final_url,
                    "file": path.name,
                    "storage_key": url_to_storage_key(final_url),
                    "size_bytes": len(html_bytes),
                    "fetched_at": datetime.now(UTC).isoformat(),
                    "source_role": source_role,
                }
            )
            saved_urls.add(final_url)
            stats.saved += 1
            saved_count += 1
            pages_this_run += 1
            seen.add(final_url)
            print(f"[{len(queue)}] {final_url} -> {path.name} ({len(html_bytes)} bytes)")

            for link in extract_links(soup, final_url, base_url):
                if link not in seen and link not in forbidden:
                    seen.add(link)
                    queue.append(link)

            pace_after_page(page_started_at)
            maybe_persist_queue()
    finally:
        if queue:
            save_crawl_queue_state(base_url, queue, seen)
        else:
            clear_crawl_queue_state()

    print(
        f"\nDone. saved={stats.saved} skipped_existing={stats.skipped_existing} "
        f"skipped_forbidden={stats.skipped_forbidden} errors={stats.fetch_errors} "
        f"not_found={stats.not_found} queue_left={len(queue)}"
    )
    return stats


def write_url_catalog_from_manifest(base_url_key: str) -> Path:
    urls: list[str] = []
    seen: set[str] = set()
    with cfg.MANIFEST_PATH.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            final = normalize_url(row["final_url"])
            if should_skip_link(final):
                continue
            if final not in seen:
                seen.add(final)
                urls.append(final)
    catalog: dict[str, list[str]] = {}
    if cfg.URL_CATALOG_PATH.is_file():
        loaded = json.loads(cfg.URL_CATALOG_PATH.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            catalog = loaded
    catalog[base_url_key] = urls
    cfg.URL_CATALOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    cfg.URL_CATALOG_PATH.write_text(json.dumps(catalog, indent=2), encoding="utf-8")
    return cfg.URL_CATALOG_PATH


def run_snapshot() -> Path:
    cfg.SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
    record_snapshot()
    reconcile_manifest()
    for source in cfg.SOURCES:
        for seed in source.seeds:
            crawl_and_save(seed, source_role=source.role, max_pages=source.max_pages)
            if cfg.WRITE_URL_CATALOG and cfg.MANIFEST_PATH.is_file():
                write_url_catalog_from_manifest(normalize_url(seed))
    return cfg.MANIFEST_PATH


def load_url_catalog() -> dict[str, list[str]]:
    return json.loads(cfg.URL_CATALOG_PATH.read_text(encoding="utf-8"))
