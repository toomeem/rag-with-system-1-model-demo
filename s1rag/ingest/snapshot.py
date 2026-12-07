"""Crawl once into data/snapshot/ (raw HTML on disk + manifest)."""

from __future__ import annotations

import hashlib
import json
import re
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


def _exclude_tokens(pattern: str) -> tuple[str, ...]:
    token = pattern.casefold().removeprefix("/")
    if token == "leaks":
        return ("leaks", "leaked")
    return (token,)


def _token_in_path(path: str, token: str) -> bool:
    """Match a path token. A colon marker may continue; a word may not."""
    if token.endswith(":"):
        pattern = rf"(?<![a-z0-9]){re.escape(token)}"
    else:
        pattern = rf"(?<![a-z0-9]){re.escape(token)}(?![a-z0-9])"
    return re.search(pattern, path) is not None


def url_is_excluded(url: str) -> bool:
    """True when an exclude pattern matches this URL, ignoring case.

    A slash pattern matches a path token, so "/beta" does not match Elizabeta.
    "/leaks" also matches the token leaked, not a mission title that only says Leak.
    """
    folded = url.casefold()
    path = urlparse(url).path.casefold()
    for pattern in cfg.EXCLUDE_PATTERNS:
        needle = pattern.casefold()
        if needle.startswith("?"):
            if needle in folded:
                return True
            continue
        if any(_token_in_path(path, token) for token in _exclude_tokens(pattern)):
            return True
    return False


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


def iter_manifest_rows() -> Iterator[dict]:
    if not cfg.MANIFEST_PATH.is_file():
        return
    with cfg.MANIFEST_PATH.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield json.loads(line)


def write_manifest_rows(rows: list[dict]) -> None:
    tmp_path = cfg.MANIFEST_PATH.with_name(cfg.MANIFEST_PATH.name + ".tmp")
    text = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    tmp_path.write_text(text, encoding="utf-8")
    tmp_path.replace(cfg.MANIFEST_PATH)


def _group_by_final_url(rows: list[dict]) -> list[tuple[str, list[dict]]]:
    groups: dict[str, list[dict]] = {}
    order: list[str] = []
    for row in rows:
        final_url = normalize_url(row["final_url"])
        row["final_url"] = final_url
        if row.get("url"):
            row["url"] = normalize_url(row["url"])
        if final_url not in groups:
            order.append(final_url)
            groups[final_url] = []
        groups[final_url].append(row)
    return [(final_url, groups[final_url]) for final_url in order]


def _rows_for_kept_page(group: list[dict], final_url: str) -> tuple[list[dict], int, bool]:
    """Drop junk requests unless that row is the only record of a kept page."""
    real: list[dict] = []
    junk: list[dict] = []
    for row in group:
        request_url = normalize_url(row.get("url") or final_url)
        if request_url != final_url and url_is_excluded(request_url):
            junk.append(row)
        else:
            real.append(row)
    if real:
        return real, len(junk), bool(junk)
    if not junk:
        return [], 0, False
    kept = junk[0]
    changed = kept.get("url") != final_url or len(junk) > 1
    kept["url"] = final_url
    return [kept], len(junk) - 1, changed


def _delete_unreferenced(excluded: set[Path], kept: list[dict]) -> int:
    kept_names = {html_path_for_url(normalize_url(row["final_url"])).name for row in kept}
    for row in kept:
        recorded = row.get("file")
        if isinstance(recorded, str):
            kept_names.add(recorded)
    deleted = 0
    for path in excluded:
        if path.name in kept_names or not path.is_file():
            continue
        path.unlink()
        deleted += 1
    return deleted


def reconcile_manifest() -> None:
    """Drop excluded stored pages. Do not assign source_role.

    HTML is deleted only when final_url is excluded and no kept row uses that
    file. A junk request is kept, rewritten to the stored page, when it is the
    only record of a page that stays.
    """
    rows = list(iter_manifest_rows())
    if not rows:
        return
    kept: list[dict] = []
    excluded: set[Path] = set()
    dropped = 0
    changed = False
    for final_url, group in _group_by_final_url(rows):
        if url_is_excluded(final_url):
            excluded.add(html_path_for_url(final_url))
            dropped += len(group)
            changed = True
            continue
        page_rows, page_dropped, page_changed = _rows_for_kept_page(group, final_url)
        kept.extend(page_rows)
        dropped += page_dropped
        changed = changed or page_changed
    deleted = _delete_unreferenced(excluded, kept)
    if changed or deleted:
        write_manifest_rows(kept)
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


def crawl_queue_path(base_url: str) -> Path:
    """Queue file for one seed. Sources must not share a resume file."""
    digest = url_to_storage_key(normalize_url(base_url))
    return cfg.SNAPSHOT_DIR / "queues" / f"{digest}.json"


def _queue_payload(path: Path) -> dict | None:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def save_crawl_queue_state(base_url: str, queue: deque[str], seen: set[str]) -> None:
    path = crawl_queue_path(base_url)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "base_url": normalize_url(base_url),
        "queue": list(queue),
        "seen": sorted(seen),
        "updated_at": datetime.now(UTC).isoformat(),
    }
    tmp_path = path.with_suffix(".tmp")
    tmp_path.write_text(json.dumps(payload), encoding="utf-8")
    tmp_path.replace(path)


def load_crawl_queue_state(base_url: str) -> tuple[deque[str], set[str]] | None:
    """Load this seed's queue. The legacy single file is used only if it is this seed."""
    base_url = normalize_url(base_url)
    for path in (crawl_queue_path(base_url), cfg.CRAWL_QUEUE_STATE_PATH):
        payload = _queue_payload(path)
        if payload is None:
            continue
        if normalize_url(payload.get("base_url", "")) != base_url:
            continue
        return deque(payload["queue"]), set(payload["seen"])
    return None


def clear_crawl_queue_state(base_url: str) -> None:
    path = crawl_queue_path(base_url)
    path.unlink(missing_ok=True)
    path.with_suffix(".tmp").unlink(missing_ok=True)
    legacy = cfg.CRAWL_QUEUE_STATE_PATH
    payload = _queue_payload(legacy)
    if payload and normalize_url(payload.get("base_url", "")) == normalize_url(base_url):
        legacy.unlink(missing_ok=True)
        legacy.with_suffix(".tmp").unlink(missing_ok=True)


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
            if _keep_source_link(link, base_url, seen):
                seen.add(link)
                queue.append(link)
    return queue, seen


def url_contains_for(base_url: str) -> tuple[str, ...]:
    """URL text this seed counts toward its cap. Empty means every same-site page."""
    normalized = normalize_url(base_url)
    for source in cfg.SOURCES:
        if any(normalize_url(seed) == normalized for seed in source.seeds):
            return source.url_contains
    return ()


def url_in_source(url: str, parts: tuple[str, ...]) -> bool:
    return not parts or any(part in url for part in parts)


def _keep_source_link(link: str, base_url: str, seen: set[str]) -> bool:
    return link not in seen and url_in_source(link, url_contains_for(base_url))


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
        if _keep_source_link(link, base_url, seen):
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


def _under_page_cap(max_pages: int | None, count: int) -> bool:
    return max_pages is None or count < max_pages


def saved_urls_for_role(role: str) -> set[str]:
    """Pages this source already recorded. Other sources' files are not included."""
    saved: set[str] = set()
    for row in iter_manifest_rows():
        if row.get("source_role") != role:
            continue
        final_url = normalize_url(row["final_url"])
        if html_path_for_url(final_url).is_file():
            saved.add(final_url)
    return saved


def roles_by_url() -> dict[str, str | None]:
    roles: dict[str, str | None] = {}
    for row in iter_manifest_rows():
        final_url = normalize_url(row["final_url"])
        role = row.get("source_role") or None
        if final_url not in roles or roles[final_url] is None:
            roles[final_url] = role
    return roles


def apply_pending_roles(pending: dict[str, str]) -> None:
    """Fill source_role where it is missing. Never replace a stored role."""
    if not pending:
        return
    rows = list(iter_manifest_rows())
    changed = False
    for row in rows:
        role = pending.get(normalize_url(row["final_url"]))
        if role and not row.get("source_role"):
            row["source_role"] = role
            changed = True
    if changed:
        write_manifest_rows(rows)


def _note_saved_page(
        url: str,
        role: str,
        roles: dict[str, str | None],
        pending: dict[str, str],
        saved_urls: set[str],
) -> bool:
    """Claim a saved page that has no role. False when another source owns it."""
    current = pending.get(url, roles.get(url))
    if current not in (None, role):
        return False
    if current is None:
        pending[url] = role
        roles[url] = role
    saved_urls.add(url)
    return True


def _has_missing_role() -> bool:
    return any(not row.get("source_role") for row in iter_manifest_rows())


def assign_reachable_roles(base_url: str, role: str, max_pages: int | None) -> int:
    """Record this source's role for on-disk pages it reaches. Does not fetch."""
    owned = saved_urls_for_role(role)
    if not _under_page_cap(max_pages, len(owned)) or not _has_missing_role():
        return 0
    roles = roles_by_url()
    pending: dict[str, str] = {}
    queue: deque[str] = deque([normalize_url(base_url)])
    seen = {queue[0]}
    parts = url_contains_for(base_url)
    while queue and _under_page_cap(max_pages, len(owned)):
        url = queue.popleft()
        if not url_in_source(url, parts) or should_skip_link(url) or not html_path_for_url(url).is_file():
            continue
        if not _note_saved_page(url, role, roles, pending, owned):
            continue
        if len(pending) and len(pending) % 5000 == 0:
            print(f"Recording {role}: {len(pending)}")
        enqueue_links_from_disk(url, base_url, queue, seen)
    apply_pending_roles(pending)
    if pending:
        print(f"Recorded {role} on {len(pending)} saved page(s)")
    return len(pending)


def frontier_for_source(base_url: str, saved_urls: set[str]) -> tuple[deque[str], set[str]]:
    loaded = load_crawl_queue_state(base_url)
    if loaded is not None:
        queue, seen = loaded
        print(f"Resumed {base_url}: queue={len(queue)} seen={len(seen)} saved={len(saved_urls)}")
        return queue, seen
    if saved_urls:
        queue, seen = rebuild_queue_from_saved_html(base_url, saved_urls)
        print(f"Rebuilt {base_url} from {len(saved_urls)} saved pages: queue={len(queue)}")
        return queue, seen
    print(f"Starting fresh crawl from {base_url}")
    return deque([base_url]), {base_url}


def _open_frontier(base_url: str, saved_urls: set[str]) -> tuple[deque[str], set[str]]:
    queue, seen = frontier_for_source(base_url, saved_urls)
    removed = purge_excluded_urls(queue, seen)
    if removed:
        print(f"Purged {removed} excluded URL(s) from queue on startup")
        save_crawl_queue_state(base_url, queue, seen)
    return queue, seen


def _persist_queue(base_url: str, queue: deque[str], seen: set[str], loop_iterations: int) -> None:
    if cfg.CRAWL_STATE_SAVE_EVERY <= 0:
        return
    if loop_iterations % cfg.CRAWL_STATE_SAVE_EVERY != 0:
        return
    save_crawl_queue_state(base_url, queue, seen)


def _remember_existing(
        url: str,
        role: str,
        roles: dict[str, str | None],
        pending: dict[str, str],
        saved_urls: set[str],
        base_url: str,
        queue: deque[str],
        seen: set[str],
) -> None:
    if _note_saved_page(url, role, roles, pending, saved_urls):
        enqueue_links_from_disk(url, base_url, queue, seen)


def _final_is_new(url: str, final_url: str, base_url: str, forbidden: set[str]) -> bool:
    if final_url == url:
        return True
    return (
            is_same_site(final_url, base_url)
            and not should_skip_link(final_url)
            and final_url not in forbidden
            and not html_path_for_url(final_url).is_file()
    )


def _store_new_page(
        url: str,
        final_url: str,
        html_bytes: bytes,
        soup: BeautifulSoup,
        source_role: str,
        base_url: str,
        queue: deque[str],
        seen: set[str],
        saved_urls: set[str],
        stats: CrawlStats,
        roles: dict[str, str | None],
        forbidden: set[str],
) -> None:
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
    roles[final_url] = source_role
    stats.saved += 1
    seen.add(final_url)
    print(f"[{len(queue)}] {final_url} -> {path.name} ({len(html_bytes)} bytes)")
    for link in extract_links(soup, final_url, base_url):
        if link not in seen and link not in forbidden:
            seen.add(link)
            queue.append(link)


def _fetch_and_save(
        url: str,
        base_url: str,
        source_role: str,
        queue: deque[str],
        seen: set[str],
        saved_urls: set[str],
        stats: CrawlStats,
        roles: dict[str, str | None],
        pending: dict[str, str],
        rate_state: RateLimitState,
        forbidden: set[str],
) -> None:
    started = time.monotonic()
    result = fetch_page_bytes(url, rate_state)
    if result.status is FetchStatus.FORBIDDEN:
        record_forbidden_url(url, forbidden)
        stats.skipped_forbidden += 1
        seen.add(url)
        pace_after_page(started)
        return
    if result.status is not FetchStatus.OK or result.html is None or result.final_url is None:
        stats.fetch_errors += 1
        pace_after_page(started)
        return
    final_url = normalize_url(result.final_url)
    if not _final_is_new(url, final_url, base_url, forbidden):
        if html_path_for_url(final_url).is_file():
            _note_saved_page(final_url, source_role, roles, pending, saved_urls)
        pace_after_page(started)
        return
    if html_path_for_url(final_url).is_file():
        stats.skipped_existing += 1
        _remember_existing(final_url, source_role, roles, pending, saved_urls, base_url, queue, seen)
        pace_after_page(started)
        return
    soup = BeautifulSoup(result.html, "html.parser")
    if is_not_found_page(soup):
        record_forbidden_url(final_url, forbidden)
        stats.not_found += 1
        stats.skipped_forbidden += 1
        seen.add(final_url)
        pace_after_page(started)
        return
    _store_new_page(
        url, final_url, result.html, soup, source_role, base_url,
        queue, seen, saved_urls, stats, roles, forbidden,
    )
    pace_after_page(started)


def _crawl_frontier(
        base_url: str,
        source_role: str,
        max_pages: int | None,
        queue: deque[str],
        seen: set[str],
        saved_urls: set[str],
        stats: CrawlStats,
        roles: dict[str, str | None],
        pending: dict[str, str],
        rate_state: RateLimitState,
        forbidden: set[str],
) -> None:
    loop_iterations = 0
    parts = url_contains_for(base_url)
    while queue and _under_page_cap(max_pages, len(saved_urls)):
        loop_iterations += 1
        url = normalize_url(queue.popleft())
        if not url_in_source(url, parts):
            continue
        if url in forbidden:
            stats.skipped_forbidden += 1
            _persist_queue(base_url, queue, seen, loop_iterations)
            continue
        if should_skip_link(url):
            seen.add(url)
            _persist_queue(base_url, queue, seen, loop_iterations)
            continue
        if html_path_for_url(url).is_file():
            stats.skipped_existing += 1
            _remember_existing(url, source_role, roles, pending, saved_urls, base_url, queue, seen)
            _persist_queue(base_url, queue, seen, loop_iterations)
            continue
        _fetch_and_save(
            url, base_url, source_role, queue, seen, saved_urls, stats,
            roles, pending, rate_state, forbidden,
        )
        _persist_queue(base_url, queue, seen, loop_iterations)


def crawl_and_save(
        base_url: str,
        source_role: str = cfg.PRIMARY_ROLE,
        max_pages: int | None = None,
) -> CrawlStats:
    """BFS one seed. This source's queue and saved pages stay separate."""
    base_url = normalize_url(base_url)
    stats = CrawlStats()
    assign_reachable_roles(base_url, source_role, max_pages)
    saved_urls = saved_urls_for_role(source_role)
    if not _under_page_cap(max_pages, len(saved_urls)):
        print(f"{base_url} has {len(saved_urls)} {source_role} pages; not fetching more")
        return stats
    queue, seen = _open_frontier(base_url, saved_urls)
    forbidden = load_forbidden_urls()
    if base_url not in seen and base_url not in forbidden and not html_path_for_url(base_url).is_file():
        seen.add(base_url)
        queue.appendleft(base_url)
    roles = roles_by_url()
    pending: dict[str, str] = {}
    try:
        _crawl_frontier(
            base_url, source_role, max_pages, queue, seen, saved_urls, stats,
            roles, pending, RateLimitState(), forbidden,
        )
    finally:
        apply_pending_roles(pending)
        if queue:
            save_crawl_queue_state(base_url, queue, seen)
        else:
            clear_crawl_queue_state(base_url)
    print(
        f"\nDone. saved={stats.saved} skipped_existing={stats.skipped_existing} "
        f"skipped_forbidden={stats.skipped_forbidden} errors={stats.fetch_errors} "
        f"not_found={stats.not_found} queue_left={len(queue)}"
    )
    return stats


def write_url_catalog_from_manifest(base_url_key: str, source_role: str) -> Path:
    """Catalog the pages this source recorded, not every URL in the manifest."""
    urls: list[str] = []
    seen: set[str] = set()
    for row in iter_manifest_rows():
        if row.get("source_role") != source_role:
            continue
        final = normalize_url(row["final_url"])
        if should_skip_link(final) or final in seen:
            continue
        seen.add(final)
        urls.append(final)
    catalog: dict[str, list[str]] = {}
    if cfg.URL_CATALOG_PATH.is_file():
        loaded = json.loads(cfg.URL_CATALOG_PATH.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            catalog = loaded
    catalog[base_url_key] = urls
    cfg.URL_CATALOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    cfg.URL_CATALOG_PATH.write_text(json.dumps(catalog, indent=2) + "\n", encoding="utf-8")
    return cfg.URL_CATALOG_PATH


def sources_in_crawl_order() -> list[cfg.CrawlSource]:
    """Capped sources record their pages before an uncapped crawl claims the rest."""
    return sorted(cfg.SOURCES, key=lambda source: source.max_pages is None)


def _select_capped_pages(base_url: str, max_pages: int) -> list[str]:
    """On-disk pages this seed counts, walking only links that belong to the source."""
    chosen: list[str] = []
    queue: deque[str] = deque([normalize_url(base_url)])
    seen = {queue[0]}
    parts = url_contains_for(base_url)
    while queue and len(chosen) < max_pages:
        url = queue.popleft()
        if not url_in_source(url, parts) or should_skip_link(url):
            continue
        if not html_path_for_url(url).is_file():
            continue
        chosen.append(url)
        enqueue_links_from_disk(url, base_url, queue, seen)
    return chosen


def correct_capped_roles() -> None:
    """Give each capped source the pages it counts. Leave its other labels primary."""
    chosen: dict[str, set[str]] = {}
    for source in cfg.SOURCES:
        if source.max_pages is None or not source.url_contains:
            continue
        pages: set[str] = set()
        for seed in source.seeds:
            for url in _select_capped_pages(normalize_url(seed), source.max_pages):
                pages.add(url)
                if len(pages) >= source.max_pages:
                    break
        chosen[source.role] = pages
    if not chosen:
        return
    rows = list(iter_manifest_rows())
    changed = False
    for row in rows:
        final_url = normalize_url(row["final_url"])
        role = row.get("source_role")
        for source_role, pages in chosen.items():
            if final_url in pages and role != source_role:
                row["source_role"] = source_role
                changed = True
            elif role == source_role and final_url not in pages:
                row["source_role"] = cfg.PRIMARY_ROLE
                changed = True
    if changed:
        write_manifest_rows(rows)


def run_snapshot() -> Path:
    cfg.SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
    record_snapshot()
    reconcile_manifest()
    correct_capped_roles()
    for source in sources_in_crawl_order():
        for seed in source.seeds:
            crawl_and_save(seed, source_role=source.role, max_pages=source.max_pages)
            if cfg.WRITE_URL_CATALOG and cfg.MANIFEST_PATH.is_file():
                write_url_catalog_from_manifest(normalize_url(seed), source.role)
    return cfg.MANIFEST_PATH


def load_url_catalog() -> dict[str, list[str]]:
    return json.loads(cfg.URL_CATALOG_PATH.read_text(encoding="utf-8"))
