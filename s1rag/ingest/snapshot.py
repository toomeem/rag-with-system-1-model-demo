"""The frozen HTML snapshot under data/snapshot/: crawl it once, then read it.

The crawl appends a manifest row with the role of the source that saves a page, then saves its HTML under a hash of
its URL. A page's last row with a role names its role, and a page found saved without a row is recorded by the source
that reaches it. A crawl that stops partway resumes from each seed's saved queue.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
import urllib.error
import urllib.request
from collections import Counter, deque
from collections.abc import Iterator, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal
from urllib.parse import quote, urldefrag, urljoin, urlparse

from bs4 import BeautifulSoup

from s1rag.config import CrawlSettings, CrawlSourceSettings
from s1rag.jsonl import append_jsonl, read_jsonl

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT_DIR = PACKAGE_ROOT / "data" / "snapshot"
HTML_DIR = SNAPSHOT_DIR / "html"
MANIFEST_PATH = SNAPSHOT_DIR / "manifest.jsonl"
# One URL per line: pages that answered 403 or 404, or a soft "not found" page. They are never fetched again.
FORBIDDEN_PATH = SNAPSHOT_DIR / "forbidden_urls.txt"
QUEUE_DIR = SNAPSHOT_DIR / "queues"

# A crawl that is killed loses at most this many pages of its queue.
_SAVE_QUEUE_EVERY = 25
_REQUEST_TIMEOUT_S = 30
_MAX_RATE_LIMIT_RETRIES = 20
_MAX_BACKOFF_S = 300.0
_RATE_LIMIT_CODES = frozenset({429, 503})
# The wiki refuses Python's default user agent.
_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/58.0.3029.110 Safari/537.36 Edge/16.16299"
}
_SKIPPED_EXTENSIONS = (
    ".pdf", ".ashx", ".jpg", ".jpeg", ".png", ".gif", ".svg", ".webp", ".ico", ".css", ".js", ".zip", ".mp3",
    ".mp4", ".webm",
)

Outcome = Literal["saved", "claimed", "already_saved", "skipped", "forbidden", "not_found", "error", "elsewhere"]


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


def iter_snapshot_pages(exclude_patterns: Sequence[str]) -> Iterator[tuple[str, Path]]:
    """Yield (final_url, html_path) for manifest rows whose HTML file exists and that no exclude pattern matches.

    The patterns are checked here as well as in the crawl, so a pattern added after a page was saved leaves it out.
    """
    seen: set[str] = set()
    for row in read_jsonl(MANIFEST_PATH):
        final_url = normalize_url(row["final_url"])
        if final_url in seen or url_is_excluded(final_url, exclude_patterns):
            continue
        seen.add(final_url)
        html_path = html_path_for_url(final_url)
        if html_path.is_file():
            yield final_url, html_path


def roles_by_url() -> dict[str, str | None]:
    """Each saved URL's role, from its last manifest row that has one.

    A later row is a later save of the page: its HTML had gone missing, or no source held it. So the role read back is
    the one the crawl counted the page under.
    """
    roles: dict[str, str | None] = {}
    for row in read_jsonl(MANIFEST_PATH):
        final_url = normalize_url(row["final_url"])
        role = row.get("source_role") or None
        if role is not None or final_url not in roles:
            roles[final_url] = role
    return roles


def url_is_excluded(url: str, patterns: Sequence[str]) -> bool:
    """True when an exclude pattern matches the URL, ignoring case.

    A pattern that starts with "?" matches anywhere. Any other matches a whole token of the path, so "/beta" does
    not match Elizabeta. A token that ends in ":", such as "/Special:", may run on into the page name.
    """
    folded, path = url.casefold(), urlparse(url).path.casefold()
    for pattern in (pattern.casefold() for pattern in patterns):
        if pattern.startswith("?"):
            if pattern in folded:
                return True
            continue
        token = re.escape(pattern.removeprefix("/"))
        end = "" if pattern.endswith(":") else "(?![a-z0-9])"
        if re.search(rf"(?<![a-z0-9]){token}{end}", path):
            return True
    return False


def is_skipped(url: str, patterns: Sequence[str]) -> bool:
    """Pages the crawl never fetches: excluded ones, queries, files, the login page and the not-found page."""
    parsed = urlparse(url)
    path = parsed.path.lower()
    return (
            url_is_excluded(url, patterns)
            or parsed.query != ""
            or path.endswith(_SKIPPED_EXTENSIONS)
            or path.startswith("/login")
            or "pagenotfound" in url.lower()
    )


def page_links(soup: BeautifulSoup, page_url: str, patterns: Sequence[str]) -> list[str]:
    """The same-site pages the page links to that the crawl may fetch, in page order."""
    host = urlparse(page_url).netloc.lower()
    links: list[str] = []
    for anchor in soup.find_all("a", href=True):
        link = normalize_url(anchor["href"], page_url)
        parsed = urlparse(link)
        if parsed.scheme in ("http", "https") and parsed.netloc.lower() == host and not is_skipped(link, patterns):
            links.append(link)
    return links


def is_not_found_page(soup: BeautifulSoup) -> bool:
    return soup.title is not None and "not found" in soup.title.get_text().lower()


def crawl_order(sources: Sequence[CrawlSourceSettings]) -> list[CrawlSourceSettings]:
    """Capped sources first, so their pages carry their role before an uncapped crawl reaches them."""
    return sorted(sources, key=lambda source: source.max_pages is None)


def in_source(url: str, source: CrawlSourceSettings) -> bool:
    """A capped source counts and follows only the URLs that contain one of its url_contains."""
    return not source.url_contains or any(part in url for part in source.url_contains)


def read_page_count(roles: dict[str, str | None], role: str, exclude_patterns: Sequence[str]) -> int:
    """Pages saved with the role that the index build reads: on disk, and not excluded by the current patterns."""
    return sum(
        saved_role == role and html_path_for_url(url).is_file() and not url_is_excluded(url, exclude_patterns)
        for url, saved_role in roles.items()
    )


def backoff_s(retry_after: str | None, attempt: int) -> float:
    """The server's Retry-After when it gives one, else an exponential wait."""
    try:
        return max(0.0, float(retry_after)) if retry_after is not None else min(_MAX_BACKOFF_S, 2.0 ** attempt)
    except ValueError:
        return min(_MAX_BACKOFF_S, 2.0 ** attempt)


def crawl_and_save_snapshot(crawl: CrawlSettings) -> Path:
    """Crawl every source's seeds into the snapshot. Pages already saved are not fetched again. Calls the wiki."""
    SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
    (SNAPSHOT_DIR / "snapshot.json").write_text(crawl.model_dump_json(indent=2) + "\n", encoding="utf-8")
    roles = roles_by_url()
    forbidden = _read_forbidden()
    for source in crawl_order(crawl.sources):
        for seed in source.seeds:
            outcomes = _crawl_seed_and_save(normalize_url(seed), source, crawl, roles, forbidden)
            print(f"Done {seed}: " + ", ".join(f"{outcome} {count}" for outcome, count in sorted(outcomes.items())))
    return MANIFEST_PATH


def _crawl_seed_and_save(
        seed: str,
        source: CrawlSourceSettings,
        crawl: CrawlSettings,
        roles: dict[str, str | None],
        forbidden: set[str],
) -> Counter[Outcome]:
    """Breadth first from the seed until the queue is empty or the source has max_pages pages."""
    queue, seen = _read_queue(seed)
    owned = read_page_count(roles, source.role, crawl.exclude_patterns)
    outcomes: Counter[Outcome] = Counter()
    try:
        while queue and (source.max_pages is None or owned < source.max_pages):
            url = queue.popleft()
            started = time.monotonic()
            outcome, links = _visit_and_save(url, source, crawl, roles, forbidden)
            outcomes[outcome] += 1
            owned += outcome in ("saved", "claimed")
            for link in links:
                if link not in seen and link not in forbidden and in_source(link, source):
                    seen.add(link)
                    queue.append(link)
            if outcome not in ("claimed", "already_saved", "skipped"):
                time.sleep(max(0.0, 1 / crawl.rate_per_host_rps - (time.monotonic() - started)))
            if sum(outcomes.values()) % _SAVE_QUEUE_EVERY == 0:
                _write_queue(seed, queue, seen)
    finally:
        _write_queue(seed, queue, seen)
    return outcomes


def _visit_and_save(
        url: str,
        source: CrawlSourceSettings,
        crawl: CrawlSettings,
        roles: dict[str, str | None],
        forbidden: set[str],
) -> tuple[Outcome, list[str]]:
    """Fetch and save one page, and return the links to follow from it.

    A page already saved is read from disk, and its links are followed only when this source saved it. A saved page
    no source holds, as after a partial unpack of the snapshot, becomes this source's.
    A queued URL is checked against the source again, since url_contains may have changed since it was queued.
    """
    path = html_path_for_url(url)
    if url in forbidden or is_skipped(url, crawl.exclude_patterns) or not in_source(url, source):
        return "skipped", []
    if path.is_file():
        claimed = roles.get(url) is None
        if claimed:
            fetched_at = datetime.fromtimestamp(path.stat().st_mtime, UTC)
            _append_manifest_row_and_role(url, url, source.role, fetched_at, roles)
        if roles[url] != source.role:
            return "already_saved", []
        links = page_links(BeautifulSoup(path.read_bytes(), "html.parser"), url, crawl.exclude_patterns)
        return ("claimed" if claimed else "already_saved"), links
    status, final_url, html = request_page(url)
    if status != "ok":
        if status == "forbidden":
            _append_forbidden(url, forbidden)
        return status, []
    final_url = normalize_url(final_url)
    redirected_away = final_url != url and (
            urlparse(final_url).netloc.lower() != urlparse(url).netloc.lower()
            or is_skipped(final_url, crawl.exclude_patterns)
    )
    if redirected_away or final_url in forbidden or html_path_for_url(final_url).is_file():
        return "elsewhere", []
    soup = BeautifulSoup(html, "html.parser")
    if is_not_found_page(soup):
        _append_forbidden(final_url, forbidden)
        return "not_found", []
    _save_page(url, final_url, html, source.role, roles)
    return "saved", page_links(soup, final_url, crawl.exclude_patterns)


def request_page(url: str) -> tuple[Literal["ok", "forbidden", "error"], str, bytes]:
    """GET one page: its final URL after redirects and its HTML. Waits out a 429 or 503. Calls the wiki."""
    for attempt in range(_MAX_RATE_LIMIT_RETRIES + 1):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=_HEADERS),
                                        timeout=_REQUEST_TIMEOUT_S) as page:
                if "text/html" not in page.headers.get("Content-Type", ""):
                    return "error", url, b""
                return "ok", page.geturl(), page.read()
        except urllib.error.HTTPError as error:
            if error.code in (403, 404):
                return "forbidden", url, b""
            if error.code not in _RATE_LIMIT_CODES or attempt == _MAX_RATE_LIMIT_RETRIES:
                print(f"Error: {url} -> HTTP {error.code}")
                return "error", url, b""
            delay = backoff_s(error.headers.get("Retry-After") if error.headers else None, attempt)
            print(f"Rate limited; sleeping {delay:.2f}s")
            time.sleep(delay)
        except Exception as error:  # noqa: BLE001 - one bad page must not stop the crawl
            print(f"Error: {url} -> {error}")
            return "error", url, b""
    return "error", url, b""


def _save_page(url: str, final_url: str, html: bytes, role: str, roles: dict[str, str | None]) -> None:
    path = html_path_for_url(final_url)
    # The row goes first. A crawl stopped between the two writes then leaves a row without HTML, which no cap counts
    # and the next crawl fetches again, and never HTML that reads back under an older row's role.
    _append_manifest_row_and_role(url, final_url, role, datetime.now(UTC), roles)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(html)
    print(f"{final_url} -> {path.name} ({len(html)} bytes)")


def _append_manifest_row_and_role(
        url: str, final_url: str, role: str, fetched_at: datetime, roles: dict[str, str | None]
) -> None:
    row = {"url": url, "final_url": final_url, "source_role": role, "fetched_at": fetched_at.isoformat()}
    append_jsonl(MANIFEST_PATH, row)
    roles[final_url] = role


def _read_forbidden() -> set[str]:
    if not FORBIDDEN_PATH.is_file():
        return set()
    lines = FORBIDDEN_PATH.read_text(encoding="utf-8").splitlines()
    return {normalize_url(line.strip()) for line in lines if line.strip()}


def _append_forbidden(url: str, forbidden: set[str]) -> None:
    forbidden.add(url)
    with FORBIDDEN_PATH.open("a", encoding="utf-8") as handle:
        handle.write(url + "\n")


def _queue_path(seed: str) -> Path:
    # One file per seed: two sources must not resume from each other's queue.
    return QUEUE_DIR / f"{url_to_storage_key(seed)}.json"


def _read_queue(seed: str) -> tuple[deque[str], set[str]]:
    path = _queue_path(seed)
    if not path.is_file():
        return deque([seed]), {seed}
    state = json.loads(path.read_text(encoding="utf-8"))
    print(f"Resumed {seed}: queue={len(state['queue'])} seen={len(state['seen'])}")
    return deque(state["queue"]), set(state["seen"])


def _write_queue(seed: str, queue: deque[str], seen: set[str]) -> None:
    """Save the queue, or remove it once the seed is done, so a later crawl starts the seed afresh."""
    path = _queue_path(seed)
    if not queue:
        path.unlink(missing_ok=True)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps({"queue": list(queue), "seen": sorted(seen)}), encoding="utf-8")
    tmp.replace(path)
