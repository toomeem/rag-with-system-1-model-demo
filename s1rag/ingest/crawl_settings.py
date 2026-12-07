"""Snapshot crawl configuration — edit config.yaml, not CLI flags."""

from dataclasses import dataclass
from pathlib import Path

from s1rag.config import load_settings

_SETTINGS = load_settings()
_CRAWL = _SETTINGS.crawl

PACKAGE_ROOT = Path(__file__).resolve().parents[1]

SNAPSHOT_DIR = PACKAGE_ROOT / "data" / "snapshot"
HTML_DIR = SNAPSHOT_DIR / "html"
MANIFEST_PATH = SNAPSHOT_DIR / "manifest.jsonl"
# One URL per line; HTTP 403/404 and soft "not found" pages are appended and never re-fetched.
FORBIDDEN_URLS_PATH = SNAPSHOT_DIR / "forbidden_urls.txt"
CRAWL_QUEUE_STATE_PATH = SNAPSHOT_DIR / "crawl_queue.json"
URL_CATALOG_PATH = PACKAGE_ROOT / "data" / "urls.json"

# Persist BFS queue + seen to disk every N loop iterations (and on exit).
CRAWL_STATE_SAVE_EVERY = 25

SNAPSHOT_DATE = _CRAWL.snapshot_date
EXCLUDE_PATTERNS = tuple(_CRAWL.exclude_patterns)
# Seconds between requests: 1 / rate_per_host_rps (5 rps is a 0.2s wait).
MIN_REQUEST_INTERVAL_S = 1 / _CRAWL.rate_per_host_rps
QDRANT_PATH = _SETTINGS.store.qdrant_path


@dataclass(frozen=True)
class CrawlSource:
    name: str
    seeds: tuple[str, ...]
    role: str
    max_pages: int | None
    url_contains: tuple[str, ...] = ()


SOURCES = tuple(
    CrawlSource(
        source.name,
        tuple(source.seeds),
        source.role,
        source.max_pages,
        tuple(source.url_contains),
    )
    for source in _CRAWL.sources
)
PRIMARY_ROLE = next(source.role for source in SOURCES if source.role == "primary")

# Written from the manifest when each seed finishes.
WRITE_URL_CATALOG = True

REQUEST_TIMEOUT_S = 30
USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/58.0.3029.110 Safari/537.36 Edge/16.16299"
)

RATE_LIMIT_BACKOFF_BASE_S = 1.0
RATE_LIMIT_BACKOFF_MAX_S = 300.0
MAX_RATE_LIMIT_RETRIES = 20
RATE_LIMIT_HTTP_CODES = frozenset({429, 503})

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
