"""Snapshot crawl configuration — edit here, not CLI flags."""

from pathlib import Path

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

# Same-site BFS seeds (one crawl runs per seed, sequentially).
SEEDS = [
    "https://gta.wiki/",
]

# None = no limit (full crawl until the queue is empty).
MAX_NEW_PAGES_PER_SEED: int | None = None

# After fetch + local processing, ensure at least this many seconds per page.
MIN_REQUEST_INTERVAL_S = 0.2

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

# Full normalized URLs starting with any of these are never fetched or enqueued.
EXCLUDED_URL_PREFIXES = (
    "https://gta.wiki/w/User_talk:",
    "https://gta.wiki/w/User:",
    "https://gta.wiki/w/Special:RecentChangesLinked?",
    "https://gta.wiki/w/Special:WhatLinksHere/",
    "https://gta.wiki/w/Template:",
    "https://gta.wiki/w/Special:Contributions/",
    "https://gta.wiki/w/Special:Log/",
)
