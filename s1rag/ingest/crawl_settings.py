"""Static snapshot crawl paths and HTTP constants. Dynamic policy lives in Settings.crawl."""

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
