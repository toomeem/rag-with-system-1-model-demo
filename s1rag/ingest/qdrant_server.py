"""Start the local Qdrant server and open a client to it.

The embedded client keeps every dense vector as Python floats. That was
OOM-killed at about 120k chunks, so the index lives in the server process
and the vectors stay on disk.
"""

from __future__ import annotations

import os
import subprocess
import time
from pathlib import Path
from urllib.error import URLError
from urllib.parse import urlparse
from urllib.request import urlopen

from qdrant_client import QdrantClient

from s1rag.config import REPO_ROOT, Settings

_READY_TIMEOUT_S = 30.0


def open_qdrant(settings: Settings) -> QdrantClient:
    url = settings.store.qdrant_url
    if not url:
        raise RuntimeError("store.qdrant_url is not set")
    ensure_qdrant_server(url, settings.store.qdrant_path)
    return QdrantClient(url=url, prefer_grpc=True, grpc_port=_http_port(url) + 1, timeout=120)


def ensure_qdrant_server(url: str, storage: Path) -> None:
    if _healthy(url):
        return
    _spawn_qdrant(_http_port(url), storage)
    _wait_until_ready(url)


def _healthy(url: str) -> bool:
    try:
        with urlopen(f"{url.rstrip('/')}/healthz", timeout=1) as response:
            return response.status == 200
    except (URLError, TimeoutError, OSError):
        return False


def _http_port(url: str) -> int:
    parsed = urlparse(url)
    if parsed.hostname not in {"127.0.0.1", "localhost"}:
        raise RuntimeError(f"Qdrant is not reachable at {url}")
    if parsed.port is None:
        raise RuntimeError(f"qdrant url has no port: {url}")
    return parsed.port


def _spawn_qdrant(http_port: int, storage: Path) -> None:
    binary = REPO_ROOT / "s1rag/store/qdrant-bin/qdrant"
    if not binary.is_file():
        raise RuntimeError(
            f"Qdrant server binary is missing at {binary}. "
            "Download the Qdrant 1.20.x linux build from "
            "https://github.com/qdrant/qdrant/releases and place the executable there."
        )
    storage.mkdir(parents=True, exist_ok=True)
    log_path = _server_log()
    env = _server_env(http_port, storage)
    with log_path.open("ab") as log:
        subprocess.Popen(
            [str(binary)],
            env=env,
            cwd=storage.parent,
            stdout=log,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
        )


def _server_env(http_port: int, storage: Path) -> dict[str, str]:
    env = os.environ.copy()
    env.update(
        {
            "QDRANT__SERVICE__HOST": "127.0.0.1",
            "QDRANT__SERVICE__HTTP_PORT": str(http_port),
            "QDRANT__SERVICE__GRPC_PORT": str(http_port + 1),
            "QDRANT__STORAGE__STORAGE_PATH": str(storage),
        }
    )
    return env


def _server_log() -> Path:
    return REPO_ROOT / "s1rag/store/qdrant-server/qdrant.log"


def _wait_until_ready(url: str) -> None:
    deadline = time.monotonic() + _READY_TIMEOUT_S
    while time.monotonic() < deadline:
        if _healthy(url):
            return
        time.sleep(0.25)
    tail = _server_log().read_text(errors="replace")[-2000:]
    raise RuntimeError(f"Qdrant did not become ready at {url}\n{tail}")
