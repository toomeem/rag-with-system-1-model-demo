import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from s1rag.config import CrawlSettings
from s1rag.ingest import snapshot
from s1rag.jsonl import append_jsonl, read_jsonl

PATTERNS = ["/leaks", "/leaked", "/beta", "?action=", "/Special:"]
SITE = "https://wiki.test"
# Each page's links. None answers 404.
PAGES: dict[str, list[str] | None] = {
    "/": ["/w/GTA_VI", "/w/Beta", "/w/Elizabeta", "/w/Missing", "/w/Vice_City_A"],
    "/w/GTA_VI": ["/w/Vice_City_B"],
    "/w/Elizabeta": [],
    "/w/Missing": None,
    "/w/Vice_City_Seed": ["/w/Vice_City_A", "/w/Vice_City_B", "/w/GTA_VI"],
    "/w/Vice_City_A": ["/w/Elizabeta"],
    "/w/Vice_City_B": [],
    "/w/Vice_City_Beta": [],
}


OLDER = {
    "name": "older",
    "seeds": [f"{SITE}/w/Vice_City_Seed"],
    "role": "distractor",
    "max_pages": 2,
    "url_contains": ["Vice_City"],
}


def fake_request_page(url: str) -> tuple[str, str, bytes]:
    links = PAGES[url.removeprefix(SITE)]
    if links is None:
        return "forbidden", url, b""
    anchors = "".join(f'<a href="{link}">{link}</a>' for link in links)
    return "ok", url, f"<html><head><title>{url}</title></head><body>{anchors}</body></html>".encode()


def crawl_settings(*sources: dict) -> CrawlSettings:
    return CrawlSettings.model_validate(
        {"snapshot_date": "2026-12-06", "sources": sources, "exclude_patterns": PATTERNS, "rate_per_host_rps": 1e9}
    )


def snapshot_paths(root: Path) -> dict[str, Path]:
    return {
        "SNAPSHOT_DIR": root, "HTML_DIR": root / "html", "MANIFEST_PATH": root / "manifest.jsonl",
        "FORBIDDEN_PATH": root / "forbidden_urls.txt", "QUEUE_DIR": root / "queues",
    }


def write_html(url: str) -> None:
    """Save the page's HTML as the crawl would, without its manifest row."""
    path = snapshot.html_path_for_url(url)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(fake_request_page(url)[2])


class UrlExclusionTests(unittest.TestCase):
    def test_patterns_match_whole_path_tokens(self) -> None:
        cases = {
            "https://wiki.test/w/Beta": True,
            "https://wiki.test/w/Elizabeta": False,
            "https://wiki.test/w/Leaked_footage": True,
            "https://wiki.test/w/Leak_(mission)": False,
            "https://wiki.test/w/Special:Random": True,
            "https://wiki.test/w/Page?action=edit": True,
        }
        for url, excluded in cases.items():
            with self.subTest(url=url):
                self.assertEqual(snapshot.url_is_excluded(url, PATTERNS), excluded)


class CrawlTests(unittest.TestCase):
    def test_capped_source_crawls_first_and_keeps_its_role(self) -> None:
        crawl = crawl_settings({"name": "wiki", "seeds": [f"{SITE}/"], "role": "primary"}, OLDER)
        with tempfile.TemporaryDirectory() as tmp:
            paths = snapshot_paths(Path(tmp))
            with mock.patch.multiple(snapshot, **paths), \
                    mock.patch.object(snapshot, "request_page", side_effect=fake_request_page) as request:
                snapshot.crawl_and_save_snapshot(crawl)
                roles = {row["final_url"].removeprefix(SITE): row["source_role"] for row in read_jsonl(paths["MANIFEST_PATH"])}
                forbidden = paths["FORBIDDEN_PATH"].read_text().split()
            requested = {call.args[0].removeprefix(SITE) for call in request.call_args_list}

        self.assertEqual(
            roles,
            {
                "/w/Vice_City_Seed": "distractor",
                "/w/Vice_City_A": "distractor",
                "/": "primary",
                "/w/GTA_VI": "primary",
                "/w/Elizabeta": "primary",
                # The distractor crawl stopped at its cap of 2 before reaching it.
                "/w/Vice_City_B": "primary",
            },
        )
        self.assertEqual(forbidden, [f"{SITE}/w/Missing"])
        self.assertNotIn("/w/Beta", requested)

    def test_a_resumed_capped_crawl_counts_pages_on_disk_and_rechecks_its_queue(self) -> None:
        seed = f"{SITE}/w/Vice_City_Seed"
        with tempfile.TemporaryDirectory() as tmp:
            paths = snapshot_paths(Path(tmp))
            with mock.patch.multiple(snapshot, **paths), \
                    mock.patch.object(snapshot, "request_page", side_effect=fake_request_page) as request:
                # Neither rows whose HTML did not come with a partial restore nor a page an exclude pattern now
                # matches use up the cap of 2.
                for page in ("/w/Vice_City_A", "/w/Vice_City_B", "/w/Vice_City_Beta"):
                    append_jsonl(paths["MANIFEST_PATH"], {"url": SITE + page, "final_url": SITE + page,
                                                          "source_role": "distractor"})
                write_html(f"{SITE}/w/Vice_City_Beta")
                # The seed's HTML came without its row, as from a partial unpack, and GTA_VI was queued when
                # url_contains still matched it.
                write_html(seed)
                queue = {"queue": [f"{SITE}/w/GTA_VI", seed], "seen": [seed, f"{SITE}/w/GTA_VI"]}
                snapshot._queue_path(seed).parent.mkdir(parents=True)
                snapshot._queue_path(seed).write_text(json.dumps(queue))
                snapshot.crawl_and_save_snapshot(crawl_settings(OLDER))
                roles = snapshot.roles_by_url()
            requested = [call.args[0].removeprefix(SITE) for call in request.call_args_list]

        # The seed is claimed, not fetched, and its links followed until the cap: the claimed seed and Vice_City_A.
        self.assertEqual(requested, ["/w/Vice_City_A"])
        self.assertEqual(roles[seed], "distractor")


class SnapshotReadTests(unittest.TestCase):
    def test_a_saved_page_a_pattern_now_excludes_is_not_read(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            paths = snapshot_paths(Path(tmp))
            with mock.patch.multiple(snapshot, **paths):
                for page in ("/w/GTA_VI", "/w/Elizabeta"):
                    write_html(SITE + page)
                    append_jsonl(paths["MANIFEST_PATH"], {"url": SITE + page, "final_url": SITE + page})
                read = [url for url, _path in snapshot.iter_snapshot_pages([*PATTERNS, "/Elizabeta"])]

        self.assertEqual(read, [f"{SITE}/w/GTA_VI"])

    def test_a_page_saved_again_takes_the_role_of_its_last_row(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            paths = snapshot_paths(Path(tmp))
            with mock.patch.multiple(snapshot, **paths):
                # The distractor row's HTML went missing, and the primary crawl fetched the page again.
                for role in ("distractor", None, "primary", None):
                    append_jsonl(paths["MANIFEST_PATH"], {"url": SITE, "final_url": SITE, "source_role": role})
                roles = snapshot.roles_by_url()

        self.assertEqual(roles, {f"{SITE}/": "primary"})
