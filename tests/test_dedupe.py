import tempfile
import unittest
from pathlib import Path
from unittest import mock

from s1rag.ingest import index
from s1rag.ingest.chunk import chunk_markdown, chunk_payload
from s1rag.ingest.dedupe import canonical_pages, first_copies, text_key
from s1rag.ingest.extract import ExtractedPage, canonical_url

WIKI = "https://gta.wiki/w/"
NAVBOX = "## Navigation\n\nVehicles in GTA VI"


def _html(canonical: str | None) -> bytes:
    link = f'<link rel="canonical" href="{canonical}">' if canonical else ""
    return f"<html><head>{link}</head><body></body></html>".encode()


class CanonicalUrlTests(unittest.TestCase):
    def test_reads_the_link_in_the_manifest_form(self) -> None:
        html = b'<head><link href="/w/Jason_Duval#top" rel="canonical"/></head>'
        self.assertEqual(canonical_url(html, WIKI + "Jason"), WIKI + "Jason_Duval")

    def test_entities_in_the_link_are_decoded(self) -> None:
        html = b'<link rel="canonical" href="https://gta.wiki/w/Index?a=1&amp;b=2">'
        self.assertEqual(canonical_url(html, WIKI + "Index"), WIKI + "Index?a=1&b=2")

    def test_a_page_without_the_link_has_none(self) -> None:
        html = b'<link rel="stylesheet" href="/style.css"><a rel="canonical">x</a>'
        self.assertIsNone(canonical_url(html, WIKI + "Jason"))


class CanonicalPagesTests(unittest.TestCase):
    def test_a_redirect_is_dropped_for_the_page_it_shows(self) -> None:
        canonical_of = {WIKI + "Jason": WIKI + "Jason_Duval", WIKI + "Jason_Duval": WIKI + "Jason_Duval"}
        self.assertEqual(canonical_pages(canonical_of), {WIKI + "Jason_Duval"})

    def test_first_saved_url_stands_in_for_a_canonical_url_that_was_not_saved(self) -> None:
        canonical_of = {
            WIKI + "Fandom": WIKI + "User:Someone/Fandom",
            WIKI + "Fandom_plagiarism": WIKI + "User:Someone/Fandom",
            WIKI + "Bones": None,
        }
        self.assertEqual(canonical_pages(canonical_of), {WIKI + "Fandom", WIKI + "Bones"})

    def test_a_page_renamed_during_the_crawl_keeps_only_its_last_name(self) -> None:
        canonical_of = {
            WIKI + "Oldest": WIKI + "Old",
            WIKI + "Old": WIKI + "New",
            WIKI + "New": WIKI + "New",
        }
        self.assertEqual(canonical_pages(canonical_of), {WIKI + "New"})

    def test_pages_that_name_each_other_are_both_kept(self) -> None:
        canonical_of = {WIKI + "A": WIKI + "B", WIKI + "B": WIKI + "A"}
        self.assertEqual(canonical_pages(canonical_of), {WIKI + "A", WIKI + "B"})


class FirstCopiesTests(unittest.TestCase):
    def test_seen_and_repeated_texts_are_dropped_and_neighbors_relinked(self) -> None:
        markdown = f"# Bones\n\nA dog.\n\n{NAVBOX}\n\n## Trivia\n\nBarks.\n\n## Gallery\n\nBarks."
        chunks = chunk_markdown(markdown, WIKI + "Bones", "primary")
        seen = {text_key(NAVBOX)}
        kept = first_copies(chunks, seen)
        self.assertEqual([chunk.position for chunk in kept], [0, 2, 3])
        self.assertEqual([chunk.id for chunk in kept], [chunks[0].id, chunks[2].id, chunks[3].id])
        self.assertEqual(kept[0].next_id, chunks[2].id)
        self.assertEqual(kept[1].prev_id, chunks[0].id)
        self.assertIsNone(kept[2].next_id)
        self.assertEqual(seen, {text_key(NAVBOX)})

    def test_same_words_under_another_heading_are_a_different_text(self) -> None:
        chunks = chunk_markdown("## Trivia\n\nBarks.\n\n## Gallery\n\nBarks.", WIKI + "Bones", None)
        self.assertEqual(first_copies(chunks, set()), chunks)

    def test_a_text_repeated_on_one_page_is_kept_once(self) -> None:
        chunks = chunk_markdown("## Notes\n\nSame.\n\n## Notes\n\nSame.", WIKI + "Bones", None)
        self.assertEqual([chunk.position for chunk in first_copies(chunks, set())], [0])


class BuildDedupeTests(unittest.TestCase):
    def test_second_copies_of_a_page_are_left_out_in_crawl_order(self) -> None:
        canonicals = {"Jason": "Jason_Duval", "Bones": "Bones", "Jason_Duval": "Jason_Duval"}
        with tempfile.TemporaryDirectory() as folder:
            saved = []
            for name, canonical in canonicals.items():
                path = Path(folder) / f"{name}.html"
                path.write_bytes(_html(WIKI + canonical))
                saved.append((WIKI + name, path))
            kept = index._read_canonical_pages(saved)
        self.assertEqual([url for url, _path in kept], [WIKI + "Bones", WIKI + "Jason_Duval"])

    def test_a_later_page_does_not_emit_a_text_an_earlier_page_stored(self) -> None:
        pages = {
            WIKI + "Bones": f"# Bones\n\nA dog.\n\n{NAVBOX}",
            WIKI + "Lucia": f"# Lucia\n\nA protagonist.\n\n{NAVBOX}\n\n## Trivia\n\nNone yet.",
        }
        stats, emitted, pending = index._Stats(), index._Emitted(), []
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(
                index, "extract_page", lambda html, url: ExtractedPage(pages[url], frozenset())
        ):
            path = Path(folder) / "page.html"
            path.write_bytes(b"")
            extracted = (index.read_page_chunks((url, path, None)) for url in pages)
            for chunks in index._dedupe_and_record_pages(extracted, stats, emitted):
                index._queue_chunks(None, chunks, pending, stats, set(), emitted)
        self.assertEqual([chunk.text for chunk in pending].count(NAVBOX), 1)
        self.assertEqual(stats.repeated_chunks, 1)
        self.assertEqual(emitted.ids, {chunk.id for chunk in pending})
        lucia = [chunk for chunk in pending if chunk.url.startswith(WIKI + "Lucia")]
        self.assertEqual([chunk.position for chunk in lucia], [0, 2])
        self.assertEqual(lucia[0].next_id, lucia[1].id)

    def test_a_near_copy_on_a_later_page_is_stored_with_the_flag(self) -> None:
        body = " ".join(f"word{number}" for number in range(100))
        pages = [
            chunk_markdown(f"# Bones\n\n{body}.", WIKI + "Bones", None),
            chunk_markdown(f"# Bones\n\n{body}!", WIKI + "Bones_(dog)", None),
        ]
        stats, emitted, pending = index._Stats(), index._Emitted(), []
        for chunks in index._dedupe_and_record_pages(iter(pages), stats, emitted):
            index._queue_chunks(None, chunks, pending, stats, set(), emitted)
        self.assertEqual([chunk.qc_flags for chunk in pending], [(), ("near_duplicate",)])
        self.assertEqual(chunk_payload(pending[1])["qc_flags"], ["near_duplicate"])


if __name__ == "__main__":
    unittest.main()
