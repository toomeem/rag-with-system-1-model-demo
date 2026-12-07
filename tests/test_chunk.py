import unittest

import tiktoken

from s1rag.ingest.chunk import MAX_TOKENS, MIN_TOKENS, chunk_markdown

URL = "https://example.test/w/Page"
_ENCODER = tiktoken.get_encoding("cl100k_base")


def _tokens(text: str) -> int:
    return len(_ENCODER.encode_ordinary(text))


class ChunkTests(unittest.TestCase):
    def test_short_page_stays_one_chunk(self) -> None:
        text = "# Page\n\n" + "\n\n".join(["Lucia met Jason in Leonida."] * 4)
        chunks = chunk_markdown(text, URL, "primary")
        self.assertEqual(len(chunks), 1)
        self.assertLess(_tokens(chunks[0].text), MIN_TOKENS)
        self.assertEqual(chunks[0].source_role, "primary")
        self.assertEqual(chunks[0].position, 0)
        self.assertIsNone(chunks[0].prev_id)
        self.assertIsNone(chunks[0].next_id)

    def test_headings_stack_and_anchors(self) -> None:
        text = (
            "Before any heading.\n\n"
            "# *Grand Theft Auto VI*\n\n"
            "Intro.\n\n"
            "## Plot ##\n\n"
            "Lucia and Jason.\n\n"
            "### Vehicles\n\n"
            "Cars.\n\n"
            "#### Trim\n\n"
            "Still vehicles.\n\n"
            "## Rock & Roll\n\n"
            "Body.\n\n"
            "## Notes\n\n"
            "A.\n\n"
            "## Notes\n\n"
            "B.\n"
        )
        chunks = chunk_markdown(text, URL, "distractor")
        paths = [chunk.section_path for chunk in chunks]
        self.assertEqual(paths[0], ())
        self.assertEqual(chunks[0].url, URL)
        self.assertEqual(paths[1], ("Grand Theft Auto VI",))
        self.assertTrue(chunks[1].url.endswith("#Grand_Theft_Auto_VI"))
        self.assertEqual(paths[2], ("Grand Theft Auto VI", "Plot"))
        self.assertTrue(chunks[2].url.endswith("#Plot"))
        vehicles = next(chunk for chunk in chunks if chunk.section_path[-1:] == ("Vehicles",))
        self.assertIn("#### Trim", vehicles.text)
        self.assertIn("Still vehicles.", vehicles.text)
        rock = next(chunk for chunk in chunks if chunk.section_path[-1:] == ("Rock & Roll",))
        self.assertIn("Rock_%26_Roll", rock.url)
        notes = [chunk for chunk in chunks if chunk.section_path[-1:] == ("Notes",)]
        self.assertTrue(notes[0].url.endswith("#Notes"))
        self.assertTrue(notes[1].url.endswith("#Notes_2"))
        self.assertTrue(all(chunk.source_role == "distractor" for chunk in chunks))

    def test_fenced_heading_is_not_a_section(self) -> None:
        text = "# Title\n\n```\n## Nope\n```\n\nIntro stays.\n\n## Real\n\nYes.\n"
        chunks = chunk_markdown(text, URL, None)
        self.assertEqual([chunk.section_path for chunk in chunks], [("Title",), ("Title", "Real")])
        self.assertIn("## Nope", chunks[0].text)
        self.assertIsNone(chunks[0].source_role)

    def test_long_section_windows_overlap(self) -> None:
        paragraph = " ".join(["alpha"] * 180)
        text = "# Page\n\n" + "\n\n".join([paragraph] * 8)
        chunks = chunk_markdown(text, URL, "primary")
        self.assertGreater(len(chunks), 1)
        for chunk in chunks[:-1]:
            count = _tokens(chunk.text)
            self.assertGreaterEqual(count, MIN_TOKENS)
            self.assertLessEqual(count, MAX_TOKENS)
        for prev, nxt in zip(chunks, chunks[1:]):
            self.assertIn(prev.text[-40:], nxt.text)
            self.assertEqual(prev.next_id, nxt.id)
            self.assertEqual(nxt.prev_id, prev.id)
        self.assertIsNone(chunks[0].prev_id)
        self.assertIsNone(chunks[-1].next_id)
        self.assertEqual([chunk.position for chunk in chunks], list(range(len(chunks))))

    def test_unbroken_text_stays_within_max(self) -> None:
        text = "# T\n\n" + ("abc" * 8000)
        chunks = chunk_markdown(text, URL, "primary")
        self.assertGreater(len(chunks), 1)
        for chunk in chunks:
            self.assertLessEqual(_tokens(chunk.text), MAX_TOKENS)
        again = chunk_markdown(text, URL, "primary")
        self.assertEqual([chunk.id for chunk in chunks], [chunk.id for chunk in again])


if __name__ == "__main__":
    unittest.main()
