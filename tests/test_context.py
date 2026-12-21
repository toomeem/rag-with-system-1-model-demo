import unittest

from s1rag.pipeline.generate import build_context
from tests.support import chunk


class BuildContextTests(unittest.TestCase):
    def test_numbers_sources_from_one_in_the_given_order(self) -> None:
        context = build_context([chunk("Lucia", section_path=("Lucia", "Biography")), chunk("Jason")])
        self.assertEqual(
            context,
            "[1] https://gta.wiki/w/Lucia\n"
            "Lucia › Biography\n"
            "text of Lucia\n"
            "\n"
            "[2] https://gta.wiki/w/Jason\n"
            "Page\n"
            "text of Jason",
        )

    def test_chunk_before_any_heading_has_no_section_line(self) -> None:
        context = build_context([chunk("Intro", section_path=())])
        self.assertEqual(context, "[1] https://gta.wiki/w/Intro\ntext of Intro")

    def test_no_chunks_is_an_empty_context(self) -> None:
        self.assertEqual(build_context([]), "")


if __name__ == "__main__":
    unittest.main()
