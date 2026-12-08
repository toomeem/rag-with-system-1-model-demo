import unittest

from s1rag.ingest.chunk import Chunk, chunk_markdown
from s1rag.ingest.quality import (
    NEAR_DUPLICATE_BITS,
    band_keys,
    flag_chunks,
    flag_near_duplicates,
    is_banner_line,
    without_banner_lines,
    is_near_duplicate,
    link_text_ratio,
    simhash,
    split_table,
    text_flags,
)

URL = "https://gta.wiki/w/Vice_Beach"
SENTENCE = "The pier in Vice Beach opens at dawn, and the boardwalk shops stay open late through the summer. "
PROSE = SENTENCE * 6


def _flags(text: str, section_path: tuple[str, ...] = ("Vice Beach",), links: frozenset[str] = frozenset()):
    return text_flags(text, section_path, links)


def _chunk(text: str, name: str) -> Chunk:
    return Chunk(name, text, URL, ("Vice Beach",), 0, None, None, "primary")


class TextFlagTests(unittest.TestCase):
    def test_whole_sentences_of_enough_length_raise_no_flag(self) -> None:
        self.assertEqual(_flags(f"## History\n\n{PROSE}"), set())

    def test_short_is_under_60_tokens(self) -> None:
        self.assertEqual(_flags("The pier opens at dawn."), {"short"})

    def test_a_start_in_lower_case_or_an_end_without_a_full_stop_is_mid_sentence(self) -> None:
        self.assertEqual(_flags(f"and the pier stays open. {PROSE}"), {"mid_sentence"})
        self.assertEqual(_flags(f"{PROSE}The boardwalk shops stay open late through the whole of"), {"mid_sentence"})

    def test_a_footnote_or_a_closing_quote_after_the_full_stop_still_ends_the_sentence(self) -> None:
        for ending in ('open late."', "open late.<sup>\\[a\\]</sup>", "open late.*", "open late:"):
            with self.subTest(ending=ending):
                self.assertEqual(_flags(f"{PROSE}The boardwalk shops in Vice Beach stay {ending}"), set())

    def test_a_table_row_a_list_item_or_a_short_last_line_is_not_mid_sentence(self) -> None:
        for last in ("| Opening times | Daytime |", "- the boardwalk shops and the pier at the north end", "—Lucia"):
            with self.subTest(last=last):
                self.assertEqual(_flags(f"{PROSE}\n{last}"), set())

    def test_headings_with_nothing_under_them_are_heading_only(self) -> None:
        self.assertEqual(_flags("## Gallery\n\n### Images"), {"short", "heading_only"})

    def test_the_wiki_chrome_lines_are_banners_and_a_sentence_about_spoilers_on_a_car_is_not(self) -> None:
        for line in (
            "\\[edit | edit source\\]", "\\[edit source\\]", "Jump to navigation", "\t\tJump to search",
            'Retrieved from "https://gta.wiki/w/Rigged_to_Blow?oldid=1808564"', "Advertisement",
            "Warning: this article contains spoilers for the ending.",
            "**Spoiler Warning**: *Plot details, ending details, or both are in the text which follows.*",
        ):
            with self.subTest(line=line):
                self.assertTrue(is_banner_line(line))
        self.assertFalse(is_banner_line("| Spoilers |  | Stock Spoiler | $6,000 |"))

    def test_a_long_line_of_discussion_about_spoilers_is_not_a_banner(self) -> None:
        line = (
            "My feelings on this subject are mixed; we *do* have a spoiler warning on the front page, specifically "
            "for this reason, since we strive to document all details of the story."
        )
        self.assertFalse(is_banner_line(line))

    def test_the_navigation_section_and_rows_of_link_lists_are_navboxes(self) -> None:
        row = "| Group {n} | Mission {n} \\| Job {n} \\| Race {n} \\| Heist {n} and its finale |"
        rows = "\n".join(row.format(n=n) for n in range(9))
        self.assertEqual(_flags(rows), {"navbox"})
        self.assertEqual(_flags(f"## Navigation\n\n{PROSE}", ("Vice Beach", "Navigation")), {"navbox"})

    def test_link_heavy_counts_cells_that_are_a_link_and_nothing_else(self) -> None:
        links = frozenset({"Vice Beach", "Ocean Beach", "Leonida Keys", "Grand Theft Auto VI"})
        listing = "\n".join(f"- {name}" for name in sorted(links) * 4)
        self.assertEqual(_flags(listing, links=links), {"link_heavy"})
        self.assertEqual(_flags(f"{PROSE}\n- *Grand Theft Auto VI*", links=links), set())

    def test_a_heading_the_contents_list_links_to_is_not_link_text(self) -> None:
        self.assertEqual(link_text_ratio(["## Trivia", "The pier is 300 metres long."], {"Trivia"}), 0.0)
        self.assertEqual(link_text_ratio(["| Location | Vice Beach; Leonida |"], {"Vice Beach"}), 10 / 25)


class BannerRemovalTests(unittest.TestCase):
    def test_chrome_lines_are_removed_and_a_chunk_of_only_chrome_is_left_out(self) -> None:
        chunks = [
            Chunk("a", f"## History\n\n\\[edit | edit source\\]\n{PROSE}", URL, ("Vice Beach",), 0, None, "b", "primary"),
            Chunk("b", "Jump to navigation\n\nJump to search", URL, ("Vice Beach",), 1, "a", "c", "primary"),
            Chunk("c", f"{PROSE.strip()}\n\n\n\\[edit source\\]\n\nThe end.", URL, ("Vice Beach",), 2, "b", None, "primary"),
        ]
        kept = without_banner_lines(chunks)
        self.assertEqual([chunk.id for chunk in kept], ["a", "c"])
        self.assertEqual(kept[0].text, f"## History\n\n{PROSE.strip()}")
        self.assertEqual(kept[1].text, f"{PROSE.strip()}\n\nThe end.")
        self.assertEqual((kept[0].next_id, kept[1].prev_id), ("c", "a"))


class SplitTableTests(unittest.TestCase):
    def test_a_table_that_runs_on_from_or_into_a_neighbour_is_split(self) -> None:
        opening = "## Prices\n\n| Part | Price |\n|---|---|\n| Skirts | $500 |"
        self.assertTrue(split_table("| Bumpers | $700 |", opening, None))
        self.assertTrue(split_table(opening, None, "arbon Skirts | $900 |\n| Bumpers | $700 |"))
        self.assertTrue(split_table("Skirts | $900 |\n\nThe end.", opening, "## Trivia"))

    def test_a_whole_table_between_two_sections_is_not(self) -> None:
        table = "## Prices\n\n| Part | Price |\n| Skirts | $500 |"
        self.assertFalse(split_table(table, "Before.", "## Trivia\n\nAfter."))
        self.assertFalse(split_table("| Part | Price |", None, None))

    def test_flag_chunks_flags_both_halves_of_a_table_the_chunker_cut(self) -> None:
        rows = "\n".join(f"| Part number {n} of the body kit | ${n * 100} | Los Santos Customs |" for n in range(120))
        chunks = flag_chunks(chunk_markdown(f"# Sultan\n\n{PROSE}\n\n## Prices\n\n{rows}", URL, "primary"), frozenset())
        self.assertEqual(chunks[0].qc_flags, ())
        self.assertGreater(len(chunks), 2)
        for chunk in chunks[1:]:
            self.assertIn("split_table", chunk.qc_flags)


class NearDuplicateTests(unittest.TestCase):
    def test_a_text_with_one_word_changed_is_within_the_limit_and_another_text_is_not(self) -> None:
        text = " ".join(f"word{n}" for n in range(400))
        nearly = text.replace("word200 ", "other ")
        self.assertLessEqual((simhash(text) ^ simhash(nearly)).bit_count(), NEAR_DUPLICATE_BITS)
        self.assertGreater((simhash(text) ^ simhash(PROSE)).bit_count(), NEAR_DUPLICATE_BITS)

    def test_hashes_within_the_limit_share_a_band(self) -> None:
        value = simhash(PROSE)
        nearby = value ^ 0b1 ^ (1 << 20) ^ (1 << 40)
        seen = {key: [value] for key in band_keys(value)}
        self.assertTrue(is_near_duplicate(nearby, seen))
        self.assertFalse(is_near_duplicate(value ^ 0b1111, seen))

    def test_a_repeat_on_a_later_page_or_the_same_page_is_flagged_and_its_original_is_not(self) -> None:
        text = " ".join(f"word{n}" for n in range(400))
        nearly = text.replace("word200 ", "other ")
        first, new = flag_near_duplicates([_chunk(text, "a"), _chunk(PROSE, "b"), _chunk(nearly, "c")], {})
        self.assertEqual([chunk.qc_flags for chunk in first], [(), (), ("near_duplicate",)])
        recorded = {value for values in new.values() for value in values}
        self.assertEqual(recorded, {simhash(text), simhash(PROSE)})
        later, added = flag_near_duplicates([_chunk(nearly, "d")], new)
        self.assertEqual((later[0].qc_flags, added), (("near_duplicate",), {}))

    def test_near_duplicate_goes_last_among_a_chunks_flags(self) -> None:
        short = _chunk("The pier opens at dawn.", "a")
        seen = {key: [simhash(short.text)] for key in band_keys(simhash(short.text))}
        flagged, _new = flag_near_duplicates(flag_chunks([short], frozenset()), seen)
        self.assertEqual(flagged[0].qc_flags, ("short", "near_duplicate"))


if __name__ == "__main__":
    unittest.main()
