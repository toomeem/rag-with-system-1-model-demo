import unittest

import lxml.html

from s1rag.ingest.extract import cell_text, extract_markdown, extract_page, infobox_rows

_INFOBOX = """
<div class="infobox-root navigation-not-searchable gtawiki-theme-VI">
  <div class="infobox-subtitle">LOCATION</div>
  <div class="infobox-title">Vice Beach Pier</div>
  <div class="infobox-image-container"><div class="infobox-image-caption">The pier at dusk.</div></div>
  <div class="infobox-group">
    <div class="infobox-row-container">
      <div class="infobox-row-label">Appears in</div>
      <div class="infobox-row-value"><ul><li><i>Grand Theft Auto VI</i></li><li>GTA Online</li></ul></div>
    </div>
    <div class="infobox-row-container">
      <div class="infobox-row-label">Location</div>
      <div class="infobox-row-value"><a href="/w/Vice_Beach">Vice Beach</a>, Vice City</div>
    </div>
  </div>
  <div class="infobox-group">
    <div class="infobox-header">General Specifications</div>
    <div class="infobox-row-container">
      <div class="infobox-row-label">Opening times</div>
      <div class="infobox-row-value">Daytime<br>Weekends only</div>
    </div>
  </div>
  <div class="infobox-group">
    <div class="infobox-header infobox-collapsible-group-header">Map</div>
    <div class="mw-collapsible mw-collapsed"><div class="infobox-image-container"></div></div>
  </div>
  <pre class="infobox-json noexcerpt navigation-not-searchable">{"group1_header":"Business","group1_data1":""}</pre>
</div>
"""

_NAVBOX_JSON = (
    '<pre class="navbox-json noexcerpt navigation-not-searchable">'
    '["Youga Custom","Youga Classic","Taco Van"]</pre>'
)

_BODY = "".join(
    f"<p>The Vice Beach Pier is a landmark in Leonida, paragraph {number}. Lucia and Jason meet there "
    "at night, and the boardwalk shops stay open late during the summer season.</p>"
    for number in range(6)
)

_PAGE = (
    "<!DOCTYPE html><html><head><title>Vice Beach Pier</title></head><body>"
    f'<div class="mw-parser-output"><h1>Vice Beach Pier</h1>{_INFOBOX}{_BODY}{_NAVBOX_JSON}</div>'
    "</body></html>"
)


def _infobox_element() -> lxml.html.HtmlElement:
    return lxml.html.fromstring(_INFOBOX)


class InfoboxRowsTests(unittest.TestCase):
    def test_rows_in_page_order_without_an_empty_group(self) -> None:
        self.assertEqual(
            infobox_rows(_infobox_element()),
            [
                ("Vice Beach Pier", "LOCATION"),
                ("Appears in", "Grand Theft Auto VI; GTA Online"),
                ("Location", "Vice Beach, Vice City"),
                ("General Specifications", ""),
                ("Opening times", "Daytime; Weekends only"),
            ],
        )

    def test_cell_text_keeps_a_semicolon_from_the_page(self) -> None:
        cell = lxml.html.fromstring("<div>Front; rear <b>doors</b></div>")
        self.assertEqual(cell_text(cell), "Front; rear doors")


class ExtractMarkdownTests(unittest.TestCase):
    def test_data_dumps_are_dropped_and_the_infobox_is_a_table(self) -> None:
        markdown = extract_markdown(_PAGE.encode("utf-8"), "https://gta.wiki/w/Vice_Beach_Pier")
        assert markdown is not None
        self.assertNotIn("group1_header", markdown)
        self.assertNotIn("Youga Custom", markdown)
        self.assertIn("| Vice Beach Pier | LOCATION |", markdown)
        self.assertIn("| Appears in | Grand Theft Auto VI; GTA Online |", markdown)
        self.assertIn("| Opening times | Daytime; Weekends only |", markdown)
        self.assertNotIn("| Map |", markdown)
        self.assertIn("Lucia and Jason meet there at night", markdown)

    def test_link_texts_include_a_link_inside_the_infobox(self) -> None:
        html = _PAGE.replace("</h1>", '</h1><p>See <a href="/w/Leonida">the  state\nof Leonida</a>.</p>')
        page = extract_page(html.encode("utf-8"), "https://gta.wiki/w/Vice_Beach_Pier")
        assert page is not None
        self.assertEqual(page.link_texts, {"Vice Beach", "the state of Leonida"})
        self.assertIn("| Location | Vice Beach, Vice City |", page.markdown)


if __name__ == "__main__":
    unittest.main()
