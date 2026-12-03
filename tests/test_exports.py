"""Tests for the Excel table and Word reference-list downloads."""

import io
from datetime import date

from docx import Document
from openpyxl import load_workbook

from schemas.research import ResearchDocument, ResearchSection
from schemas.source import Source, SourceType
from tools.reference_export import apa_author, apa_reference, export_references_docx
from tools.table_export import to_xlsx

ACCESSED = date(2026, 12, 3)


def _paper(**extra) -> Source:
    fields = dict(title="Microplastics in human carotid plaque", url="https://example.org/paper",
                  snippet="...", source_type=SourceType.ACADEMIC,
                  authors=["Raffaele Marfella", "Ada K. Lovelace"], year=2024,
                  venue="New England Journal of Medicine", doi="10.1056/NEJMoa2309822")
    fields.update(extra)
    return Source(**fields)


def _text(pieces) -> str:
    return "".join(text for text, _ in pieces)


class TestApaReferences:

    def test_author_names(self):
        assert apa_author("Ada K. Lovelace") == "Lovelace, A. K."
        assert apa_author("Jean-Paul Sartre") == "Sartre, J.-P."
        assert apa_author("Lovelace, Ada") == "Lovelace, A."
        assert apa_author("WHO") == "WHO"

    def test_journal_article(self):
        pieces = apa_reference(_paper(), ACCESSED)
        assert _text(pieces) == ("Marfella, R., & Lovelace, A. K. (2024). Microplastics in human carotid plaque. "
                                 "New England Journal of Medicine. https://doi.org/10.1056/NEJMoa2309822")
        assert ("New England Journal of Medicine", True) in pieces  # journal name in italics

    def test_arxiv_preprint_without_doi(self):
        pieces = apa_reference(_paper(venue="arXiv", doi=None, authors=["Ann Lee"],
                                      url="https://arxiv.org/abs/2501.00001"), ACCESSED)
        assert _text(pieces) == ("Lee, A. (2024). Microplastics in human carotid plaque [Preprint]. "
                                 "arXiv. https://arxiv.org/abs/2501.00001")

    def test_more_than_twenty_authors(self):
        authors = [f"Ann Person{i}" for i in range(1, 24)]
        text = _text(apa_reference(_paper(authors=authors), ACCESSED))
        assert "Person19, A., . . . Person23, A. (2024)" in text
        assert "Person20" not in text

    def test_web_page_has_no_date_and_access_date(self):
        web = Source(title="Microplastics and health", url="https://www.who.int/news/item/1",
                     snippet="...", source_type=SourceType.GOVERNMENT)
        pieces = apa_reference(web, ACCESSED)
        assert pieces[0] == ("Microplastics and health.", True)
        assert _text(pieces).endswith("(n.d.). World Health Organization. Retrieved December 3, 2026, "
                                      "from https://www.who.int/news/item/1")

    def test_web_page_cleanups(self):
        def ref(title, url):
            return _text(apa_reference(Source(title=title, url=url, snippet="...", source_type=SourceType.OTHER),
                                       ACCESSED))
        assert ref("Open collaboration on microplastics | PLOS Biology", "https://doi.org/10.1371/x") ==             "Open collaboration on microplastics. (n.d.). https://doi.org/10.1371/x"
        assert ref("Microplastics in tissue samples", "https://pubmed.ncbi.nlm.nih.gov/42561358?fc=1&v=2")             .endswith("(n.d.). PubMed. Retrieved December 3, 2026, from https://pubmed.ncbi.nlm.nih.gov/42561358")
        assert ref("Microplastics review", "https://www.ncbi.nlm.nih.gov/pmc/articles/PMC1/")             .startswith("Microplastics review. (n.d.). PubMed Central.")

    def test_docx_is_sorted_with_hanging_indent(self):
        document = ResearchDocument(topic="Microplastics", audience="Student", depth="Basic", sections=[
            ResearchSection(title="Intro", summary="...", sources=[
                Source(title="Zebra page", url="https://z.example.com", snippet="...", source_type=SourceType.OTHER),
                _paper(),
                _paper(),  # duplicate URL appears once
            ]),
        ])
        doc = Document(io.BytesIO(export_references_docx(document, "Microplastics", ACCESSED)))
        texts = [p.text for p in doc.paragraphs]
        assert texts[0] == "References"
        entries = texts[2:]
        assert len(entries) == 2
        assert entries[0].startswith("Marfella") and entries[1].startswith("Zebra page")
        assert doc.paragraphs[2].paragraph_format.first_line_indent < 0


class TestExcelTables:

    def test_header_links_and_text_cells(self):
        data = to_xlsx("Paper table", ["Title", "Year", "URL"],
                       [["=1+1 looks like a formula", 2024, "https://example.org/p"]],
                       widths=[40, 8, 30], link_column="URL")
        ws = load_workbook(io.BytesIO(data)).active
        assert ws.title == "Paper table"
        assert [c.value for c in ws[1]] == ["Title", "Year", "URL"]
        assert ws["A1"].font.bold and ws.freeze_panes == "A2"
        assert ws["A2"].value == "=1+1 looks like a formula" and ws["A2"].data_type == "s"
        assert ws["B2"].value == 2024
        assert ws["C2"].hyperlink.target == "https://example.org/p"
        assert ws.column_dimensions["A"].width == 40

    def test_control_characters_are_removed(self):
        ws = load_workbook(io.BytesIO(to_xlsx("T", ["A"], [["bad\x01text"]]))).active
        assert ws["A2"].value == "badtext"
