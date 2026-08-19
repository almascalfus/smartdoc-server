"""
Tests for the XLSX and PPTX additions to backend/services/document_loader.py.

XLSX extraction is tested for real (openpyxl is fast, pure-Python, and
needs no external binary). PPTX goes through headless LibreOffice, the
same conversion path DOCX ingestion already uses and which was already
exercised for real in earlier phases' manual testing (see
test_documents.py's module docstring) - so here only the dispatch and
temp-file cleanup around that conversion are tested, with the
conversion call itself mocked.
"""

import openpyxl
import pytest

from backend.services import document_loader
from backend.services.document_loader import LoadedDocument, load_document


def test_load_xlsx_extracts_one_chunk_per_data_row_labeled_by_header(tmp_path):
    workbook = openpyxl.Workbook()
    sheet1 = workbook.active
    sheet1.title = "Employees"
    sheet1.append(["Name", "Role"])
    sheet1.append(["Alice", "Engineer"])
    sheet1.append(["Bob", "Designer"])

    workbook.create_sheet("Empty")  # left blank on purpose

    path = tmp_path / "roster.xlsx"
    workbook.save(path)

    documents = load_document(path)

    # The empty sheet contributes nothing; the header row isn't a data
    # row itself, so "Employees" contributes exactly its 2 data rows -
    # each its own chunk, not the whole sheet flattened into one.
    assert len(documents) == 2
    assert all(doc.source_file == "roster.xlsx" for doc in documents)

    alice_doc = next(doc for doc in documents if "Alice" in doc.content)
    bob_doc = next(doc for doc in documents if "Bob" in doc.content)
    assert "Sheet: Employees" in alice_doc.content
    assert "Name: Alice" in alice_doc.content
    assert "Role: Engineer" in alice_doc.content

    # page_number is the actual Excel row number (1 = header, so Alice -
    # the first data row - is row 2) rather than a per-sheet constant:
    # RAGChain's citation list dedupes by (source_file, page_number), so
    # every row sharing one value would collapse an answer's citations
    # down to a single row regardless of how many actually backed it.
    assert alice_doc.page_number == 2
    assert bob_doc.page_number == 3


def test_load_xlsx_gives_each_row_a_focused_chunk_not_a_diluted_whole_sheet(tmp_path):
    """Regression test: an earlier version rendered a whole sheet as one
    pipe-delimited blob, one LoadedDocument per sheet. That made a
    specific row's data semantically invisible to retrieval - a general
    embedding model reduces the whole blob to one vector, blurred across
    every row, so a question about one specific row scored far below the
    similarity threshold even though the answer was right there in the
    text. Each row must be its own chunk, mentioning only that row's
    values - never bundled in with unrelated rows from the same sheet."""
    workbook = openpyxl.Workbook()
    sheet = workbook.active
    sheet.append(["First Name", "Last Name", "Age"])
    sheet.append(["Mara", "Hashimoto", 25])
    sheet.append(["Dulce", "Abril", 32])

    path = tmp_path / "people.xlsx"
    workbook.save(path)

    documents = load_document(path)

    assert len(documents) == 2
    mara_doc = next(doc for doc in documents if "Mara" in doc.content)
    dulce_doc = next(doc for doc in documents if "Dulce" in doc.content)

    assert "Dulce" not in mara_doc.content
    assert "Mara" not in dulce_doc.content
    assert "Age: 25" in mara_doc.content
    assert "Age: 32" in dulce_doc.content


def test_load_xlsx_drops_columns_with_no_header(tmp_path):
    workbook = openpyxl.Workbook()
    sheet = workbook.active
    sheet.append(["Name", None, "Role"])  # column B has no header
    sheet.append(["Alice", "unlabeled value", "Engineer"])

    path = tmp_path / "roster.xlsx"
    workbook.save(path)

    documents = load_document(path)

    assert len(documents) == 1
    assert "unlabeled value" not in documents[0].content
    assert "Name: Alice" in documents[0].content
    assert "Role: Engineer" in documents[0].content


def test_load_xlsx_sheet_with_only_a_header_contributes_nothing(tmp_path):
    workbook = openpyxl.Workbook()
    workbook.active.append(["Name", "Role"])  # header only, no data rows

    path = tmp_path / "header-only.xlsx"
    workbook.save(path)

    assert load_document(path) == []


def test_load_xlsx_reads_computed_values_not_formulas(tmp_path):
    workbook = openpyxl.Workbook()
    sheet = workbook.active
    sheet.append(["A", "B", "Total"])
    sheet.append([2, 3, "=A1+A2"])

    path = tmp_path / "totals.xlsx"
    workbook.save(path)

    # A workbook openpyxl writes itself has no cached formula result for
    # the Total cell (only Excel actually evaluates formulas), so with
    # data_only=True that cell reads as blank here rather than as a
    # computed 5 - this test's real job is guarding against the *literal
    # formula string* ever leaking into extracted content, which is what
    # data_only=True exists to prevent: without it, this cell would
    # extract as the useless literal text "=A1+A2" instead.
    documents = load_document(path)
    assert documents  # the data row still isn't empty (A/B have values)
    assert "=A1+A2" not in documents[0].content


def test_load_pptx_converts_via_libreoffice_then_extracts_like_a_pdf(tmp_path, monkeypatch):
    fake_pptx = tmp_path / "deck.pptx"
    fake_pptx.write_bytes(b"not a real pptx - conversion is mocked")

    converted_pdf = tmp_path / "converted.pdf"
    converted_pdf.write_bytes(b"fake pdf bytes")

    monkeypatch.setattr(document_loader, "convert_to_pdf", lambda path: converted_pdf)

    captured = {}

    def fake_load_pdf(path, source_name=None):
        captured["path"] = path
        captured["source_name"] = source_name
        return [LoadedDocument(content="Slide 1 text", source_file=source_name, page_number=1)]

    monkeypatch.setattr(document_loader, "_load_pdf", fake_load_pdf)

    documents = load_document(fake_pptx)

    assert captured["source_name"] == "deck.pptx"
    assert captured["path"] == converted_pdf
    assert documents[0].content == "Slide 1 text"
    # The intermediate converted PDF is a temp file - cleaned up once used.
    assert not converted_pdf.exists()


def test_load_pptx_surfaces_a_libreoffice_conversion_failure(tmp_path, monkeypatch):
    fake_pptx = tmp_path / "deck.pptx"
    fake_pptx.write_bytes(b"not a real pptx")

    def fake_convert(path):
        raise ValueError(f"LibreOffice failed to convert {path.name} to PDF: boom")

    monkeypatch.setattr(document_loader, "convert_to_pdf", fake_convert)

    with pytest.raises(ValueError, match="LibreOffice failed to convert"):
        load_document(fake_pptx)


def test_xlsx_and_pptx_are_in_the_supported_extensions_set():
    assert ".xlsx" in document_loader.SUPPORTED_EXTENSIONS
    assert ".pptx" in document_loader.SUPPORTED_EXTENSIONS
