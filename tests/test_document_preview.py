"""
Tests for backend/services/document_preview.py - the XLSX->HTML and
PPTX->PDF conversions used by the document preview endpoint (the raw
file itself has no browser-native or client-side renderer for either
type, unlike PDF/DOCX/TXT).

XLSX rendering is tested for real (openpyxl is fast, pure-Python, and
needs no external binary). PPTX conversion goes through headless
LibreOffice - the same conversion path DOCX ingestion already uses, and
which was already exercised for real in earlier phases' manual testing
(see test_documents.py's module docstring) - so here only the
read-and-cleanup behavior around that conversion is tested, with the
conversion call itself mocked.
"""

import openpyxl
import pytest

from backend.services import document_preview


def test_render_xlsx_html_includes_each_sheets_data(tmp_path):
    workbook = openpyxl.Workbook()
    sheet = workbook.active
    sheet.title = "Budget"
    sheet.append(["Item", "Cost"])
    sheet.append(["Laptops", 1200])

    path = tmp_path / "budget.xlsx"
    workbook.save(path)

    html = document_preview.render_xlsx_html(path)

    assert "<table>" in html
    assert "Budget" in html
    assert "Item" in html and "Cost" in html
    assert "Laptops" in html and "1200" in html


def test_render_xlsx_html_skips_empty_sheets(tmp_path):
    workbook = openpyxl.Workbook()
    workbook.active.title = "Empty"  # no rows appended

    path = tmp_path / "empty.xlsx"
    workbook.save(path)

    html = document_preview.render_xlsx_html(path)

    assert "no data to show" in html


def test_render_xlsx_html_escapes_cell_content(tmp_path):
    """A cell containing markup should never be interpreted as HTML by
    the browser rendering this in an iframe."""
    workbook = openpyxl.Workbook()
    workbook.active.append(["<script>alert(1)</script>"])

    path = tmp_path / "unsafe.xlsx"
    workbook.save(path)

    html = document_preview.render_xlsx_html(path)

    assert "<script>alert(1)</script>" not in html
    assert "&lt;script&gt;" in html


def test_render_xlsx_html_rejects_a_non_xlsx_file(tmp_path):
    path = tmp_path / "not-really.xlsx"
    path.write_bytes(b"this is not a real xlsx file")

    with pytest.raises(ValueError, match="Could not read"):
        document_preview.render_xlsx_html(path)


def test_convert_pptx_to_pdf_bytes_reads_and_cleans_up_the_converted_file(tmp_path, monkeypatch):
    converted_pdf = tmp_path / "converted.pdf"
    converted_pdf.write_bytes(b"%PDF-fake-bytes")

    monkeypatch.setattr(document_preview, "convert_to_pdf", lambda path: converted_pdf)

    result = document_preview.convert_pptx_to_pdf_bytes(tmp_path / "deck.pptx")

    assert result == b"%PDF-fake-bytes"
    # The intermediate converted PDF is a temp file - cleaned up once read.
    assert not converted_pdf.exists()
