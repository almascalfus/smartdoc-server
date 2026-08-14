from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pdfplumber
from docx import Document as DocxDocument
from docx.table import Table as DocxTable
from pdfplumber.page import Page as PdfPage
from pdfplumber.table import Table as PdfTable

from backend.utils.logger import logger

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt"}


@dataclass
class LoadedDocument:
    """Represent extracted content and its source metadata."""

    content: str
    source_file: str
    page_number: int | None


def load_document(file_path: str | Path) -> list[LoadedDocument]:
    """
    Load a PDF, DOCX, or TXT document.

    Args:
        file_path: Path to the document.

    Returns:
        A list of LoadedDocument objects containing extracted text
        and source metadata.

    Raises:
        FileNotFoundError: If the document does not exist.
        ValueError: If the file type is unsupported.
    """
    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"Document not found: {path}")

    extension = path.suffix.lower()

    if extension not in SUPPORTED_EXTENSIONS:
        supported_types = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise ValueError(
            f"Unsupported file type: {extension}. Supported types: {supported_types}"
        )

    logger.info("Loading document: %s", path.name)

    if extension == ".pdf":
        return _load_pdf(path)

    if extension == ".docx":
        return _load_docx(path)

    return _load_txt(path)


def _load_pdf(path: Path) -> list[LoadedDocument]:
    """
    Extract text and tables from each page of a PDF document.

    Tables are detected per page and rendered separately as clean,
    pipe-delimited rows, with their bounding boxes excluded from the
    plain-text extraction - otherwise table content would appear twice
    per page: once cleanly structured, once as jumbled inline text
    with column structure and reading order lost.
    """
    documents: list[LoadedDocument] = []

    with pdfplumber.open(path) as pdf:
        for page_number, page in enumerate(pdf.pages, start=1):
            tables = page.find_tables()

            sections: list[str] = []

            page_text = _extract_pdf_page_text(page, tables)

            if page_text:
                sections.append(page_text)

            for table in tables:
                table_text = _render_pdf_table(table)

                if table_text:
                    sections.append(table_text)

            content = "\n\n".join(sections).strip()

            if not content:
                continue

            documents.append(
                LoadedDocument(
                    content=content,
                    source_file=path.name,
                    page_number=page_number,
                )
            )

    logger.info(
        "Loaded %d pages from %s",
        len(documents),
        path.name,
    )

    return documents


def _extract_pdf_page_text(page: PdfPage, tables: list[PdfTable]) -> str:
    """Extract a page's plain text with any detected table regions excluded."""
    if not tables:
        return (page.extract_text() or "").strip()

    bboxes = [table.bbox for table in tables]

    def outside_tables(obj: dict[str, Any]) -> bool:
        return not any(
            bbox[0] <= obj["x0"]
            and obj["x1"] <= bbox[2]
            and bbox[1] <= obj["top"]
            and obj["bottom"] <= bbox[3]
            for bbox in bboxes
        )

    return (page.filter(outside_tables).extract_text() or "").strip()


def _render_pdf_table(table: PdfTable) -> str:
    """Render a detected PDF table as readable, pipe-delimited rows."""
    rows: list[str] = []

    for row in table.extract() or []:
        cells = [(cell or "").strip() for cell in row]

        if any(cells):
            rows.append(" | ".join(cells))

    return "\n".join(rows)


def _load_docx(path: Path) -> list[LoadedDocument]:
    """
    Extract structured text from a DOCX document.

    Headings are rendered as markdown-style heading markers and list
    items as bullet markers, with a blank line ahead of each so the
    text splitter can split on natural section/heading boundaries
    instead of treating the whole document as one flat blob. Tables
    are extracted separately - `document.paragraphs` does not include
    them, so they were previously dropped from ingestion entirely.
    """
    document = DocxDocument(path)

    lines: list[str] = []

    for paragraph in document.paragraphs:
        text = paragraph.text.strip()

        if not text:
            continue

        style_name = paragraph.style.name if paragraph.style else ""

        if style_name.startswith("Heading"):
            lines.append("")
            lines.append(f"{'#' * _heading_level(style_name)} {text}")
        elif style_name.startswith("List"):
            lines.append(f"- {text}")
        else:
            lines.append(text)

    for table in document.tables:
        table_text = _render_docx_table(table)

        if table_text:
            lines.append("")
            lines.append(table_text)

    content = "\n".join(lines).strip()

    if not content:
        logger.warning("No text found in DOCX document: %s", path.name)
        return []

    logger.info("Loaded DOCX document: %s", path.name)

    return [
        LoadedDocument(
            content=content,
            source_file=path.name,
            page_number=None,
        )
    ]


def _heading_level(style_name: str) -> int:
    """Extract the heading level (clamped 1-6) from a style name like 'Heading 2'."""
    digits = "".join(char for char in style_name if char.isdigit())
    level = int(digits) if digits else 1

    return min(max(level, 1), 6)


def _render_docx_table(table: DocxTable) -> str:
    """Render a DOCX table as readable, pipe-delimited rows."""
    rows: list[str] = []

    for row in table.rows:
        cells = [cell.text.strip() for cell in row.cells]

        if any(cells):
            rows.append(" | ".join(cells))

    return "\n".join(rows)


def _load_txt(path: Path) -> list[LoadedDocument]:
    """Extract text from a TXT document."""
    content = path.read_text(encoding="utf-8").strip()

    if not content:
        logger.warning("No text found in TXT document: %s", path.name)
        return []

    logger.info("Loaded TXT document: %s", path.name)

    return [
        LoadedDocument(
            content=content,
            source_file=path.name,
            page_number=None,
        )
    ]
