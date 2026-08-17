import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pdfplumber
from pdfplumber.page import Page as PdfPage
from pdfplumber.table import Table as PdfTable

from backend.utils.logger import logger

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt"}

_LIBREOFFICE_TIMEOUT_SECONDS = 120

_LIBREOFFICE_BINARY_CANDIDATES = (
    "soffice",
    "libreoffice",
    "/Applications/LibreOffice.app/Contents/MacOS/soffice",
)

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


def _load_pdf(path: Path, source_name: str | None = None) -> list[LoadedDocument]:
    """
    Extract text and tables from each page of a PDF document.

    Tables are detected per page and rendered separately as clean,
    pipe-delimited rows, with their bounding boxes excluded from the
    plain-text extraction - otherwise table content would appear twice
    per page: once cleanly structured, once as jumbled inline text
    with column structure and reading order lost.

    Args:
        path: Path to the PDF to read.
        source_name: Filename to record as the source. Defaults to
            `path.name`; used by DOCX ingestion to cite the original
            `.docx` filename instead of its converted temp PDF's name.
    """
    name = source_name or path.name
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
                    source_file=name,
                    page_number=page_number,
                )
            )

    logger.info(
        "Loaded %d pages from %s",
        len(documents),
        name,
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
    Extract page-accurate text and tables from a DOCX document.

    DOCX stores no fixed page boundaries in its XML - Word computes
    pagination dynamically at render/print time from fonts, margins,
    and page size, none of which is saved in the file. The only way to
    get real, citation-worthy page numbers is to render the document
    the way Word would and see where pages actually fall, so the file
    is converted to PDF via headless LibreOffice and then processed
    with the same page-accurate extraction used for native PDFs.

    Raises:
        ValueError: If LibreOffice is not installed or the conversion
            fails or times out.
    """
    converted_pdf_path = _convert_docx_to_pdf(path)

    try:
        return _load_pdf(converted_pdf_path, source_name=path.name)
    finally:
        converted_pdf_path.unlink(missing_ok=True)


def _find_libreoffice_binary() -> str:
    """Locate a usable headless LibreOffice binary."""
    for candidate in _LIBREOFFICE_BINARY_CANDIDATES:
        resolved = (
            candidate
            if candidate.startswith("/") and Path(candidate).exists()
            else shutil.which(candidate)
        )

        if resolved:
            return resolved

    raise ValueError(
        "DOCX ingestion requires LibreOffice for page-accurate extraction, "
        "but no LibreOffice installation was found. Install it (e.g. "
        "`brew install --cask libreoffice` on macOS, or "
        "`apt-get install libreoffice` on Linux) and ensure `soffice` is "
        "on PATH."
    )


def _convert_docx_to_pdf(path: Path) -> Path:
    """
    Render a DOCX file to PDF using headless LibreOffice.

    Each conversion runs with its own temporary user profile
    (`-env:UserInstallation`) so concurrent uploads don't collide on
    LibreOffice's shared profile lock.
    """
    binary = _find_libreoffice_binary()

    with (
        tempfile.TemporaryDirectory(prefix="smartdoc_docx2pdf_") as output_dir,
        tempfile.TemporaryDirectory(prefix="smartdoc_lo_profile_") as profile_dir,
    ):
        try:
            result = subprocess.run(
                [
                    binary,
                    "--headless",
                    "--norestore",
                    f"-env:UserInstallation=file://{profile_dir}",
                    "--convert-to",
                    "pdf",
                    "--outdir",
                    output_dir,
                    str(path),
                ],
                capture_output=True,
                text=True,
                timeout=_LIBREOFFICE_TIMEOUT_SECONDS,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise ValueError(
                f"Converting {path.name} to PDF timed out after "
                f"{_LIBREOFFICE_TIMEOUT_SECONDS}s."
            ) from exc

        if result.returncode != 0:
            detail = result.stderr.strip() or result.stdout.strip()
            raise ValueError(
                f"LibreOffice failed to convert {path.name} to PDF: {detail}"
            )

        converted_path = Path(output_dir) / f"{path.stem}.pdf"

        if not converted_path.exists():
            raise ValueError(f"LibreOffice did not produce a PDF for {path.name}.")

        # Copy out of the temp dirs before they're cleaned up on exit.
        final_fd, final_name = tempfile.mkstemp(suffix=".pdf")
        final_path = Path(final_name)

        with open(final_fd, "wb") as final_file:
            final_file.write(converted_path.read_bytes())

        return final_path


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
