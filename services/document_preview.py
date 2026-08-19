import html
from pathlib import Path

import openpyxl

from backend.services.document_loader import convert_to_pdf

_TABLE_STYLE = """
    body { font-family: -apple-system, sans-serif; margin: 0; padding: 1rem; color: #1a1a1a; }
    h2 { font-size: 0.95rem; font-weight: 600; margin: 1.5rem 0 0.5rem; }
    h2:first-child { margin-top: 0; }
    table { border-collapse: collapse; margin-bottom: 1rem; }
    td { border: 1px solid #d4d4d8; padding: 4px 10px; font-size: 0.85rem; white-space: pre; }
    tr:nth-child(even) { background: #fafafa; }
"""


def render_xlsx_html(path: Path) -> str:
    """
    Render every non-empty sheet in an XLSX workbook as an HTML table.

    `data_only=True` shows each cell's last-calculated value rather than
    its formula source - a viewer wants to see what a formula came out
    to, not its literal `=SUM(A1:A9)` text.

    Raises:
        ValueError: If the file cannot be read as an XLSX workbook.
    """
    try:
        workbook = openpyxl.load_workbook(path, data_only=True, read_only=True)
    except Exception as exc:
        raise ValueError(f"Could not read {path.name} as an XLSX workbook: {exc}") from exc

    sections: list[str] = []

    try:
        for sheet in workbook.worksheets:
            rows_html: list[str] = []

            for row in sheet.iter_rows():
                cells = ["" if cell.value is None else str(cell.value) for cell in row]

                if not any(cell.strip() for cell in cells):
                    continue

                cells_html = "".join(f"<td>{html.escape(cell)}</td>" for cell in cells)
                rows_html.append(f"<tr>{cells_html}</tr>")

            if not rows_html:
                continue

            sections.append(
                f"<h2>{html.escape(sheet.title)}</h2><table>{''.join(rows_html)}</table>"
            )
    finally:
        workbook.close()

    body = "".join(sections) or "<p>This workbook has no data to show.</p>"

    return f"<!doctype html><html><head><meta charset='utf-8'><style>{_TABLE_STYLE}</style></head><body>{body}</body></html>"


def convert_pptx_to_pdf_bytes(path: Path) -> bytes:
    """
    Convert a PPTX presentation to PDF and return its raw bytes, for
    serving directly to the browser's native PDF viewer.

    Raises:
        ValueError: If LibreOffice is not installed or the conversion
            fails or times out.
    """
    converted_pdf_path = convert_to_pdf(path)

    try:
        return converted_pdf_path.read_bytes()
    finally:
        converted_pdf_path.unlink(missing_ok=True)
