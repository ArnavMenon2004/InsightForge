"""
Excel (.xlsx) export of the paper tables: a bold, frozen header row, set column
widths, wrapped text and clickable links, so the file is readable as soon as it
opens. No LLM calls; cells are written as plain text, never as formulas.
"""
from __future__ import annotations

import io
from collections.abc import Sequence

from openpyxl import Workbook
from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

_HEADER_FILL = PatternFill("solid", start_color="DCE6F1")
_WRAP = Alignment(wrap_text=True, vertical="top")


def _clean(value) -> object:
    if value is None:
        return ""
    if isinstance(value, (int, float)):
        return value
    return ILLEGAL_CHARACTERS_RE.sub("", str(value))


def to_xlsx(
    sheet_title: str,
    headers: Sequence[str],
    rows: Sequence[Sequence[object]],
    widths: Sequence[int] | None = None,
    link_column: str | None = None,
) -> bytes:
    """Build a one-sheet workbook. *widths* are in characters; *link_column*
    names a header whose cells are web addresses to make clickable."""
    wb = Workbook()
    ws = wb.active
    ws.title = sheet_title[:31]
    ws.append(list(headers))
    for cell in ws[1]:
        cell.font = Font(bold=True)
        cell.fill = _HEADER_FILL
        cell.alignment = _WRAP

    link_index = list(headers).index(link_column) if link_column else None
    for r, row in enumerate(rows, start=2):
        for c, value in enumerate(row, start=1):
            cell = ws.cell(row=r, column=c)
            cell.value = _clean(value)
            if isinstance(cell.value, str):
                cell.data_type = "s"  # text that starts with "=" stays text, not a formula
            cell.alignment = _WRAP
            if link_index is not None and c - 1 == link_index and str(cell.value).startswith(("http://", "https://")):
                cell.hyperlink = str(cell.value)
                cell.style = "Hyperlink"
                cell.alignment = _WRAP

    for c, width in enumerate(widths or [], start=1):
        ws.column_dimensions[get_column_letter(c)].width = width
    ws.freeze_panes = "A2"
    if rows:
        ws.auto_filter.ref = ws.dimensions

    buffer = io.BytesIO()
    wb.save(buffer)
    return buffer.getvalue()


XLSX_MIME = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
