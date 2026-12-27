"""Find the blanks in a Word, Excel or PDF template and write answers back into them.

The original file is edited in place, so its layout, styles and formulas survive. PDFs are handled in pdf_form.py.
"""

from __future__ import annotations

import io
import re
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import date

from .documents import DocumentError, cell_text, check_size, suffix

MAX_SLOTS = 200
PLACEHOLDER = re.compile(r"\{\{[^{}\n]{1,80}\}\}|\[[^\[\]\n]{1,80}\]|_{3,}")
ISO_DATE = re.compile(r"\d{4}-\d{2}-\d{2}$")
NUMBER = re.compile(r"-?\d+(?:\.\d+)?$")


@dataclass
class Slot:
    id: str
    label: str
    column: str   # slots sharing a column share one meaning
    group: str    # slots in a group are answered together
    group_label: str
    ref: str

    def dict(self) -> dict:
        return asdict(self)


@dataclass
class Template:
    name: str
    kind: str
    outline: str
    slots: list[Slot]


def parse_template(name: str, data: bytes) -> Template:
    kind = suffix(name)
    if kind not in {".docx", ".xlsx", ".pdf"}:
        raise DocumentError("Templates must be Word (.docx), Excel (.xlsx) or PDF files.")
    check_size(name, data)
    try:
        if kind == ".pdf":
            from .pdf_form import pdf_slots
            outline, slots = pdf_slots(data)
        else:
            outline, slots = (_docx_slots if kind == ".docx" else _xlsx_slots)(data)
    except DocumentError:
        raise
    except Exception as exc:
        raise DocumentError(f"{name} could not be read as a template.") from exc
    if not slots:
        raise DocumentError(
            "No blanks were found. Leave table cells empty, or mark blanks with [Name] or ____.")
    if len(slots) > MAX_SLOTS:
        raise DocumentError(f"This template has {len(slots)} blanks; the limit is {MAX_SLOTS}.")
    return Template(name, kind, outline, slots)


def slot_list() -> tuple[list[Slot], Callable[..., str]]:
    """An empty list of blanks, and a function that adds one and returns its mark for the outline."""
    slots: list[Slot] = []

    def add(**kwargs) -> str:
        slot = Slot(id=f"S{len(slots) + 1}", **kwargs)
        slots.append(slot)
        return f"<{slot.id}>"

    return slots, add


def table_slots(index: int, rows: list[list[str]], add: Callable[..., str],
                header: list[str] | None = None) -> tuple[list[str], list[str] | None]:
    """One slot for each empty cell. Returns the rows with their marks, and the column titles."""
    first = rows[0] if rows else []
    if header is None and len(first) > 1 and all(first) and len(rows) > 1:
        header = first
    outline = []
    for r, texts in enumerate(rows):
        row_label = next((text for text in texts if text), "")
        rendered = []
        for c, text in enumerate(texts):
            if text:
                rendered.append(text)
                continue
            title = header[c] if header and c < len(header) else (texts[c - 1] if c else "")
            labelled = bool(row_label) and header is not None
            rendered.append(add(
                label=title or row_label or "Blank",
                column=f"t{index}:{title}",
                group=f"t{index}r{r}" if labelled else f"t{index}",
                group_label=row_label if labelled else f"Table {index + 1}",
                ref=f"t:{index}:{r}:{c}"))
        outline.append("| " + " | ".join(rendered) + " |")
    return outline, header


# ---------- Word ----------

def _docx_items(doc):
    from docx.table import Table

    paragraphs = tables = 0
    for item in doc.iter_inner_content():
        if isinstance(item, Table):
            yield "table", tables, item
            tables += 1
        else:
            yield "paragraph", paragraphs, item
            paragraphs += 1


def _row_cells(row):
    seen, cells = set(), []
    for cell in row.cells:  # merged cells repeat the same element
        if cell._tc not in seen:
            seen.add(cell._tc)
            cells.append(cell)
    return cells


def _docx_slots(data: bytes) -> tuple[str, list[Slot]]:
    from docx import Document

    outline: list[str] = []
    slots, add = slot_list()

    for kind, index, item in _docx_items(Document(io.BytesIO(data))):
        if kind == "paragraph":
            text, position, rendered = item.text, 0, ""
            for number, match in enumerate(PLACEHOLDER.finditer(text)):
                name = match.group().strip("[]{}_ ") or text[:match.start()].strip(" :") or "Blank"
                rendered += text[position:match.start()] + add(
                    label=name, column=f"p:{name}", group="fields", group_label="Details", ref=f"p:{index}:{number}")
                position = match.end()
            rendered += text[position:]
            if re.fullmatch(r"[^:]{1,60}:\s*", text):
                name = text.strip(" :")
                rendered += add(label=name, column=f"p:{name}", group="fields", group_label="Details", ref=f"p:{index}:end")
            if rendered.strip():
                outline.append(rendered)
            continue

        outline += table_slots(index, [[cell.text.strip() for cell in _row_cells(row)] for row in item.rows], add)[0]
    return "\n".join(outline), slots


def _export_docx(data: bytes, values: dict[str, str]) -> bytes:
    from docx import Document

    doc = Document(io.BytesIO(data))
    items = {(kind, index): item for kind, index, item in _docx_items(doc)}
    paragraph_edits: dict[int, dict[str, str]] = {}
    for ref, value in values.items():
        parts = ref.split(":")
        if parts[0] == "t":
            cell = _row_cells(items["table", int(parts[1])].rows[int(parts[2])])[int(parts[3])]
            paragraph = cell.paragraphs[0]
            lines = value.split("\n")
            run = paragraph.runs[0] if paragraph.runs else paragraph.add_run()
            run.text = lines[0]
            for line in lines[1:]:
                cell.add_paragraph(line, style=paragraph.style)
        else:
            paragraph_edits.setdefault(int(parts[1]), {})[parts[2]] = value
    for index, edits in paragraph_edits.items():
        _fill_paragraph(items["paragraph", index], edits)
    output = io.BytesIO()
    doc.save(output)
    return output.getvalue()


def _fill_paragraph(paragraph, edits: dict[str, str]) -> None:
    if "end" in edits:
        paragraph.add_run(" " + edits["end"])
    matches = list(PLACEHOLDER.finditer(paragraph.text))
    # Work backwards so earlier offsets stay valid. A placeholder may span runs.
    for number in range(len(matches) - 1, -1, -1):
        if str(number) not in edits:
            continue
        start, end = matches[number].span()
        offset, written = 0, False
        for run in paragraph.runs:
            length = len(run.text)
            left, right = max(start - offset, 0), min(end - offset, length)
            if left < right:
                run.text = run.text[:left] + ("" if written else edits[str(number)]) + run.text[right:]
                written = True
            offset += length


# ---------- Excel ----------

def _xlsx_slots(data: bytes) -> tuple[str, list[Slot]]:
    from openpyxl import load_workbook
    from openpyxl.cell.cell import MergedCell

    workbook = load_workbook(io.BytesIO(data))
    outline: list[str] = []
    slots, add = slot_list()

    for s, sheet in enumerate(workbook.worksheets):
        if sheet.max_row > 1000 or sheet.max_column > 50:
            raise DocumentError("The template sheet is too large.")
        outline.append(f"Sheet: {sheet.title}")
        header: dict[int, str] = {}
        for row in sheet.iter_rows():
            texts = {cell.column: cell_text(cell.value) for cell in row if not isinstance(cell, MergedCell)}
            filled = {column: text for column, text in texts.items() if text}
            if len(filled) >= 3 and not any(text.startswith("=") for text in filled.values()):
                # Three or more titles side by side start a table.
                header = filled
                outline.append(f"Row {row[0].row}: " + " | ".join(filled.values()))
                continue
            in_table = bool(header) and (not filled or all(text.startswith("=") for text in filled.values()))
            if header and not in_table:
                header = {}  # a labelled row such as "Total" ends the table
            rendered = []
            for cell in row:
                if isinstance(cell, MergedCell):
                    continue
                text = texts[cell.column]
                if text:
                    rendered.append("(formula)" if text.startswith("=") else text)
                    continue
                left = texts.get(cell.column - 1, "")
                if in_table and cell.column in header:
                    title = header[cell.column]
                    rendered.append(f"{title}=" + add(
                        label=title, column=f"x{s}:{title}", group=f"x{s}t{min(header)}",
                        group_label="Table rows", ref=f"x:{s}:{cell.coordinate}"))
                elif not in_table and left.rstrip().endswith(":"):
                    title = left.strip(" :")
                    rendered.append(add(
                        label=title, column=f"x{s}:{title}", group="fields", group_label="Details",
                        ref=f"x:{s}:{cell.coordinate}"))
            if rendered:
                outline.append(f"Row {row[0].row}: " + " | ".join(rendered))
    return "\n".join(outline), slots


def _export_xlsx(data: bytes, values: dict[str, str]) -> bytes:
    from openpyxl import load_workbook

    workbook = load_workbook(io.BytesIO(data))
    for ref, value in values.items():
        _, sheet, coordinate = ref.split(":")
        cell = workbook.worksheets[int(sheet)][coordinate]
        if NUMBER.match(value):
            cell.value = float(value) if "." in value else int(value)
        elif ISO_DATE.match(value):
            try:
                cell.value = date.fromisoformat(value)
                if cell.number_format == "General":
                    cell.number_format = "yyyy-mm-dd"
            except ValueError:
                cell.value = value
        else:
            cell.value = value
            cell.data_type = "s"  # never let filled text become a formula
    output = io.BytesIO()
    workbook.save(output)
    return output.getvalue()


def export_template(name: str, data: bytes, answers: dict[str, str]) -> bytes:
    template = parse_template(name, data)
    refs = {slot.id: slot.ref for slot in template.slots}
    unknown = set(answers) - set(refs)
    if unknown:
        raise DocumentError("The answers do not belong to this template.")
    values = {refs[slot_id]: value.strip() for slot_id, value in answers.items() if value and value.strip()}
    if template.kind == ".pdf":
        from .pdf_form import export_pdf
        return export_pdf(data, values, {slot.ref: slot.label for slot in template.slots})
    return (_export_docx if template.kind == ".docx" else _export_xlsx)(data, values)
