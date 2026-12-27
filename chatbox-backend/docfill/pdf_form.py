"""Find the blanks in a PDF template and write answers onto the original pages.

A PDF with form fields is filled field by field, so it stays editable. In any other PDF the blanks are found from the text
and the ruled lines, and the answers are drawn on top of the page. An answer too long for its place goes on an extra page.
"""

from __future__ import annotations

import io
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path

from .documents import DocumentError
from .template import PLACEHOLDER, Slot, slot_list, table_slots

MAX_PAGES = 30
BLANK = re.compile(PLACEHOLDER.pattern + r"|(?:\.{5,}|…{2,})(?![.…]|\s*\d+\s*$)")  # dots with a number are a table of contents
LABEL = re.compile(r"[^:：]{1,60}[:：]\s*$")
YES = {"yes", "y", "true", "x", "checked", "ja", "oui", "si", "sí", "sì", "sim", "是", "はい", "예"}
READ_ONLY, MULTILINE, RADIO, PUSH_BUTTON, EDITABLE_CHOICE, COMB = 1, 1 << 12, 1 << 15, 1 << 16, 1 << 18, 1 << 24
MARGIN = 36


@dataclass
class Spot:
    """Where one answer goes, measured in points from the top left of the page."""
    page: int
    x0: float
    top: float
    x1: float
    bottom: float
    size: float
    cell: bool = False   # a table cell: text wraps. Otherwise one line.
    cover: float = 0     # hide the printed placeholder first, up to here


@dataclass
class Field:
    """One field of a PDF form."""
    name: str
    kind: str
    page: int
    box: tuple[float, float, float, float]  # x0, top, x1, bottom
    label: str
    options: list[tuple[str, str]] = field(default_factory=list)  # what is stored, what is shown
    max_length: int = 0
    free_text: bool = True


@dataclass
class Piece:
    """Words standing close together on one line. `spans` gives the place of each character."""
    text: str
    spans: list[tuple[float, float]]
    top: float
    bottom: float
    size: float

    @property
    def x0(self) -> float:
        return self.spans[0][0]

    @property
    def x1(self) -> float:
        return self.spans[-1][1]


def _reader(data: bytes):
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(data))
    if reader.is_encrypted and not reader.decrypt(""):
        raise DocumentError("This PDF needs a password. Save a copy without one and add it again.")
    if len(reader.pages) > MAX_PAGES:
        raise DocumentError(f"A PDF template can have at most {MAX_PAGES} pages.")
    return reader


def _upright(data: bytes) -> bytes:
    """Turned or shifted pages are straightened, so that one way of measuring works for reading and writing."""
    from pypdf import PdfWriter, Transformation

    writer = PdfWriter(clone_from=_reader(data))
    for page in writer.pages:
        if page.rotation:
            page.transfer_rotation_to_content()
        left, bottom, right, top = (float(v) for v in page.mediabox)
        if left or bottom:
            page.add_transformation(Transformation().translate(-left, -bottom))
            for box in (page.mediabox, page.cropbox, page.trimbox, page.bleedbox, page.artbox):
                box.lower_left, box.upper_right = (0, 0), (right - left, top - bottom)
    output = io.BytesIO()
    writer.write(output)
    return output.getvalue()


# ---------- reading ----------

def _pieces(page) -> list[list[Piece]]:
    """The text of a page as lines, each split where there is a wide gap."""
    lines: list[list[dict]] = []
    words = page.extract_words(return_chars=True, expand_ligatures=False, x_tolerance=2, y_tolerance=3)
    for word in sorted(words, key=lambda w: (w["bottom"], w["x0"])):
        height = word["bottom"] - word["top"]
        if lines and abs(lines[-1][0]["bottom"] - word["bottom"]) < max(2, height * 0.35):
            lines[-1].append(word)
        else:
            lines.append([word])
    result = []
    for line in lines:
        line.sort(key=lambda w: w["x0"])
        pieces: list[Piece] = []
        for word in line:
            size = word["chars"][0]["size"]
            spans = [(c["x0"], c["x1"]) for c in word["chars"] for _ in c["text"]]
            text = "".join(c["text"] for c in word["chars"])
            if pieces and word["x0"] - pieces[-1].x1 < 1.8 * size:
                last = pieces[-1]
                last.text += " " + text
                last.spans += [(last.x1, word["x0"]), *spans]
                last.top, last.bottom = min(last.top, word["top"]), max(last.bottom, word["bottom"])
            else:
                pieces.append(Piece(text, spans, word["top"], word["bottom"], size))
        result.append(pieces)
    return result


def _rules(page) -> list[tuple[float, float, float]]:
    """Horizontal lines, drawn as lines or as very flat boxes: x0, x1, distance from the top."""
    return [(o["x0"], o["x1"], o["top"]) for o in [*page.lines, *page.rects]
            if o["bottom"] - o["top"] < 2 and o["x1"] - o["x0"] > 40]


def _line_slots(lines: list[list[Piece]], rules, right: float, number: int, add: Callable, spots: dict,
                only_marked: bool = False) -> list[tuple[float, str]]:
    """Blanks in running text: ____, [Name], a label with a colon, or a label followed by a drawn line."""
    outline, above = [], ""
    for pieces in lines:
        rendered = []
        for i, piece in enumerate(pieces):
            limit = pieces[i + 1].x0 - 4 if i + 1 < len(pieces) else right
            following = pieces[i + 1].text if i + 1 < len(pieces) else ""

            def slot(name: str, spot: Spot) -> str:
                name = name.strip(" :：.,;-") or above or "Blank"
                ref = f"p:{len(spots)}"
                spots[ref] = spot
                return add(label=name[-80:], column=f"p:{name}", group="fields", group_label="Details", ref=ref)

            position, text = 0, ""
            for match in BLANK.finditer(piece.text):
                between = piece.text[position:match.start()]
                mark = match.group()
                named = mark.strip("[]{}_ .…")
                x0, x1 = piece.spans[match.start()][0], piece.spans[match.end() - 1][1]
                # An answer may run past a short blank, up to the next printed word.
                after = piece.text[match.end():].strip()
                end = x1 if after else max(x1, limit)
                text += between + slot(named or between or (pieces[i - 1].text if i else ""),
                                       Spot(number, x0, piece.top, end, piece.bottom, piece.size, cover=0 if "_" in mark else x1))
                position = match.end()
            text += piece.text[position:]
            if not position and not only_marked:
                rule = next((r for r in rules if -2 < r[0] - piece.x1 < 60 and -3 < r[2] - piece.bottom < 8
                             and r[1] < limit + 6), None)
                labelled = LABEL.fullmatch(piece.text) and (not following or LABEL.fullmatch(following))
                if (labelled or rule) and (rule[1] if rule else limit) - piece.x1 > 40:
                    x0, x1 = (rule[0] + 2, rule[1]) if rule else (piece.x1 + 4, limit)
                    text += " " + slot(piece.text, Spot(number, x0, piece.top, x1, piece.bottom, piece.size))
            rendered.append(text)
        outline.append((pieces[0].top, "   ".join(rendered)))
        above = " ".join(p.text for p in pieces)[-60:]
    return outline


def _flat_blanks(data: bytes) -> tuple[str, list[Slot], dict[str, Spot]]:
    import pdfplumber

    slots, add = slot_list()
    spots: dict[str, Spot] = {}
    outline: list[str] = []
    tables = characters = 0
    header: list[str] | None = None
    edges: list[float] = []
    with pdfplumber.open(io.BytesIO(_upright(data))) as pdf:
        for number, page in enumerate(pdf.pages):
            characters += len(page.chars)
            sizes = sorted(c["size"] for c in page.chars)
            body = min(max(sizes[len(sizes) // 2], 7), 11) if sizes else 10
            found = [t for t in page.find_tables() if max(sum(c is not None for c in r.cells) for r in t.rows) > 1]
            items: list[tuple[float, str]] = []
            for table in found:
                rows = [[cell for cell in row.cells if cell] for row in table.rows]
                texts = []
                for cells in rows:
                    texts.append([" ".join((page.crop(cell, strict=False).extract_text() or "").split()) for cell in cells])
                left = [cell[0] for cell in rows[0]]
                # A table that goes on from the page before keeps its column titles.
                goes_on = len(left) == len(edges) and all(abs(a - b) < 3 for a, b in zip(left, edges)) and not all(texts[0])
                lines, header = table_slots(tables, texts, add, header if goes_on else None)
                edges = left
                for r, cells in enumerate(rows):
                    for c, cell in enumerate(cells):
                        if not texts[r][c]:
                            spots[f"t:{tables}:{r}:{c}"] = Spot(number, *cell, body, cell=True)
                        else:
                            inside = _pieces(page.crop(cell, strict=False))
                            marked = _line_slots(inside, [], cell[2] - 3, number, add, spots, only_marked=not all(texts[r]))
                            if any("<S" in text for _, text in marked):
                                lines[r] += "  (" + " / ".join(text for _, text in marked) + ")"
                items.append((table.bbox[1], "\n".join(lines)))
                tables += 1
            boxes = [t.bbox for t in found]

            def outside(o) -> bool:
                x, y = (o["x0"] + o["x1"]) / 2, (o["top"] + o["bottom"]) / 2
                return not any(b[0] - 1 <= x <= b[2] + 1 and b[1] - 1 <= y <= b[3] + 1 for b in boxes)

            rest = page.filter(outside)
            right = max([page.width - MARGIN, *(c["x1"] for c in page.chars)]) if page.chars else page.width - MARGIN
            items += _line_slots(_pieces(rest), _rules(rest), min(right, page.width - 10), number, add, spots)
            outline += [text for _, text in sorted(items, key=lambda item: item[0])]
            page.close()
    if characters < 20:
        raise DocumentError("This PDF is a scan or a picture, so its blanks cannot be found. Use the original PDF, or a "
                            "Word or Excel version of the form.")
    return "\n".join(outline), slots, spots


# ---------- form fields ----------

def _inherited(node, key: str):
    while node is not None:
        if key in node:
            return node[key]
        node = node["/Parent"].get_object() if "/Parent" in node else None
    return None


def _full_name(node) -> str:
    names = []
    while node is not None:
        if "/T" in node:
            names.append(str(node["/T"]))
        node = node["/Parent"].get_object() if "/Parent" in node else None
    return ".".join(reversed(names))


def _fields(reader) -> list[Field]:
    """The empty fields a person could fill in. Signatures, buttons and radio buttons are left to the user."""
    found: dict[str, Field] = {}
    if "/AcroForm" not in reader.trailer["/Root"]:
        return []
    for number, page in enumerate(reader.pages):
        height = float(page.mediabox.top)
        for item in page.get("/Annots") or []:
            node = item.get_object()
            if node.get("/Subtype") != "/Widget" or int(node.get("/F") or 0) & 2:  # 2: hidden
                continue
            kind, flags = _inherited(node, "/FT"), int(_inherited(node, "/Ff") or 0)
            value = _inherited(node, "/V")
            name = _full_name(node)
            if kind not in {"/Tx", "/Ch", "/Btn"} or flags & READ_ONLY or not name or name in found:
                continue
            if kind == "/Btn" and flags & (RADIO | PUSH_BUTTON) or value not in (None, "", "/Off", " "):
                continue
            options = []
            for option in (_inherited(node, "/Opt") or []) if kind == "/Ch" else []:
                option = option.get_object()
                pair = [str(v) for v in option] if isinstance(option, list) else [str(option)] * 2
                if pair[-1].strip():
                    options.append((pair[0], pair[-1]))
            x0, y0, x1, y1 = (float(v) for v in node["/Rect"])
            found[name] = Field(name, kind, number, (min(x0, x1), height - max(y0, y1), max(x0, x1), height - min(y0, y1)),
                                str(_inherited(node, "/TU") or "").strip(), options, int(_inherited(node, "/MaxLen") or 0),
                                kind != "/Ch" or bool(flags & EDITABLE_CHOICE))
    return list(found.values())


def _label_beside(box, kind: str, pieces: list[Piece]) -> str:
    """The printed text that names a field: to the left or above, and for a tick box to the right."""
    x0, top, x1, bottom = box
    level = [p for p in pieces if min(bottom, p.bottom) - max(top, p.top) > 0.4 * min(bottom - top, p.bottom - p.top)]
    after = min((p for p in level if -3 < p.x0 - x1 < 30), key=lambda p: p.x0, default=None)
    before = max((p for p in level if -3 < x0 - p.x1 < 220), key=lambda p: p.x1, default=None)
    over = max((p for p in pieces if -4 < top - p.bottom < 18 and p.x0 < x1 and p.x1 > x0), key=lambda p: p.bottom, default=None)
    chosen = (after or before) if kind == "/Btn" else (before or over)
    return chosen.text.strip(" :：._") if chosen else ""


def _form_blanks(data: bytes, fields: list[Field]) -> tuple[str, list[Slot]]:
    import pdfplumber

    slots, add = slot_list()
    outline: list[str] = []
    with pdfplumber.open(io.BytesIO(data)) as pdf:
        for number, page in enumerate(pdf.pages):
            lines = _pieces(page.filter(lambda o: o.get("upright", True)))  # text up the side of a page is no label
            pieces = [piece for line in lines for piece in line]
            marks = [(p.bottom, p.x0, p.text) for p in pieces]
            for item in sorted((f for f in fields if f.page == number), key=lambda f: (round(f.box[3] / 6), f.box[0])):
                beside = _label_beside(item.box, item.kind, pieces)
                label = (item.label or beside or item.name.split(".")[-1])[:120]
                hint = ""
                if item.kind == "/Btn":
                    hint = " (tick box: Yes or No)"
                elif item.options and not item.free_text:
                    shown = [text for _, text in item.options]
                    hint = f" (choose one: {', '.join(shown[:40])}{', ...' if len(shown) > 40 else ''})"
                elif item.max_length:
                    hint = f" (at most {item.max_length} characters)"
                short = hint if len(hint) < 80 else ""
                mark = add(label=label + short, column=f"f:{item.name}", group="fields", group_label="Details", ref=f"f:{item.name}")
                marks.append((item.box[3], item.box[0], f"{label}: {mark}{hint}" if label != beside else mark + hint))
            rows: list[list[tuple[float, float, str]]] = []
            for mark in sorted(marks):
                if rows and mark[0] - rows[-1][0][0] < 6:
                    rows[-1].append(mark)
                else:
                    rows.append([mark])
            outline += ["   ".join(text for _, _, text in sorted(row, key=lambda m: m[1])) for row in rows]
            page.close()
    return "\n".join(outline), slots


def pdf_slots(data: bytes) -> tuple[str, list[Slot]]:
    fields = _fields(_reader(data))
    return _form_blanks(data, fields) if fields else _flat_blanks(data)[:2]


# ---------- writing ----------

@cache
def _register(name: str) -> str:
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.cidfonts import UnicodeCIDFont
    from reportlab.pdfbase.ttfonts import TTFont

    pdfmetrics.registerFont(TTFont(name, Path(__file__).parent / "fonts" / "DejaVuSans.ttf") if name == "DejaVuSans"
                            else UnicodeCIDFont(name))
    return name


def _font_for(text: str) -> str:
    from reportlab.pdfbase import pdfmetrics

    # Right-to-left, Indic and South-East Asian scripts need letter shaping that is not done here.
    if re.search(r"[\u0590-\u08ff\u0900-\u109f\u1780-\u17ff\ufb1d-\ufdff\ufe70-\ufeff]", text):
        raise DocumentError("Answers in this script cannot be written into this PDF yet. Use a Word or Excel version of the form.")
    if re.search(r"[\uac00-\ud7af]", text):
        return _register("HYSMyeongJo-Medium")
    if re.search(r"[\u3040-\u30ff]", text):
        return _register("HeiseiMin-W3")
    if re.search(r"[\u3000-\u303f\u3400-\u9fff\uff00-\uffef]", text):
        return _register("STSong-Light")
    font = _register("DejaVuSans")
    missing = {c for c in text if not c.isspace() and ord(c) not in pdfmetrics.getFont(font).face.charToGlyph}
    if missing:
        raise DocumentError(f"The character {sorted(missing)[0]} cannot be written into this PDF. Change that answer and try again.")
    return font


def _wrap(text: str, font: str, size: float, width: float) -> list[str]:
    from reportlab.pdfbase.pdfmetrics import stringWidth

    lines = []
    for paragraph in text.split("\n"):
        line = ""
        # Chinese and Japanese may break anywhere; other text only between words, unless one word is too wide.
        for word in re.findall(r"[\u3000-\u9fff\uff00-\uffef]|[^\s\u3000-\u9fff\uff00-\uffef]+\s*|\s+", paragraph):
            if line and stringWidth((line + word).rstrip(), font, size) > width:
                lines.append(line.rstrip())
                line = ""
            while stringWidth(word.rstrip(), font, size) > width and len(word) > 1:
                cut = next(n for n in range(len(word) - 1, 0, -1) if n == 1 or stringWidth(word[:n], font, size) <= width)
                lines.append(word[:cut])
                word = word[cut:]
            line += word
        lines.append(line.rstrip())
    return lines


def _lay_out(text: str, spot: Spot) -> tuple[str, float, list[str]] | None:
    """Font, size and lines that fit the place, or None."""
    from reportlab.pdfbase.pdfmetrics import stringWidth

    font = _font_for(text)
    size = min(max(spot.size, 7), 12)
    if not spot.cell:
        text = " ".join(text.split())
        while size >= 6:
            if stringWidth(text, font, size) <= spot.x1 - spot.x0:
                return font, size, [text]
            size -= 0.5
        return None
    while size >= 5.5:
        lines = _wrap(text, font, size, spot.x1 - spot.x0 - 6)
        if len(lines) * size * 1.2 <= spot.bottom - spot.top - 3:
            return font, size, lines
        size -= 0.5
    return None


def _draw(canvas, height: float, spot: Spot, font: str, size: float, lines: list[str]) -> None:
    if spot.cover:
        canvas.setFillGray(1)
        canvas.rect(spot.x0 - 0.5, height - spot.bottom, spot.cover - spot.x0 + 1, spot.bottom - spot.top, stroke=0, fill=1)
    canvas.setFillGray(0)
    canvas.setFont(font, size)
    if not spot.cell:
        canvas.drawString(spot.x0, height - spot.bottom + 0.22 * spot.size, lines[0])
        return
    block = len(lines) * size * 1.2
    top = spot.top + (max((spot.bottom - spot.top - block) / 2, 1.5) if len(lines) == 1 else 2)
    for i, line in enumerate(lines):
        canvas.drawString(spot.x0 + 3, height - top - i * size * 1.2 - size * 0.95, line)


def _notes_pages(notes: list[tuple[str, str]], width: float, height: float) -> bytes:
    """Answers that were too long for their place, in full."""
    from reportlab.pdfgen.canvas import Canvas

    output = io.BytesIO()
    canvas = Canvas(output, pagesize=(width, height))
    y = height - 60
    lines = [("DejaVuSans", 13, "Answers that did not fit"), ("DejaVuSans", 10, "")]
    _register("DejaVuSans")
    for number, (label, text) in enumerate(notes, 1):
        for size, part in ((10, f"Note {number}. {label}"), (9, text)):
            font = _font_for(part)
            lines += [(font, size, line) for line in _wrap(part, font, size, width - 2 * 50)]
        lines.append(("DejaVuSans", 9, ""))
    for font, size, line in lines:
        if y < 50:
            canvas.showPage()
            y = height - 60
        canvas.setFont(font, size)
        canvas.drawString(50, y, line)
        y -= size * 1.45
    canvas.save()
    return output.getvalue()


def _finish(writer, notes: list[tuple[str, str]]) -> bytes:
    from pypdf import PdfReader

    if notes:
        last = writer.pages[-1].mediabox
        for page in PdfReader(io.BytesIO(_notes_pages(notes, float(last.width), float(last.height)))).pages:
            writer.add_page(page)
    output = io.BytesIO()
    writer.write(output)
    return output.getvalue()


def _fill_flat(data: bytes, values: dict[str, str], labels: dict[str, str]) -> bytes:
    from pypdf import PdfReader, PdfWriter
    from reportlab.pdfgen.canvas import Canvas

    spots = _flat_blanks(data)[2]
    writer = PdfWriter(clone_from=PdfReader(io.BytesIO(_upright(data))))
    notes: list[tuple[str, str]] = []
    for number, page in enumerate(writer.pages):
        mine = [(ref, value) for ref, value in values.items() if spots[ref].page == number]
        if not mine:
            continue
        width, height = float(page.mediabox.width), float(page.mediabox.height)
        layer = io.BytesIO()
        canvas = Canvas(layer, pagesize=(width, height))
        for ref, value in mine:
            spot = spots[ref]
            placed = _lay_out(value, spot)
            if placed is None:
                notes.append((labels[ref], value))
                placed = _lay_out(f"See note {len(notes)}", spot) or (_register("DejaVuSans"), 5, [f"Note {len(notes)}"])
            _draw(canvas, height, spot, *placed)
        canvas.save()
        page.merge_page(PdfReader(io.BytesIO(layer.getvalue())).pages[0])
    return _finish(writer, notes)


def _fill_form(data: bytes, fields: list[Field], values: dict[str, str], labels: dict[str, str]) -> bytes:
    from pypdf import PdfWriter
    from pypdf.generic import BooleanObject, NameObject

    writer = PdfWriter(clone_from=_reader(data))
    form = writer._root_object["/AcroForm"].get_object()
    form.pop("/XFA", None)  # a second copy of the form that would hide the filled fields
    notes: list[tuple[str, str]] = []
    plain, unusual = {}, False
    for item in fields:
        value = values.get(f"f:{item.name}", "")
        if not value:
            continue
        if item.kind == "/Btn":
            if value.casefold().strip(" .") in YES:
                plain[item.name] = _tick_state(writer.pages[item.page], item.name)
            continue
        if item.options:
            stored = next((s for s, shown in item.options if value.casefold() in {s.casefold(), shown.casefold()}), None)
            if stored is None and not item.free_text:
                notes.append((labels[f"f:{item.name}"], value))
                continue
            value = stored or value
        if item.max_length and len(value) > item.max_length:
            notes.append((labels[f"f:{item.name}"], value))
            continue
        fitted = _fit_field(writer.pages[item.page], item, value, form) if item.kind == "/Tx" else value
        if fitted is None:
            notes.append((labels[f"f:{item.name}"], value))
            continue
        plain[item.name] = value = fitted
        unusual |= any(ord(c) > 255 for c in value)
    for page in writer.pages:
        if "/Annots" in page and plain:
            writer.update_page_form_field_values(page, plain, auto_regenerate=None)
    # The form's own font may lack these letters; the viewer then draws the text with a font that has them.
    form[NameObject("/NeedAppearances")] = BooleanObject(unusual)
    return _finish(writer, notes)


def _widget(page, name: str):
    return next(node for item in page["/Annots"] if _full_name(node := item.get_object()) == name)


def _tick_state(page, name: str) -> str:
    states = (_widget(page, name).get("/AP") or {}).get("/N") or {}
    return next((state for state in states if state != "/Off"), "/Yes")


def _fit_field(page, item: Field, value: str, form) -> str | None:
    """The value broken into lines, with the field's text made smaller if needed. None if it would still be cut off."""
    from pypdf.generic import NameObject, TextStringObject
    from reportlab.pdfbase.pdfmetrics import stringWidth

    node = _widget(page, item.name)
    flags = int(_inherited(node, "/Ff") or 0)
    look = str(_inherited(node, "/DA") or form.get("/DA") or "/Helv 0 Tf 0 g")
    found = re.search(r"([\d.]+)\s+Tf", look)
    if flags & COMB or not found:
        return value
    try:
        font = _font_for(value) if any(ord(c) > 255 for c in value) else "Helvetica-Bold"  # the widest usual one
    except DocumentError:
        return value  # the viewer draws scripts that need shaping
    x0, top, x1, bottom = item.box
    width, height = x1 - x0 - 5, bottom - top - 2
    chosen = float(found.group(1))
    size = chosen or min(12.0, max(height * 0.75, 6))
    start = size
    while size >= 5.5:
        lines = _wrap(value, font, size, width) if flags & MULTILINE else [" ".join(value.split())]
        if max(stringWidth(line, font, size) for line in lines) <= width and (len(lines) == 1 or len(lines) * size * 1.4 <= height):
            if size != start:
                node[NameObject("/DA")] = TextStringObject(look[:found.start(1)] + f"{size:g}" + look[found.end(1):])
            return "\n".join(lines)
        size -= 0.5
    return None


def export_pdf(data: bytes, values: dict[str, str], labels: dict[str, str]) -> bytes:
    fields = _fields(_reader(data))
    return _fill_form(data, fields, values, labels) if fields else _fill_flat(data, values, labels)
