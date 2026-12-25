"""Turn uploaded files into text blocks that remember where they came from.

A block is the smallest unit a citation can point to: a paragraph, a table row,
a spreadsheet row or a clause on a PDF page.
"""

from __future__ import annotations

import io
import re
import zipfile
from dataclasses import dataclass, field
from datetime import date, datetime
from email import policy
from email.parser import BytesParser
from pathlib import PurePosixPath

MAX_FILE_BYTES = 10 * 1024 * 1024
MAX_UNZIPPED_BYTES = 100 * 1024 * 1024
MAX_PDF_PAGES = 200
MAX_BLOCKS = 5000
MAX_SCANNED_PAGES = 20
CLEAR = 0.8  # below this, the OCR engine is not sure what it read
IMAGE_TYPES = {".png", ".jpg", ".jpeg", ".heic", ".webp"}
SOURCE_TYPES = {".pdf", ".docx", ".xlsx", ".eml", ".txt"} | IMAGE_TYPES


class DocumentError(ValueError):
    """A problem with an uploaded file that the user can act on."""


@dataclass
class Block:
    id: str
    text: str
    location: str
    box: list[int] | None = None  # where it is in a photo: four corners, then picture width and height
    unclear: bool = False  # read by OCR with low confidence


@dataclass
class Document:
    id: str
    name: str
    kind: str  # "file" or "web"
    blocks: list[Block] = field(default_factory=list)
    url: str | None = None
    official: bool = False
    repealed_on: str | None = None
    retrieved_on: str | None = None
    still_applies: bool = False  # repealed, but it governs the user's older agreement

    def add(self, text: str, location: str, box: list[int] | None = None, unclear: bool = False) -> None:
        text = re.sub(r"[ \t\u00a0]+", " ", text or "").strip()
        if not text:
            return
        if len(self.blocks) >= MAX_BLOCKS:
            raise DocumentError(f"{self.name} is too long to process.")
        self.blocks.append(Block(f"{self.id}-{len(self.blocks) + 1}", text, location, box, unclear))


def suffix(name: str) -> str:
    return PurePosixPath(name.replace("\\", "/")).suffix.lower()


def check_size(name: str, data: bytes) -> None:
    if not data:
        raise DocumentError(f"{name} is empty.")
    if len(data) > MAX_FILE_BYTES:
        raise DocumentError(f"{name} is larger than 10 MB.")
    if suffix(name) in {".docx", ".xlsx"}:
        try:
            with zipfile.ZipFile(io.BytesIO(data)) as archive:
                if sum(item.file_size for item in archive.infolist()) > MAX_UNZIPPED_BYTES:
                    raise DocumentError(f"{name} is too large when unpacked.")
        except zipfile.BadZipFile as exc:
            raise DocumentError(f"{name} is not a valid {suffix(name)[1:]} file.") from exc


def cell_text(value) -> str:
    if value is None:
        return ""
    if isinstance(value, datetime):
        return value.date().isoformat() if value.time() == datetime.min.time() else value.isoformat(" ")
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, float):
        return f"{value:.10g}"
    return str(value).strip()


def parse_document(doc_id: str, name: str, data: bytes) -> Document:
    kind = suffix(name)
    if kind not in SOURCE_TYPES:
        raise DocumentError(f"{name}: use a photo (JPG, PNG, HEIC, WebP), PDF, Word (.docx), Excel (.xlsx), email (.eml) or text file.")
    check_size(name, data)
    document = Document(doc_id, name, "file")
    try:
        {".pdf": _pdf, ".docx": _docx, ".xlsx": _xlsx, ".eml": _eml, ".txt": _txt}.get(kind, _image)(document, data)
    except DocumentError:
        raise
    except Exception as exc:
        raise DocumentError(f"{name} could not be read. It may be damaged or password protected.") from exc
    if not document.blocks:
        hint = " Take the photo closer and in better light." if kind in IMAGE_TYPES else ""
        raise DocumentError(f"No text was found in {name}.{hint}")
    return document


def preview(name: str, data: bytes) -> list[dict]:
    """The content of a file for reading on screen: paragraphs as text, tables as rows. Empty cells are kept."""
    if suffix(name) == ".docx":
        from docx import Document as open_docx
        from docx.table import Table

        return [{"rows": [[cell.text.strip() for cell in row.cells] for row in item.rows]} if isinstance(item, Table)
                else {"text": item.text} for item in open_docx(io.BytesIO(data)).iter_inner_content()
                if isinstance(item, Table) or item.text.strip()]
    if suffix(name) == ".xlsx":
        from openpyxl import load_workbook

        return [{"rows": [[cell_text(value) for value in row] for row in sheet.iter_rows(values_only=True)]}
                for sheet in load_workbook(io.BytesIO(data)).worksheets]
    return [{"text": block.text} for block in parse_document("D1", name, data).blocks]


_CLAUSE = re.compile(r"^(?:§\s*\d+|\d+(?:\.\d+)*[.)]\s|\d+(?:\s?[a-z])?\s?§)")


def split_lines(lines: list[str], limit: int = 700) -> list[str]:
    """Join wrapped lines, starting a new block at blank lines and numbered clauses."""
    chunks: list[str] = []
    current = ""
    for raw in lines:
        line = raw.strip()
        if current and (not line or _CLAUSE.match(line) or len(current) + len(line) > limit):
            chunks.append(current)
            current = ""
        if line:
            current = f"{current} {line}".strip()
    return chunks + ([current] if current else [])


def _pdf(document: Document, data: bytes) -> None:
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(data))
    if len(reader.pages) > MAX_PDF_PAGES:
        raise DocumentError(f"{document.name} has more than {MAX_PDF_PAGES} pages.")
    scanned = 0
    for number, page in enumerate(reader.pages, 1):
        text = page.extract_text() or ""
        for chunk in split_lines(text.splitlines()):
            document.add(chunk, f"Page {number}")
        if len(text.strip()) < 20 and len(page.images):
            scanned += 1
            if scanned > MAX_SCANNED_PAGES:
                raise DocumentError(f"{document.name} has more than {MAX_SCANNED_PAGES} scanned pages.")
            from .ocr import scanned_page
            _read_picture(document, scanned_page(data, number - 1), f"Page {number}, line")


def _image(document: Document, data: bytes) -> None:
    from .ocr import open_image

    _read_picture(document, open_image(data), "Line", with_box=True)


def _read_picture(document: Document, image, place: str, with_box: bool = False) -> None:
    from .ocr import SidewaysError, read_lines

    try:
        lines = read_lines(image)
    except SidewaysError as exc:
        raise DocumentError(f"{document.name} lies on its side. Turn it upright and add it again.") from exc
    for number, line in enumerate(lines, 1):
        document.add(line.text, f"{place} {number}", line.box if with_box else None, line.confidence < CLEAR)


def _docx(document: Document, data: bytes) -> None:
    from docx import Document as open_docx
    from docx.table import Table

    paragraphs = tables = 0
    for item in open_docx(io.BytesIO(data)).iter_inner_content():
        if isinstance(item, Table):
            tables += 1
            for number, row in enumerate(item.rows, 1):
                cells = list({id(cell._tc): cell.text.strip() for cell in row.cells}.values())
                document.add(" | ".join(text for text in cells if text), f"Table {tables}, row {number}")
        else:
            paragraphs += 1
            document.add(item.text, f"Paragraph {paragraphs}")


def _xlsx(document: Document, data: bytes) -> None:
    from openpyxl import load_workbook

    workbook = load_workbook(io.BytesIO(data), data_only=True, read_only=True)
    for sheet in workbook.worksheets:
        for number, row in enumerate(sheet.iter_rows(values_only=True), 1):
            document.add(" | ".join(filter(None, map(cell_text, row))), f"{sheet.title}, row {number}")


def _eml(document: Document, data: bytes) -> None:
    message = BytesParser(policy=policy.default).parsebytes(data)
    for header in ("From", "To", "Date", "Subject"):
        if message[header]:
            document.add(f"{header}: {message[header]}", "Email header")
    body = message.get_body(preferencelist=("plain", "html"))
    if body is not None:
        text = body.get_content()
        if body.get_content_type() == "text/html":
            text = html_to_text(text)
        for number, chunk in enumerate(split_lines(text.splitlines()), 1):
            document.add(chunk, f"Email body, paragraph {number}")
    for attachment in message.iter_attachments():
        document.add(f"Attachment not read: {attachment.get_filename() or 'unnamed'}", "Email attachments")


def _txt(document: Document, data: bytes) -> None:
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = data.decode("cp1252", errors="replace")
    for number, chunk in enumerate(split_lines(text.splitlines()), 1):
        document.add(chunk, f"Paragraph {number}")


def html_to_text(html: str) -> str:
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "noscript", "nav", "header", "footer", "form"]):
        tag.decompose()
    for tag in soup.find_all(["p", "div", "li", "h1", "h2", "h3", "h4", "tr", "section"]):
        tag.append("\n\n")
    for tag in soup.find_all("br"):
        tag.replace_with("\n")
    return soup.get_text()
