"""Read the text in photos, screenshots and scans.

A dedicated OCR engine is used instead of a vision model: it runs on our own server and
reports where each line is and how sure it is, so an answer can be shown on the photo.
"""

from __future__ import annotations

import io
import threading
from dataclasses import dataclass
from statistics import median

MAX_SIDE = 1600  # still reads 6-point print on an A4 scan; larger pictures exhaust a 1 GB server
MAX_PIXELS = 60_000_000
_lock = threading.Lock()
_engine = None


class SidewaysError(ValueError):
    pass


@dataclass
class Line:
    text: str
    confidence: float
    box: list[int]  # four corners as x, y pairs, then the picture's width and height


def open_image(data: bytes):
    """Decode a picture the way a viewer shows it, including the rotation a phone stores."""
    from PIL import Image, ImageOps
    from pillow_heif import register_heif_opener

    register_heif_opener()
    image = Image.open(io.BytesIO(data))
    if image.width * image.height > MAX_PIXELS:
        raise ValueError("The picture is too large")
    image = ImageOps.exif_transpose(image).convert("RGB")
    image.thumbnail((MAX_SIDE, MAX_SIDE))
    return image


def _recognize(image):
    global _engine
    import numpy as np

    with _lock:  # one picture at a time keeps memory use predictable
        if _engine is None:
            from rapidocr import RapidOCR
            # One thread: a container sees every core of its host, and more threads than its share stall each other.
            _engine = RapidOCR(params={"Global.log_level": "error", "Global.max_side_len": MAX_SIDE,
                                       "EngineConfig.onnxruntime.intra_op_num_threads": 1,
                                       "EngineConfig.onnxruntime.inter_op_num_threads": 1})
        found = _engine(np.asarray(image)[:, :, ::-1])
    if found.boxes is None:
        return []
    return [(box.tolist(), text.strip(), float(score))
            for box, text, score in zip(found.boxes, found.txts, found.scores) if text.strip()]


def read_lines(image) -> list[Line]:
    pieces = _recognize(image)
    long = [box for box, text, _ in pieces if len(text) >= 5]
    if long and median(_length(b[0], b[3]) / max(_length(b[0], b[1]), 1) for b in long) > 1.5:
        raise SidewaysError
    return [_join(row, image.size) for row in group_rows(pieces)]


def _length(a, b) -> float:
    return ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5


def group_rows(pieces: list) -> list[list]:
    """Put an item and its price back on one line, also when the photo is tilted."""
    if not pieces:
        return []

    def center(box):
        return sum(p[0] for p in box) / 4, sum(p[1] for p in box) / 4

    wide = [b for b, _, _ in pieces if abs(b[1][0] - b[0][0]) > 2 * _length(b[0], b[3])] or [pieces[0][0]]
    tilt = median((b[1][1] - b[0][1]) / ((b[1][0] - b[0][0]) or 1) for b in wide)
    rows: list[list] = []
    for piece in sorted(pieces, key=lambda p: min(x for x, _ in p[0])):  # left to right
        box = piece[0]
        (x, y), height = center(box), _length(box[0], box[3])
        best, best_gap = None, 0.9 * height
        for row in rows:
            last = row[-1][0]
            if max(p[0] for p in last) > min(p[0] for p in box):
                continue  # overlaps sideways, so it is another line
            last_x, last_y = center(last)
            gap = abs(last_y + tilt * (x - last_x) - y)
            if gap < best_gap:
                best, best_gap = row, gap
        if best is None:
            rows.append([piece])
        else:
            best.append(piece)
    return sorted(rows, key=lambda row: center(row[0][0])[1] - tilt * center(row[0][0])[0])


def _join(row: list, size: tuple[int, int]) -> Line:
    first, last = row[0][0], row[-1][0]
    corners = [first[0], last[1], last[2], first[3]]
    return Line("  ".join(text for _, text, _ in row), min(score for _, _, score in row),
                [int(value) for corner in corners for value in corner] + list(size))


def scanned_page(data: bytes, index: int):
    """A PDF page as a picture."""
    import pypdfium2

    pdf = pypdfium2.PdfDocument(data)
    try:
        page = pdf[index]
        scale = min(200 / 72, MAX_SIDE / max(page.get_size()))
        return page.render(scale=scale).to_pil().convert("RGB")
    finally:
        pdf.close()
