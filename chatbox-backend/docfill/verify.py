"""Checks that run in code. The model proposes answers; this decides what counts."""

from __future__ import annotations

import ast
import operator
import re
import unicodedata
from datetime import date
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP

from .documents import Block, Document

MONTHS = {name: number for number, names in enumerate([
    ("january", "jan", "januari", "januar", "janvier", "enero", "gennaio", "janeiro", "styczeń", "stycznia"),
    ("february", "feb", "februari", "februar", "février", "febrero", "febbraio", "fevereiro", "lutego"),
    ("march", "mar", "mars", "marts", "märz", "maart", "marzo", "março", "marca"),
    ("april", "apr", "avril", "abril", "aprile", "kwietnia"), ("may", "maj", "mai", "mei", "mayo", "maggio", "maio", "maja"),
    ("june", "jun", "juni", "juin", "junio", "giugno", "junho", "czerwca"),
    ("july", "jul", "juli", "juillet", "julio", "luglio", "julho", "lipca"),
    ("august", "aug", "augusti", "augustus", "août", "agosto", "sierpnia"),
    ("september", "sep", "sept", "septembre", "septiembre", "settembre", "setembro", "września"),
    ("october", "oct", "oktober", "okt", "octobre", "octubre", "ottobre", "outubro", "października"),
    ("november", "nov", "novembre", "noviembre", "novembro", "listopada"),
    ("december", "dec", "dezember", "dez", "desember", "des", "décembre", "diciembre", "dicembre", "dezembro", "grudnia"),
], 1) for name in names}
NUMBER_WORDS = {word: number for number, words in enumerate([
    ("one", "en", "ett"), ("two", "två"), ("three", "tre"), ("four", "fyra"), ("five", "fem"), ("six", "sex", "seks"),
    ("seven", "sju", "syv"), ("eight", "åtta", "otte"), ("nine", "nio"), ("ten", "tio"), ("eleven", "elva", "elleve"), ("twelve", "tolv"),
], 1) for word in words}


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text or "").replace("\u00ad", "").casefold()
    text = text.translate(str.maketrans({"“": '"', "”": '"', "„": '"', "’": "'", "‘": "'",
                                         "–": "-", "—": "-", "−": "-"}))
    return re.sub(r"\s+", " ", text).strip()


# Scripts that do not put spaces between words, so a quote may start or end inside a run of letters:
# Thai, Lao, Burmese, Khmer, kana, Chinese characters and Korean (whose particles are attached).
_UNSPACED = re.compile(r"[\u0e00-\u0eff\u1000-\u109f\u1780-\u17ff\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]")


def quote_in(quote: str, block: Block) -> bool:
    wanted = normalize(quote).strip(' ."\'')
    if not wanted or (len(wanted) < 3 and not any(c.isdigit() or _UNSPACED.match(c) for c in wanted)):
        return False
    before = "" if _UNSPACED.match(wanted[0]) else r"(?<!\w)"
    after = "" if _UNSPACED.match(wanted[-1]) else r"(?!\w)"
    return re.search(before + re.escape(wanted) + after, normalize(block.text)) is not None


def _valid(year: int, month: int, day: int) -> str | None:
    try:
        return date(year, month, day).isoformat()
    except ValueError:
        return None


def dates(text: str) -> tuple[set[str], str]:
    """Return the dates in a text and the text without them."""
    text = normalize(text)
    found: set[str] = set()

    def take(*options):
        def replace(match):
            values = {v for option in options if (v := option(match))}
            if not values:
                return match.group()
            found.update(values)
            return " "
        return replace

    text = re.sub(r"\b(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})\b",
                  take(lambda m: _valid(int(m[1]), int(m[2]), int(m[3]))), text)
    # 03/12/2026 is ambiguous, so both readings are accepted as support.
    text = re.sub(r"\b(\d{1,2})[-/.](\d{1,2})[-/.](\d{4})\b",
                  take(lambda m: _valid(int(m[3]), int(m[2]), int(m[1])),
                       lambda m: _valid(int(m[3]), int(m[1]), int(m[2]))), text)
    text = re.sub(r"(\d{4})\s?[年년]\s?(\d{1,2})\s?[月월]\s?(\d{1,2})\s?[日일]",
                  take(lambda m: _valid(int(m[1]), int(m[2]), int(m[3]))), text)
    names = "|".join(sorted(MONTHS, key=len, reverse=True))
    text = re.sub(rf"\b(\d{{1,2}})(?:st|nd|rd|th|er|º)?\.? (?:de )?({names})\.?,? (?:de )?(\d{{4}})\b",
                  take(lambda m: _valid(int(m[3]), MONTHS[m[2]], int(m[1]))), text)
    text = re.sub(rf"\b({names})\.? (\d{{1,2}})(?:st|nd|rd|th)?,? (\d{{4}})\b",
                  take(lambda m: _valid(int(m[3]), MONTHS[m[1]], int(m[2]))), text)
    return found, text


def to_decimal(raw: str) -> Decimal | None:
    raw = re.sub(r"[\s'\u00a0]", "", raw)
    if "," in raw and "." in raw:
        decimal_mark = "," if raw.rfind(",") > raw.rfind(".") else "."
        raw = raw.replace("." if decimal_mark == "," else ",", "").replace(",", ".")
    elif re.fullmatch(r"\d{1,3}(,\d{2,3})*,\d{3}", raw):  # also Indian grouping, as in 1,50,000
        raw = raw.replace(",", "")
    elif raw.count(".") > 1:
        raw = raw.replace(".", "")
    else:
        raw = raw.replace(",", ".")
    try:
        return Decimal(raw).normalize()
    except InvalidOperation:
        return None


def _thousands(text: str) -> str:
    """Read "9.500 kr." as 9500. Without a currency, "9.500" stays 9.5."""
    money = r"kr\b|dkk\b|sek\b|nok\b|isk\b|eur\b|€|try\b|₺|brl\b|r\$|idr\b|rp\b|vnd\b|₫|clp\b|cop\b|ars\b"
    amount = r"([1-9]\d{0,2})\.(\d{3})"
    text = re.sub(rf"(?<![\d.,]){amount}(?=\s?(?:{money}|,-|,\d\d\b))", r"\1\2", text, flags=re.I)
    return re.sub(rf"(\b(?:{money})\.?\s?){amount}(?![\d.])", r"\1\2\3", text, flags=re.I)


def numbers(text: str) -> set[Decimal]:
    text = _thousands(dates(text)[1])
    raw = re.findall(r"\d{1,3}(?: \d{3})+(?:[.,]\d{1,2})?(?!\d)|\d+(?:[.,]\d+)*", text)
    found = {value for item in raw if (value := to_decimal(item)) is not None}
    return found | {Decimal(NUMBER_WORDS[w]) for w in re.findall(r"[^\W\d_]+", text) if w in NUMBER_WORDS}


def unsupported_figures(value: str, support: list[str]) -> list[str]:
    """Figures and dates in `value` that appear nowhere in the supporting texts."""
    known_dates = set().union(*(dates(text)[0] for text in support)) if support else set()
    known_numbers = set().union(*(numbers(text) for text in support)) if support else set()
    # "9.500" is 9500 in Danish and German but 9.5 in English, so both readings are accepted as support.
    known_numbers |= {Decimal(day[:4]) for day in known_dates}  # "after 31 December 1991" also proves the year
    known_numbers |= {Decimal(n.replace(".", "")) for text in support
                      for n in re.findall(r"(?<![\d.,])[1-9]\d{0,2}\.\d{3}(?![\d.]|,\d)", dates(text)[1])}
    for text in support:  # "2:30 pm" also proves 14:30
        known_numbers |= {Decimal(int(h) % 12 + 12) for h in re.findall(r"(?<!\d)(1[0-2]|[1-9])(?:[:.]\d\d)?\s?p\.?m\b", normalize(text))}
    # Only digits need proof here; number words are a reading aid for the sources.
    value_dates, rest = dates(re.sub(r"(?<!\S)\(\d\)(?=\s)", " ", value))  # "(1) ... (2) ..." is list numbering
    rest = _thousands(rest)
    digits = {to_decimal(item) for item in re.findall(
        r"\d{1,3}(?: \d{3})+(?:[.,]\d{1,2})?(?!\d)|\d+(?:[.,]\d+)*", rest)} - {None}
    return sorted(value_dates - known_dates) + [f"{n:f}" for n in sorted(digits - known_numbers)]


_COMPARISONS = {ast.Lt: operator.lt, ast.LtE: operator.le, ast.Gt: operator.gt, ast.GtE: operator.ge,
                ast.Eq: operator.eq}
_OPERATORS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}


def calculate(expression: str) -> str:
    """Exact arithmetic on plain numbers, rounded to two decimals, or one comparison as true or false."""
    if len(expression) > 300:
        raise ValueError("Expression is too long")

    def value(node) -> Decimal:
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return Decimal(str(node.value))
        if isinstance(node, ast.BinOp) and type(node.op) in _OPERATORS:
            return _OPERATORS[type(node.op)](value(node.left), value(node.right))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return -value(node.operand)
        raise ValueError("Only numbers, + - * / and one comparison are allowed")

    try:
        tree = ast.parse(expression.strip(), mode="eval").body
        if isinstance(tree, ast.Compare) and len(tree.ops) == 1 and type(tree.ops[0]) in _COMPARISONS:
            holds = _COMPARISONS[type(tree.ops[0])](value(tree.left), value(tree.comparators[0]))
            return "true" if holds else "false"
        result = value(tree).quantize(Decimal("0.01"), ROUND_HALF_UP)
    except (SyntaxError, ArithmeticError, RecursionError) as exc:
        raise ValueError("Expression could not be calculated") from exc
    return f"{result:f}"


def calculate_all(text: str) -> list[tuple[str, str]]:
    """Redo every calculation in "a - b = c; d * e". Results the model wrote itself are ignored."""
    parts = [re.split(r"(?<![<>=])=(?!=)", part)[0].strip() for part in text.split(";")]
    return [(part, calculate(part)) for part in parts if part]


def check_evidence(evidence: dict, blocks: dict[str, tuple[Document, Block]]) -> tuple[dict | None, str | None]:
    """Return the resolved citation, or the reason it was rejected."""
    source_id, quote = str(evidence.get("source_id", "")), str(evidence.get("quote", ""))
    if source_id not in blocks:
        return None, f"Source {source_id or '(none)'} does not exist."
    document, block = blocks[source_id]
    # Models sometimes copy the "[id] (location)" label we print in front of the text.
    for label in (f"[{source_id}]", f"({block.location})"):
        quote = quote.strip().removeprefix(label).strip()
    if not quote_in(quote, block):
        return None, f"The quote is not in {source_id}. Copy the exact words from that source."
    citation = {
        "source_id": source_id, "box": block.box, "unclear": block.unclear,
        "document_id": document.id, "document": document.name, "kind": document.kind,
        "location": block.location, "quote": quote, "text": block.text, "url": document.url,
        "official": document.official, "retrieved_on": document.retrieved_on,
        "repealed_on": None if document.still_applies else document.repealed_on,
    }
    if document.repealed_on and not document.still_applies:
        # Kept as a citation: a repealed law can still govern older agreements.
        return citation, (f"{document.name} was repealed on {document.repealed_on}. "
                          "Find the law that replaced it.")
    return citation, None
