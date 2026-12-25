"""Danish law from Retsinformation, the official register.

The register publishes each act as XML. A changed act keeps its first wording, and every later change is an act of
its own. So the changes are fetched too and placed next to the section they change.
"""

from __future__ import annotations

import re
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

from lxml import etree

from .documents import Document
from .verify import dates

ACT = "https://www.retsinformation.dk/eli/lta/"


def act_number(text: str) -> str | None:
    """'2022/341' from a number, a title such as 'lov nr. 341 af 22. marts 2022', or a Retsinformation address."""
    text = text.strip()
    if found := re.fullmatch(r"(?:https?://(?:www\.)?retsinformation\.dk/eli/lta/)?(\d{4})/(\d{1,5})(?:/\w*)?", text):
        return f"{found[1]}/{int(found[2])}"
    if found := re.search(r"\b(?:lov|lovbekendtgørelse|lbk|bekendtgørelse|bek)\s+nr\.?\s*(\d{1,5})\s+af\s+.*?(\d{4})", text, re.I):
        return f"{found[2]}/{int(found[1])}"
    return None


def _text(element) -> str:
    """Words of an element. Lines and paragraphs are separate elements without spaces between them."""
    parts = ["".join(line.itertext()) for line in element.iter("Linea", "Explicatus")]
    return re.sub(r"\s+", " ", " ".join(parts)).strip()


@lru_cache(maxsize=64)
def _act(number: str, day: str) -> bytes:  # `day` keeps a cached copy for one day only
    from .web import download
    return download(f"{ACT}{number}/xml")[2]


def _open(number: str, day: str):
    from .web import FetchError
    parser = etree.XMLParser(resolve_entities=False, no_network=True)
    root = etree.fromstring(_act(number, day), parser)
    if root is None or root.find(".//Meta") is None:
        raise FetchError("Retsinformation has no readable text for this law")
    return root


def _starts(root, part: str) -> str:
    """When one part of an amending act took effect: 'Loven træder i kraft ...', unless a later line names the part."""
    start = ""
    for line in root.iterfind(".//IkraftCentreretParagraf//Stk"):
        text = _text(line)
        found = re.search(r"(.*?)træder i kraft (den .*)", text)
        days = sorted(dates(found[2])[0]) if found else []
        if not days:
            continue
        if re.search(r"\bLoven $", found[1]):
            start = start or days[0]
            continue
        named: set[int] = set()
        for group in re.findall(r"§§? ((?:\d+(?:-\d+)?(?:, | og )?)+)(?!\d)(?!nr)", found[1]):
            for first, last in re.findall(r"(\d+)(?:-(\d+))?", group):
                named |= set(range(int(first), int(last or first) + 1))
        if part.isdigit() and int(part) in named:
            start = days[0]
    return start


def _changes(root, number: str, day: str) -> tuple[dict[str, list[tuple[str, str]]], list[tuple[str, str]]]:
    """Later changes as {section: [(location, text)]}, and changes whose section could not be found."""
    year, act = number.split("/")
    placed: dict[str, list[tuple[str, str]]] = {}
    loose: list[tuple[str, str]] = []
    refs = [r.text.strip() for r in root.iterfind(".//Meta/Ref_Accn") if re.fullmatch(r"\s*[ABC]\d{11}\s*", r.text or "")]
    later = list(dict.fromkeys(f"{r[1:5]}/{int(r[5:10])}" for r in refs))
    with ThreadPoolExecutor(5) as pool:  # a change that cannot be read stops everything: the text would be wrong
        acts = list(pool.map(lambda n: _open(n, day), later))
    for change_number, change in zip(later, acts):
        name = "/".join(reversed(change_number.split("/")))
        found = False
        for part in change.iterfind(".//AendringCentreretParagraf"):
            intro = " ".join(_text(e) for e in part.findall("Exitus"))
            if not re.search(rf"\bnr\. {act} af [^,]*?{year}", intro):
                continue
            start = _starts(change, re.sub(r"\D", "", part.findtext("Explicatus") or ""))
            label = f"changed by law {name}" + (f" from {start}" if start else "")
            for item in part.iterfind("AendringsNummer"):
                found = True
                new = item.findall(".//AendringNyTekst//Paragraf")
                for section in new:
                    place = _section(section)
                    placed.setdefault(place, []).append((f"{place}, {label}", _text(section)))
                if new:
                    continue
                order = " ".join(_text(d) for d in item.iter("AendringDefinition")) or _text(item)
                order = re.sub(r"»[^«]*«|jf\. [^:]*", " ", order)
                places = list(dict.fromkeys(re.findall(r"§§? (\d+(?: [a-z](?![\w]))?)", order)))
                for place in places:
                    placed.setdefault(f"§ {place}", []).append((f"§ {place}, {label}", _text(item)))
                if not places:
                    loose.append((f"Law {name}", _text(item)))
        if not found:
            loose.append((f"Law {name}", f"Changed by law {name}: " + (change.findtext(".//DocumentTitle") or "")))
    return placed, loose


def _section(paragraph) -> str:
    return re.sub(r"\s+", " ", paragraph.findtext("Explicatus") or "").strip().rstrip(".")


def open_act(doc_id: str, number: str, day: str) -> Document:
    """One act, block by block: each heading and subsection, then the later changes to that section."""
    root = _open(number, day)
    meta = {key: (root.findtext(f".//Meta/{key}") or "").strip()
            for key in ("DocumentTitle", "PopularTitle", "DiesSigni", "Status", "EndDate", "DocumentType")}
    kind = "LBK" if meta["DocumentType"].startswith("LBK") else "LOV" if meta["DocumentType"].startswith("LOV") else "Nr"
    signed = "/".join(reversed(meta["DiesSigni"].split("-")))
    year, act = number.split("/")
    document = Document(doc_id, f"{meta['PopularTitle'] or meta['DocumentTitle']} ({kind} nr {act} af {signed or year})",
                        "web", url=ACT + number, official=True, retrieved_on=day)
    if meta["Status"].lower() == "historic":  # replaced; the register's end date can be later than the repeal
        document.repealed_on = meta["EndDate"] or day
    changes, loose = _changes(root, number, day)
    chapter = heading = ""
    for element in root.iterfind(".//DokumentIndhold//*"):
        if element.tag == "Kapitel":
            chapter = " ".join(_text(e) for e in element if e.tag in {"Explicatus", "Rubrica"})
        elif element.tag == "Rubrica" and element.getparent().tag == "ParagrafGruppe":
            heading = _text(element)
        elif element.tag == "Paragraf":
            place = _section(element)
            if chapter or heading:
                document.add(". ".join(filter(None, [chapter, heading])), place)
                chapter = heading = ""
            parts = element.findall("Stk")
            for index, part in enumerate(parts, 1):
                document.add((f"{place}. " if index == 1 else "") + _text(part),
                             place + (f", stk. {index}" if len(parts) > 1 else ""))
            for location, text in changes.pop(place, []):
                document.add(text, location)
    for location, text in [item for group in changes.values() for item in group] + loose:  # new sections come last
        document.add(text, location)
    return document
