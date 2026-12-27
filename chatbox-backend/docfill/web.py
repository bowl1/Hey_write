"""Open the pages the model found, so citations are checked against real text."""

from __future__ import annotations

import csv
import io
import ipaddress
import re
import socket
import threading
import time
import zipfile
from datetime import date
from decimal import Decimal
from urllib.parse import urljoin, urlsplit

import httpx

from .denmark import act_number, open_act
from .documents import Document, html_to_text, split_lines

MAX_PAGE_BYTES = 5 * 1024 * 1024
HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; HeyWrite/1.0)", "Accept-Language": "en,*;q=0.8"}

# Endings that a country keeps for its public bodies, such as gov.uk or go.jp. Only these countries reserve them: anyone
# can register go.it, so the ending alone proves nothing.
_RESERVED = {
    "gov": "ae al am ao au az ba bb bd bg bh bn br bs bt by cn co cy cz dz eg et fj ge gh gr hk hr ie il in iq it jm jo kh kw kz la "
           "lb lk lv ly ma me mk mm mo mt mu mv mw my mz na ng np om pg ph pk pl pt qa ro rs ru rw sa sc sg si sk sy tn tr tt tw ua "
           "uk vn za zm zw",
    "gob": "ar bo cl do ec es gt hn mx ni pa pe sv ve", "gub": "uy", "gouv": "bj ci cm fr ml ne sn tg", "govt": "nz",
    "gv": "at", "gc": "ca", "go": "cr id jp ke kr th tz ug", "admin": "ch",
}
# Official sites that no ending gives away. A site missing here is not lost: a second website can still confirm it.
_OFFICIAL_SITES = set("""europa.eu un.org worldbank.org imf.org oecd.org canada.ca gouv.qc.ca bund.de gesetze-im-internet.de
    bundesbank.de service-public.fr boe.es normattiva.it gazzettaufficiale.it bancaditalia.it overheid.nl rijksoverheid.nl
    belgium.be fgov.be irishstatutebook.ie citizensinformation.ie luxembourg.lu public.lu eesti.ee riigiteataja.ee lrv.lt
    regjeringen.no lovdata.no norge.no norges-bank.no skatteetaten.no finlex.fi suomi.fi vero.fi island.is althingi.is
    bankofengland.co.uk nhs.uk bankofcanada.ca federalreserve.gov
    retsinformation.dk lovtidende.dk ft.dk borger.dk domstol.dk forbrug.dk sm.dk skat.dk nationalbanken.dk statbank.dk dst.dk
    riksdagen.se regeringen.se government.se lagrummet.se domstol.se konsumentverket.se hallakonsument.se boverket.se
    skatteverket.se riksbank.se arn.se""".split())
_SHARED_ENDINGS = {"co", "com", "org", "net", "ac", "edu", "or", "ne", "nom", *_RESERVED}


class FetchError(RuntimeError):
    pass


def is_official(url: str) -> bool:
    """Whether a page belongs to a public body, anywhere in the world. Decided by its address, never by the model."""
    labels = (urlsplit(url).hostname or "").lower().split(".")
    if labels[-1] in {"gov", "int", "mil"}:  # not open to the public
        return True
    if len(labels) > 1 and labels[-1] in _RESERVED.get(labels[-2], "").split():
        return True
    return any(".".join(labels[i:]) in _OFFICIAL_SITES for i in range(len(labels)))


def site(url: str) -> str:
    """The website a page belongs to: shop.example.co.uk and www.example.co.uk are both example.co.uk."""
    labels = (urlsplit(url).hostname or "").lower().split(".")
    return ".".join(labels[-3 if len(labels) > 2 and len(labels[-1]) == 2 and labels[-2] in _SHARED_ENDINGS else -2:])


def assert_public(url: str) -> None:
    """Refuse addresses inside our own network (SSRF)."""
    parts = urlsplit(url)
    if parts.scheme not in {"http", "https"} or not parts.hostname or parts.username:
        raise FetchError("Unsupported address")
    if parts.port not in {None, 80, 443}:
        raise FetchError("Unsupported port")
    try:
        addresses = {info[4][0] for info in socket.getaddrinfo(parts.hostname, parts.port or 443)}
    except OSError as exc:
        raise FetchError("Address not found") from exc
    if not addresses or not all(ipaddress.ip_address(a.split("%")[0]).is_global for a in addresses):
        raise FetchError("Address is not public")


def download(url: str) -> tuple[str, str, bytes]:
    with httpx.Client(timeout=15, headers=HEADERS, follow_redirects=False) as client:
        for _ in range(5):
            assert_public(url)
            with client.stream("GET", url) as response:
                if response.is_redirect:
                    url = urljoin(url, response.headers["location"])
                    continue
                if response.status_code != 200:
                    raise FetchError(f"Page returned {response.status_code}")
                body = bytearray()
                for chunk in response.iter_bytes():
                    body += chunk
                    if len(body) > MAX_PAGE_BYTES:
                        raise FetchError("Page is too large")
                return url, response.headers.get("content-type", ""), bytes(body)
    raise FetchError("Too many redirects")


def repeal_date(text: str) -> str | None:
    """Swedish statutes on riksdagen.se say 'Upphävd: 2026-07-01' once repealed."""
    match = re.search(r"Upphävd\s*:\s*(\d{4}-\d{2}-\d{2})", text)
    return match.group(1) if match and match.group(1) <= date.today().isoformat() else None


def law_number(url: str) -> str | None:
    """The number of a Danish act when a page is its official text. That page is empty without a browser."""
    return act_number(url) if "retsinformation.dk/eli/lta/" in url else None


def open_page(doc_id: str, url: str) -> Document:
    if (urlsplit(url).hostname or "").endswith("retsinformation.dk"):
        raise FetchError("Open this law with open_law and its number")
    try:
        final_url, content_type, body = download(url)
    except httpx.HTTPError as exc:
        raise FetchError("Page could not be opened") from exc
    document = Document(doc_id, urlsplit(final_url).hostname or final_url, "web", url=final_url,
                        official=is_official(final_url), retrieved_on=date.today().isoformat())
    if "pdf" in content_type:
        from .documents import _pdf
        try:
            _pdf(document, body)
        except Exception as exc:
            raise FetchError("PDF could not be read") from exc
    elif "html" in content_type:
        from bs4 import BeautifulSoup
        from bs4.dammit import UnicodeDammit
        stated = re.search(r"charset=[\"']?([\w-]+)", content_type)
        html = UnicodeDammit(body, [stated[1]] if stated else ["utf-8"]).unicode_markup or body.decode("utf-8", errors="replace")
        title = BeautifulSoup(html, "html.parser").title
        if title and title.get_text(strip=True):
            document.name = title.get_text(" ", strip=True)[:120]
        text = html_to_text(html)
        document.repealed_on = repeal_date(text)
        _add_text(document, text)
    elif "text/plain" in content_type:
        text = body.decode("utf-8", errors="replace")
        document.repealed_on = repeal_date(text)
        _add_text(document, text)
    else:
        raise FetchError("Unsupported page type")
    if not document.blocks:
        raise FetchError("Page has no readable text")
    return document


def open_law(doc_id: str, number: str) -> Document:
    """The official text of a law: Swedish by its SFS number, Danish by its year and number."""
    match = re.fullmatch(r"\s*(?:SFS\s*)?(\d{4}):(\d{1,4})\s*", number, re.I)
    if match:
        return open_page(doc_id, "https://www.riksdagen.se/sv/dokument-och-lagar/dokument/svensk-forfattningssamling/"
                                 f"lag_sfs-{match[1]}-{match[2]}/")
    if not (danish := act_number(number)):
        raise FetchError("This only opens Swedish laws, such as 1970:994, and Danish ones, such as 2022/341. "
                         "For any other country, search the web and open the official text")
    try:
        return open_act(doc_id, danish, date.today().isoformat())
    except httpx.HTTPError as exc:
        raise FetchError("The law could not be opened") from exc


_SECTION = re.compile(r"(§+\s?\d+(?:\s?[a-z]\b)?|(?:section|sec\.|article|art\.|artikel|artículo|articolo|artigo)\s\d+[\w.-]*|"
                      r"第[\d〇零一二三四五六七八九十百千]+条)", re.I)


def _add_text(document: Document, text: str) -> None:
    """Label each paragraph with its chapter and section, as in '6 kap. 2 §'."""
    chapter = section = ""
    any_section = False
    lines: list[str] = []
    for line in text.splitlines():  # "... enligt 18 kap." + "6 § rättegångsbalken" is one sentence
        if lines and re.search(r"\S \d+ kap\.$", lines[-1].strip()) and re.match(r"\s*\d+(\s?[a-z])?\s?§", line):
            lines[-1] += " " + line.strip()
        else:
            lines.append(line)
    seen: set[str] = set()  # riksdagen.se prints each law twice on one page
    for chunk in split_lines(lines)[:4900]:
        if len(chunk) > 60 and chunk in seen:
            continue
        seen.add(chunk)
        start = None
        if chunk == "Övergångsbestämmelser" and any_section:  # not the table of contents
            chapter, section = chunk, ""
        elif heading := re.match(r"(\d+ kap\.)", chunk):
            chapter, section = heading.group(1), ""
        elif start := re.match(r"(\d+(?:\s?[a-z])?\s?§)", chunk):
            section, any_section = start.group(1), True
        elif start := _SECTION.match(chunk):  # "§ 535", "Section 21", "Article 5", "第五条"
            chapter, section, any_section = "", start.group(1), True
        is_heading = not start and not chunk.endswith((".", ",", ":", "eller", "och")) and len(chunk) < 120
        document.add(chunk, " ".join(filter(None, [chapter, "" if is_heading else section])) or "Web page")


# The European Central Bank publishes about thirty currencies per euro, so any pair of them can be worked out.
# For Swedish kronor the Riksbank has more currencies. Any other currency is looked up with a web search.
ECB = "European Central Bank"
ECB_HISTORY = "https://www.ecb.europa.eu/stats/eurofxref/eurofxref-hist.zip"
ECB_PAGE = "https://www.ecb.europa.eu/stats/policy_and_exchange_rates/euro_reference_exchange_rates/html/eurofxref-graph-"
_rates: dict[tuple[str, str, str], tuple[str, dict[str, str]]] = {}  # (home, currency, year): when fetched, rate per day
_rates_lock = threading.Lock()


def _bank(home: str) -> str:
    return "Sveriges Riksbank" if home == "SEK" else ECB


def _rate_url(home: str, currency: str, start: str, end: str) -> str:
    if home == "SEK":
        return f"https://api.riksbank.se/swea/v1/Observations/SEK{currency}PMI/{start}/{end}"
    return ECB_HISTORY if start != end else f"{ECB_PAGE}{(home if currency == 'EUR' else currency).lower()}.en.html"


def _four_decimals(rate: Decimal) -> str:
    """At least four decimals, so that a rate such as 11.196 is never read as eleven thousand."""
    return f"{max(rate.normalize(), rate.quantize(Decimal('0.0001')), key=lambda r: -r.as_tuple().exponent):f}"


def _read_rates(home: str, currency: str, year: str, response: httpx.Response) -> dict[str, str]:
    if home == "SEK":
        return {row["date"]: _four_decimals(Decimal(str(row["value"]))) for row in response.json()}
    # One file holds every day since 1999, as units of each currency per euro.
    with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
        rows = list(csv.DictReader(io.StringIO(archive.read(archive.namelist()[0]).decode())))
    if not rows or "USD" not in rows[0]:
        raise ValueError("Unexpected reply")
    rates = {}
    for row in rows:
        per_euro = "1" if currency == "EUR" else row.get(currency) or "N/A"
        home_per_euro = "1" if home == "EUR" else row.get(home) or "N/A"
        if row["Date"].startswith(year) and "N/A" not in (per_euro, home_per_euro):
            rate = Decimal(home_per_euro) / Decimal(per_euro)
            rates[row["Date"]] = f"{rate:.4f}" if rate >= Decimal("0.1") else f"{rate:.6f}"
    return rates


def _year_of_rates(home: str, currency: str, day: str) -> dict[str, str]:
    """All rates of one year in one request: the banks allow few requests, and past rates never change."""
    year, today, bank = day[:4], date.today().isoformat(), _bank(home)
    with _rates_lock:
        fetched, rates = _rates.get((home, currency, year), ("", {}))
        if day in rates or fetched > day:
            return rates
        url = _rate_url(home, currency, f"{year}-01-01", min(f"{year}-12-31", today))
        for attempt in range(3):
            try:
                response = httpx.get(url, timeout=20, headers=HEADERS)
                if response.status_code == 429 and attempt < 2:
                    wait = response.headers.get("retry-after", "")
                    time.sleep(min(int(wait) if wait.isdigit() else 20, 45) + 1)
                    continue
                if response.status_code in {204, 400, 404}:
                    raise FetchError(f"{bank} has no rates from {currency} to {home} for {year}. Search the web for it.")
                response.raise_for_status()
                rates = _read_rates(home, currency, year, response)
            except (httpx.HTTPError, ValueError, zipfile.BadZipFile) as exc:
                raise FetchError(f"The rate service of {bank} is busy or unavailable. The rate may exist; "
                                 "say that it could not be looked up.") from exc
            if not rates:
                raise FetchError(f"{bank} has no rates from {currency} to {home} for {year}. Search the web for it.")
            _rates[home, currency, year] = today, rates
            return rates
        raise FetchError(f"The rate service of {bank} is busy")


def is_rate(url: str | None) -> bool:
    return (url or "").startswith(("https://api.riksbank.se/", ECB_PAGE))


def exchange_rate(doc_id: str, currency: str, home: str, day: str) -> Document:
    """A central bank's published rate, from its open data."""
    currency, home = currency.strip().upper(), home.strip().upper()
    if not all(re.fullmatch(r"[A-Z]{3}", code) for code in (currency, home)) or currency == home:
        raise FetchError("Use two different three-letter currency codes")
    try:
        date.fromisoformat(day)
    except ValueError as exc:
        raise FetchError("Use a YYYY-MM-DD date") from exc
    if day > date.today().isoformat():
        raise FetchError("That date is in the future")
    rates = _year_of_rates(home, currency, day)
    if day not in rates:
        earlier = max((d for d in rates if d < day), default=None)
        raise FetchError(f"{_bank(home)} published no {currency} rate for {day}; it may be a weekend or holiday."
                         + (f" The last rate before it is from {earlier}." if earlier else ""))
    document = Document(doc_id, f"{_bank(home)} exchange rates", "web", url=_rate_url(home, currency, day, day),
                        official=True, retrieved_on=date.today().isoformat())
    document.add(f"1 {currency} = {rates[day]} {home} on {day}", f"{currency} to {home}")
    return document
