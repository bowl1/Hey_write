"""Rebuild the fictional example files. Needs reportlab: pip install reportlab"""

from email.message import EmailMessage
from pathlib import Path

import cv2
import numpy as np
import reportlab
from docx import Document
from docx.enum.section import WD_ORIENT
from docx.shared import Pt, RGBColor
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from PIL import Image, ImageDraw, ImageFont
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

HERE = Path(__file__).parent
RENTAL, TRIP = HERE / "rental-contract", HERE / "trip-spending"
FONTS = Path(reportlab.__file__).parent / "fonts"
FONT, FONT_BOLD = str(FONTS / "Vera.ttf"), str(FONTS / "VeraBd.ttf")
STYLES = getSampleStyleSheet()


def pdf(path: Path, title: str, lines: list[str]) -> None:
    story = [Paragraph(title, STYLES["Title"]), Spacer(1, 10)]
    for line in lines:
        story += [Paragraph(line, STYLES["BodyText"]), Spacer(1, 7)]
    SimpleDocTemplate(str(path), pagesize=A4, title=title, author="HeyWrite example").build(story)


def email(path: Path, sender: str, to: str, day: str, subject: str, body: str) -> None:
    message = EmailMessage()
    message["From"], message["To"], message["Date"], message["Subject"] = sender, to, day, subject
    message.set_content(body)
    path.write_bytes(bytes(message))


def shade(cell, color: str) -> None:
    element = OxmlElement("w:shd")
    element.set(qn("w:val"), "clear")
    element.set(qn("w:fill"), color)
    cell._tc.get_or_add_tcPr().append(element)


def rental() -> None:
    pdf(RENTAL / "rental-contract.pdf", "Rental Contract", [
        "Fictional example. Private rental of an owner-occupied apartment (ejerlejlighed) in Denmark.",
        "1. Parties. Landlord: Karin Eksempelsen, a private individual who owns the apartment and rents out no other "
        "home. Tenant: Alex Testberg.",
        "2. Apartment. Prøvegade 12, 2. tv., 2100 København Ø. Two rooms and kitchen, 48 square metres. The building was "
        "taken into use in 2015. The apartment is to be used as the tenant's home.",
        "3. Period. The contract is signed on 15 December 2026. It runs from 1 February 2027 until further notice.",
        "4. Rent. The rent is DKK 11,500 per month, paid in advance by bank transfer no later than the first weekday "
        "of each month.",
        "5. Utilities. The tenant pays for household electricity and broadband separately, in addition to the rent.",
        "6. Deposit. The tenant pays a deposit of DKK 46,000, equal to four months' rent, before moving in.",
        "7. Notice. The tenant must give six months' notice. The landlord may end the contract with one month's "
        "notice.",
        "8. Rent changes. The landlord may raise the rent at any time by informing the tenant one week in advance.",
        "9. Repairs. The tenant pays for all maintenance and repairs in the apartment, including kitchen appliances that stop working "
        "through normal use.",
        "10. Access. The landlord may enter the apartment at any time without informing the tenant.",
        "11. Subletting. The tenant may not sublet the apartment or any room in it.",
        "12. Use. The tenant may not work from home in the apartment.",
    ])

    listing = Document()
    listing.add_heading("Bright two-room apartment in Østerbro", 1)
    listing.add_paragraph("Fictional example. Published 1 December 2026.")
    table = listing.add_table(rows=0, cols=2, style="Table Grid")
    for left, right in [("Address", "Prøvegade 12, København Ø"), ("Size", "48 square metres, 2 rooms and kitchen"),
                        ("Rent", "DKK 10,900 per month"), ("Included", "Heating, water, electricity and broadband"),
                        ("Deposit", "Three months' rent"), ("Available", "From 1 February 2027, until further notice")]:
        cells = table.add_row().cells
        cells[0].text, cells[1].text = left, right
    listing.save(RENTAL / "apartment-listing.docx")

    email(RENTAL / "landlord-emails.eml", "Karin Eksempelsen <karin@example.com>", "Alex Testberg <alex@example.com>",
          "Thu, 10 Dec 2026 18:20:00 +0100", "Re: Questions about the apartment", """Hi Alex,

Thanks for coming to the viewing. Here are the answers to your questions.

Electricity and broadband are included in the rent, so you do not need your own contracts.

If the fridge, stove or dishwasher breaks through normal use, I will pay for the repair.

You will get the deposit back within 14 days after you move out, if nothing is damaged.

I will send the contract next week.

Best regards,
Karin
""")

    checklist = Document()
    section = checklist.sections[0]
    section.orientation = WD_ORIENT.LANDSCAPE
    section.page_width, section.page_height = section.page_height, section.page_width
    checklist.styles["Normal"].font.name, checklist.styles["Normal"].font.size = "Calibri", Pt(10)
    checklist.add_heading("Rental contract checklist (Denmark)", 1)
    checklist.add_paragraph("Complete this before signing. It supports your decision and is not legal advice.")
    checklist.add_paragraph("Apartment: [Apartment address]")
    checklist.add_paragraph("Landlord: [Landlord]")
    checklist.add_paragraph("Rental period: [Start date and length]")
    questions = [
        "Monthly rent", "Electricity, water and broadband", "Deposit: amount and when it is returned",
        "Notice period for the tenant", "Notice period for the landlord", "Rent increases",
        "Who pays for repairs", "Landlord's access to the home", "Subletting", "Other unusual terms"]
    header = ["What to check", "What the contract says", "Differences from the listing and emails",
              "What Danish law says", "What to do before signing"]
    table = checklist.add_table(rows=1, cols=len(header), style="Table Grid")
    for cell, text in zip(table.rows[0].cells, header):
        cell.text = ""
        run = cell.paragraphs[0].add_run(text)
        run.bold, run.font.color.rgb = True, RGBColor(255, 255, 255)
        shade(cell, "2F4858")
    for question in questions:
        cells = table.add_row().cells
        cells[0].text = ""
        cells[0].paragraphs[0].add_run(question).bold = True
    checklist.save(RENTAL / "rental-checklist.docx")


def receipt(lines: list[str], width: int = 620) -> Image.Image:
    """Draw a till receipt. "Left|Right" puts a price at the right edge, "#" makes a large heading."""
    image = Image.new("RGB", (width, 70 + 40 * len(lines)), "#fbfaf5")
    draw, y = ImageDraw.Draw(image), 35
    for text in lines:
        big = text.startswith("#")
        font = ImageFont.truetype(FONT_BOLD if big else FONT, 32 if big else 22)
        left, _, right = text.lstrip("#").partition("|")
        if right:
            draw.text((40, y), left, "#2a2a2c", font)
            draw.text((width - 40, y), right, "#2a2a2c", font, anchor="ra")
        elif text == "-":
            draw.line((40, y + 14, width - 40, y + 14), "#77777a", 2)
        else:
            draw.text((width / 2, y), left, "#2a2a2c", font, anchor="ma")
        y += 40
    return image


def photo(path: Path, paper: Image.Image, corners: list[tuple[int, int]], table: tuple[int, int, int], seed: int) -> None:
    """Turn a drawing into something like a phone photo: perspective, shadow, uneven light, blur and noise."""
    random, size = np.random.default_rng(seed), (1200, 1600)
    grain = cv2.resize(random.normal(0, 9, (1600, 30)).astype(np.float32), size, interpolation=cv2.INTER_CUBIC)
    scene = np.clip(np.array(table, np.float32) + grain[..., None], 0, 255)
    w, h = paper.size
    warp = cv2.getPerspectiveTransform(np.float32([(0, 0), (w, 0), (w, h), (0, h)]), np.float32(corners))
    mask = cv2.warpPerspective(np.ones((h, w), np.float32), warp, size)[..., None]
    shadow = cv2.GaussianBlur(np.roll(mask[..., 0], (22, 18), (0, 1)), (0, 0), 16)[..., None]
    scene = scene * (1 - 0.45 * shadow) * (1 - mask) + cv2.warpPerspective(
        np.array(paper, np.float32), warp, size, flags=cv2.INTER_AREA) * mask
    light = np.linspace(1.04, 0.76, 1200)[None, :, None] * np.linspace(1.0, 0.9, 1600)[:, None, None]
    scene = cv2.GaussianBlur(scene * light, (0, 0), 0.9) + random.normal(0, 5, (1600, 1200, 3))
    Image.fromarray(np.clip(scene, 0, 255).astype(np.uint8)).save(path, quality=82)


def bank_screenshot(path: Path) -> None:
    image = Image.new("RGB", (900, 1150), "#f4f5f7")
    draw = ImageDraw.Draw(image)

    def write(x, y, text, size, color="#1d2430", bold=False, anchor="la"):
        draw.text((x, y), text, color, ImageFont.truetype(FONT_BOLD if bold else FONT, size), anchor)
    write(50, 30, "09:41", 24, bold=True)
    write(50, 95, "Prøvebanken", 40, bold=True)
    write(50, 155, "Card payments", 26, "#5b6472")
    y = 230
    for day, shop, amount in (("3 Dec 2026", "Hotel Beispiel Berlin", "-258,00 EUR"),
                              ("2 Dec 2026", "Restaurant Muster Berlin", "-84,50 EUR"),
                              ("1 Dec 2026", "Beispiel Rail", "-59,90 EUR"),
                              ("30 Nov 2026", "Café Exempel Malmö", "-189,00 SEK")):
        draw.rounded_rectangle((35, y, 865, y + 170), 22, "white")
        write(70, y + 38, shop, 28, bold=True)
        write(70, y + 98, day, 24, "#5b6472")
        write(830, y + 62, amount, 28, bold=True, anchor="ra")
        y += 195
    write(450, 1060, "Fictional example", 22, "#8a92a0", anchor="ma")
    image.save(path)


def trip() -> None:
    photo(TRIP / "lunch-receipt.jpg", receipt([
        "#Café Exempel", "Exempelgatan 5, Malmö", "Fictional example", "-", "2026-11-30|13:05", "-",
        "1 Dagens lunch|129,00", "1 Kaffe|42,00", "1 Mineralvatten|18,00", "-", "TOTALT SEK|189,00", "Varav moms 12 %|20,25", "-",
        "Betalt med kort", "Tack för besöket!"]),
        [(255, 230), (930, 175), (985, 1330), (215, 1290)], (122, 84, 58), 1)
    photo(TRIP / "dinner-receipt.jpg", receipt([
        "#Restaurant Muster", "Beispielstraße 12, 10115 Berlin", "Fictional example", "-", "02.12.2026|19:42", "-",
        "1 Abendmenü|42,00", "1 Mineralwasser|6,50", "-", "SUMME EUR|48,50", "inkl. MwSt.|7,74", "-", "Kartenzahlung",
        "Vielen Dank für Ihren Besuch"]),
        [(300, 150), (1010, 260), (880, 1400), (170, 1270)], (92, 98, 104), 2)

    # A scan: the page is one picture, so there is no text to copy out of the PDF.
    page = Image.new("RGB", (1240, 1754), "white")
    draw = ImageDraw.Draw(page)
    draw.text((130, 150), "Hotel Beispiel Berlin", "#222", ImageFont.truetype(FONT_BOLD, 46))
    for i, text in enumerate([
            "Fictional example", "", "Invoice 2026-4471", "Guest: Alex Testberg", "",
            "Arrival: 1 December 2026", "Departure: 3 December 2026", "2 nights, single room with breakfast", "",
            "Total including VAT: EUR 258,00", "Paid by card on 3 December 2026"]):
        draw.text((130, 270 + 58 * i), text, "#222", ImageFont.truetype(FONT, 29))
    noise = np.random.default_rng(3).normal(0, 6, (1754, 1240, 1))
    page = Image.fromarray(np.clip(np.array(page.rotate(0.7, fillcolor="white"), np.float32) - 6 + noise, 0, 255).astype(np.uint8))
    page.save(TRIP / "hotel-invoice-scan.pdf", resolution=150, quality=80)

    bank_screenshot(TRIP / "bank-app.png")
    email(TRIP / "train-ticket.eml", "Beispiel Rail <tickets@example.com>", "Alex Testberg <alex@example.com>",
          "Fri, 20 Nov 2026 20:15:00 +0100", "Your ticket Copenhagen - Berlin", """Booking EX4M9

Passenger: Alex Testberg

Copenhagen to Berlin, 1 December 2026, departure 07:26, second class.

Total price: EUR 59.90. Your card is charged on the day of travel, 1 December 2026.
""")
    (TRIP / "my-budget.txt").write_text("""My trip to Berlin, with a day in Malmö first. I live in Copenhagen.

Travel dates: 30 November to 3 December 2026

Hotel: at most EUR 130 per night.

Food: at most EUR 45 for one dinner and SEK 200 for one lunch.

Trains: at most EUR 80.
""", encoding="utf-8")

    book = Workbook()
    sheet = book.active
    sheet.title = "Trip spending"
    sheet["A1"] = "What my trip cost"
    sheet["A1"].font = Font(size=16, bold=True)
    for row, label in enumerate(["Traveller:", "Destination:", "Travel dates:", "Travel insurance number:"], 3):
        sheet.cell(row, 1, label).font = Font(bold=True)
        sheet.cell(row, 2).border = Border(bottom=Side(style="thin"))
    thin = Side(style="thin", color="999999")
    box = Border(left=thin, right=thin, top=thin, bottom=thin)
    header = ["Payment date", "What I paid for", "Currency", "Amount", "Rate to DKK", "Amount in DKK", "Within my budget?"]
    for column, title in enumerate(header, 1):
        cell = sheet.cell(8, column, title)
        cell.font, cell.fill, cell.border = Font(bold=True, color="FFFFFF"), PatternFill("solid", fgColor="2F4858"), box
    for row in range(9, 15):
        for column in range(1, 8):
            cell = sheet.cell(row, column)
            cell.border, cell.alignment = box, Alignment(wrap_text=True, vertical="top")
        sheet.cell(row, 1).number_format = "yyyy-mm-dd"
        sheet.cell(row, 4).number_format = sheet.cell(row, 6).number_format = "#,##0.00"
        sheet.cell(row, 5).number_format = "0.0000"
    sheet["E15"], sheet["F15"] = "Total DKK", "=SUM(F9:F14)"
    sheet["E15"].font = sheet["F15"].font = Font(bold=True)
    sheet["F15"].number_format = "#,##0.00"
    for column, width in zip("ABCDEFG", (25, 30, 10, 12, 13, 15, 38)):
        sheet.column_dimensions[column].width = width
    book.save(TRIP / "trip-spending.xlsx")


if __name__ == "__main__":
    RENTAL.mkdir(exist_ok=True)
    TRIP.mkdir(exist_ok=True)
    rental()
    trip()
