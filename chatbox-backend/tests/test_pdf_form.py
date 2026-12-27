import io
import unittest

import pdfplumber
from PIL import Image
from pypdf import PdfReader, PdfWriter, Transformation
from reportlab.pdfgen.canvas import Canvas

from docfill.documents import DocumentError
from docfill.template import export_template, parse_template

LONG = "Keep it covered in the fridge at 4 °C or below, on the bottom shelf, away from food that is eaten raw. " * 4


def drawn(draw, height=842) -> bytes:
    output = io.BytesIO()
    canvas = Canvas(output, pagesize=(595, height))
    canvas.setFont("Helvetica", 11)
    draw(canvas)
    canvas.save()
    return output.getvalue()


def plan(canvas):
    canvas.drawString(60, 780, "Dinner plan")
    canvas.drawString(60, 750, "Name")
    canvas.line(100, 748, 300, 748)
    canvas.drawString(320, 750, "Date: ________________")
    canvas.drawString(60, 720, "City: [City]")
    canvas.drawString(320, 720, "Phone:")
    canvas.drawString(60, 690, "Total:")
    canvas.drawString(150, 690, "100 EUR")
    canvas.drawString(60, 675, "Contents .................... 3")
    grid(canvas, [660, 635, 600, 565], ["Food", "Amount", "Storage"], ["Chicken", "Salmon"])


def grid(canvas, ys, titles, names):
    xs = [60, 200, 350, 530]
    for x in xs:
        canvas.line(x, ys[0], x, ys[-1])
    for y in ys:
        canvas.line(xs[0], y, xs[-1], y)
    for x, title in zip(xs, titles):
        canvas.drawString(x + 4, ys[0] - 17, title)
    for y, name in zip(ys[len(ys) - len(names) - 1:], names):
        canvas.drawString(64, y - 22, name)


def form(canvas):
    fields = canvas.acroForm
    canvas.drawString(60, 250, "Full name:")
    fields.textfield(name="a1", x=140, y=242, width=200, height=20)
    canvas.drawString(60, 215, "Country:")
    fields.choice(name="c1", x=140, y=207, width=150, height=20, options=[" ", "Denmark", "Sweden"], value=" ")
    fields.checkbox(name="k1", x=60, y=170, size=16)
    canvas.drawString(82, 174, "I live alone")
    canvas.drawString(60, 140, "Postcode")
    fields.textfield(name="z1", x=140, y=132, width=60, height=20, maxlen=4)
    fields.textfield(name="done", x=140, y=100, width=60, height=20, value="kept")


def fill(data, **answers):
    template = parse_template("t.pdf", data)
    ids = {f"{s.group_label}/{s.label}" if s.ref.startswith("t") else s.label: s.id for s in template.slots}
    return export_template("t.pdf", data, {ids[name.replace("__", "/").replace("_", " ")]: v for name, v in answers.items()})


def places(data, *words):
    """The page and position of each word."""
    found = {}
    with pdfplumber.open(io.BytesIO(data)) as pdf:
        for number, page in enumerate(pdf.pages):
            for word in page.extract_words():
                found.setdefault(word["text"], (number, round(word["x0"]), round(word["bottom"])))
    return [found.get(word) for word in words]


class FlatPdfTests(unittest.TestCase):
    def test_finds_lines_placeholders_labels_and_empty_cells(self):
        template = parse_template("t.pdf", drawn(plan))
        self.assertEqual([(s.group_label, s.label) for s in template.slots], [
            ("Chicken", "Amount"), ("Chicken", "Storage"), ("Salmon", "Amount"), ("Salmon", "Storage"),
            ("Details", "Name"), ("Details", "Date"), ("Details", "City"), ("Details", "Phone")])
        self.assertIn("Total:   100 EUR", template.outline)  # already filled in
        self.assertIn("| Salmon | <S3> | <S4> |", template.outline)

    def test_answers_stand_next_to_their_labels_on_the_original_page(self):
        data = drawn(plan)
        output = fill(data, Name="Søren", Phone="12345678", Chicken__Amount="600", Salmon__Amount="400")
        name, answer, phone, number, chicken, amount, second = places(output, "Name", "Søren", "Phone:", "12345678", "Chicken", "600", "400")
        self.assertLess(abs(name[2] - answer[2]), 4)
        self.assertTrue(100 <= answer[1] < 110)
        self.assertLess(abs(phone[2] - number[2]), 4)
        self.assertTrue(200 < amount[1] < 210 and abs(amount[2] - chicken[2]) < 6 and second[2] > amount[2])
        self.assertIn("100 EUR", PdfReader(io.BytesIO(output)).pages[0].extract_text())

    def test_turned_and_shifted_pages_are_filled_in_the_same_places(self):
        straight = places(fill(drawn(plan), Name="Anna", Salmon__Amount="400"), "Anna", "400")
        turned, shifted = PdfWriter(clone_from=io.BytesIO(drawn(plan))), PdfWriter(clone_from=io.BytesIO(drawn(plan)))
        page = turned.pages[0]
        page.add_transformation(Transformation().rotate(90).translate(842, 0))
        page.mediabox.upper_right = page.cropbox.upper_right = (842, 595)
        page.rotate(90)
        page = shifted.pages[0]
        page.add_transformation(Transformation().translate(100, 50))
        for box in (page.mediabox, page.cropbox):
            box.lower_left, box.upper_right = (100, 50), (695, 892)
        for writer in (turned, shifted):
            data = io.BytesIO()
            writer.write(data)
            for a, b in zip(places(fill(data.getvalue(), Name="Anna", Salmon__Amount="400"), "Anna", "400"), straight):
                self.assertLess(abs(a[1] - b[1]) + abs(a[2] - b[2]), 4)

    def test_a_long_answer_wraps_and_one_that_cannot_fit_moves_to_an_extra_page(self):
        output = PdfReader(io.BytesIO(fill(drawn(plan), Chicken__Storage="Covered, on the bottom shelf of the fridge", Salmon__Storage=LONG)))
        self.assertEqual(len(output.pages), 2)
        self.assertIn("See note 1", output.pages[0].extract_text())
        self.assertIn("bottom shelf of the fridge", " ".join(output.pages[0].extract_text().split()))
        self.assertEqual(" ".join(output.pages[1].extract_text().split()).count("away from food that is eaten raw."), 4)

    def test_a_table_that_goes_on_keeps_its_column_titles(self):
        def draw(canvas):
            plan(canvas)
            canvas.showPage()
            canvas.setFont("Helvetica", 11)
            grid(canvas, [800, 765, 730], [], ["Beef", "Rice"])
        labels = [(s.group_label, s.label) for s in parse_template("t.pdf", drawn(draw)).slots]
        self.assertIn(("Rice", "Storage"), labels)

    def test_other_scripts_are_written_or_refused_but_never_garbled(self):
        output = PdfReader(io.BytesIO(fill(drawn(plan), Name="Łódź Çelik Ελένη Иван", City="北京", Phone="東京タワー")))
        text = output.pages[0].extract_text()
        for word in ("Łódź", "Çelik", "Ελένη", "Иван", "北京", "東京タワー"):
            self.assertIn(word, text)
        with self.assertRaisesRegex(DocumentError, "script"):
            fill(drawn(plan), Name="مرحبا")

    def test_a_scan_a_locked_file_and_a_finished_page_explain_what_to_do(self):
        scan = io.BytesIO()
        Image.new("RGB", (600, 800), "white").save(scan, "PDF")
        locked, writer = io.BytesIO(), PdfWriter(clone_from=io.BytesIO(drawn(plan)))
        writer.encrypt("secret", algorithm="AES-256")
        writer.write(locked)
        for data, message in ((scan.getvalue(), "scan"), (locked.getvalue(), "password"), (b"x", "could not be read"),
                              (drawn(lambda c: c.drawString(60, 700, "This letter has nothing to fill in.")), "No blanks")):
            with self.assertRaisesRegex(DocumentError, message):
                parse_template("t.pdf", data)


class FormFieldTests(unittest.TestCase):
    def test_fields_are_named_by_the_text_beside_them(self):
        template = parse_template("t.pdf", drawn(form, 300))
        self.assertEqual([s.label.split(" (")[0] for s in template.slots], ["Full name", "Country", "I live alone", "Postcode"])
        self.assertIn("choose one: Denmark, Sweden", template.slots[1].label)

    def fields(self, values):
        data = drawn(form, 300)
        ids = [s.id for s in parse_template("t.pdf", data).slots]
        reader = PdfReader(io.BytesIO(export_template("t.pdf", data, dict(zip(ids, values)))))
        return {name: str(f.get("/V", "")) for name, f in reader.get_fields().items()}, reader

    def test_fields_stay_editable_and_get_their_values(self):
        found, reader = self.fields(["Søren Prøvesen", "sweden", "Yes", "8000"])
        self.assertEqual(found, {"a1": "Søren Prøvesen", "c1": "Sweden", "k1": "/Yes", "z1": "8000", "done": "kept"})
        self.assertEqual(len(reader.pages), 1)

    def test_a_long_answer_shrinks_or_wraps_in_its_field(self):
        found, reader = self.fields(["Example Books and Stationery Company of Springfield", "", "", ""])
        self.assertEqual((found["a1"], len(reader.pages)), ("Example Books and Stationery Company of Springfield", 1))
        size = next(a.get_object()["/DA"] for a in reader.pages[0]["/Annots"] if a.get_object().get("/T") == "a1").split()[1]
        self.assertLess(float(size), 12)

        def draw(canvas):
            canvas.drawString(60, 250, "Address:")
            canvas.acroForm.textfield(name="m", x=140, y=200, width=150, height=60, fieldFlags="multiline", maxlen=2000)
        data = drawn(draw, 300)
        slot = parse_template("t.pdf", data).slots[0].id
        for answer, pages in (("Example Books LLC, 5 Sample Road, Springfield", 1), (LONG, 2)):
            output = PdfReader(io.BytesIO(export_template("t.pdf", data, {slot: answer})))
            self.assertEqual(len(output.pages), pages)
            value = str(output.get_fields()["m"].get("/V", ""))
            self.assertEqual(" ".join(value.split()), answer if pages == 1 else "")

    def test_an_answer_a_field_cannot_hold_is_not_cut_off(self):
        found, reader = self.fields(["", "Norway", "No", "DK-8000"])
        self.assertEqual((found["c1"].strip(), found["k1"], found["z1"]), ("", "/Off", ""))
        notes = reader.pages[1].extract_text()
        self.assertIn("Norway", notes)
        self.assertIn("DK-8000", notes)


if __name__ == "__main__":
    unittest.main()
