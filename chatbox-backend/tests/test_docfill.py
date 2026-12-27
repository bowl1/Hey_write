import io
import json
import os
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import httpx
from docx import Document as Docx
from fastapi.testclient import TestClient
from openpyxl import Workbook, load_workbook
from PIL import Image

from docfill import api, denmark, tracing, web
from docfill.agent import Run, one_figure
from docfill.law import Governing, _same_law, check_choice
from docfill.documents import Block, Document, DocumentError, parse_document
from docfill.llm import ModelError, token_counts
from docfill.retrieval import HybridIndex
from docfill.template import export_template, parse_template
from docfill.verify import calculate, check_evidence, dates, numbers, quote_in, unsupported_figures
from main import app

os.environ["LANGFUSE_TRACING_ENABLED"] = "false"  # tests must never send traces
SAMPLES = Path(__file__).resolve().parent.parent / "samples"


def load(sample, name):
    return (SAMPLES / sample / name).read_bytes()


def call(name, args, call_id="c1"):
    return {"role": "assistant", "tool_calls": [
        {"id": call_id, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]}


class FakeModel:
    """Plays back a script for the agent; plans and verdicts are generated."""

    def __init__(self, kinds, script, reject=(), rivals=()):
        self.kinds, self.script, self.reject, self.rivals = kinds, list(script), set(reject), list(rivals)
        self.seen, self.questions, self.urls = [], [], []

    def chat(self, messages, tools, force=None):
        if force == "submit_plan":
            return call("submit_plan", {"purpose": "test", "jurisdiction": "Sweden", "columns": [
                {"column": c, "kind": k, "instruction": ""} for c, k in self.kinds.items()]})
        if force == "submit_verdicts":
            claims = json.loads(messages[-1]["content"])
            return call("submit_verdicts", {"verdicts": [
                {"slot_id": c["slot_id"], "supported": c["slot_id"] not in self.reject, "reason": "wrong party"}
                for c in claims]})
        if force == "submit_disagreements":
            return call("submit_disagreements", {"disagreements": self.rivals})
        self.seen.append(messages)
        return self.script.pop(0)

    def web_search(self, question):
        self.questions.append(question)
        return {"answer": "", "urls": self.urls}


def word_template(*headers, rows=("Rent",)):
    doc = Docx()
    table = doc.add_table(rows=1, cols=len(headers))
    for cell, text in zip(table.rows[0].cells, headers):
        cell.text = text
    for row in rows:
        table.add_row().cells[0].text = row
    output = io.BytesIO()
    doc.save(output)
    return parse_template("t.docx", output.getvalue())


CONTRACT = Document("D1", "contract.pdf", "file", [Block("D1-1", "4. The rent is SEK 14,500 per month.", "Page 1")])
LISTING = Document("D2", "listing.docx", "file", [Block("D2-1", "Rent | SEK 13,900 per month", "Table 1, row 3")])


def fill(kind, script, reject=(), pages=None, documents=(CONTRACT, LISTING)):
    model = FakeModel({"t0:Answer": kind}, script, reject)
    run = Run(model, word_template("Item", "Answer"), list(documents))
    for document in pages or []:
        run.blocks.update({b.id: (document, b) for b in document.blocks})
    events = list(run.stream())
    answers = [a for e in events if e["type"] == "answers" for a in e["answers"]]
    return (answers[0] if answers else None), model, events


def submit(**answer):
    return call("submit_answers", {"answers": [{"slot_id": "S1", "status": "filled", "evidence": []} | answer]})


RENT = {"source_id": "D1-1", "quote": "SEK 14,500 per month"}


class VerificationTests(unittest.TestCase):
    def test_quotes_match_across_layout_but_not_across_meaning(self):
        block = Block("D1-1", "Notice:  three\u00a0months’ notice, SEK 14,500", "Page 1")
        self.assertTrue(quote_in("three months' notice", block))
        self.assertFalse(quote_in("two months' notice", block))
        self.assertFalse(quote_in("4,500", block))
        self.assertFalse(quote_in("", block))

    def test_numbers_and_dates_are_compared_by_value(self):
        for text in ("1,500.00", "1 500,00", "1.500,00", "1500"):
            self.assertEqual({str(n.quantize(1)) for n in numbers(text)}, {"1500"}, text)
        self.assertEqual(dates("2 December 2026")[0], dates("2026-12-02")[0])
        self.assertEqual(unsupported_figures("2026-12-02", ["Berlin, December 2, 2026"]), [])
        self.assertEqual(unsupported_figures("3 months", ["tidigast tre månader"]), [])
        self.assertEqual(unsupported_figures("14,600", ["SEK 14,500"]), ["14600"])
        self.assertEqual(numbers("9.500 kr."), numbers("DKK 9,500"))
        self.assertNotEqual(numbers("1 EUR = 7.4740 DKK"), numbers("1 EUR = 74740 DKK"))
        self.assertEqual(unsupported_figures("9500, built after 1991", ["leje 9.500", "efter den 31. december 1991"]), [])
        self.assertEqual(unsupported_figures("(1) Rent. (2) 7 days", ["rent"]), ["7"])

    def test_calculator_only_does_arithmetic(self):
        self.assertEqual(calculate("48.50 * 11.228"), "544.56")
        self.assertEqual([calculate(e) for e in ("48.50 <= 45", "38 <= 45")], ["false", "true"])
        for bad in ("1 < 2 < 3", "1 != 2", "__import__('os')", "2 ** 9", "a + 1", "1 / 0", "1 +"):
            with self.assertRaises(ValueError):
                calculate(bad)

    def test_repealed_law_is_not_accepted_as_proof(self):
        old = Document("W1", "Lag (2012:978)", "web", [Block("W1-1", "en månad", "3 §")], repealed_on="2026-07-01")
        citation, problem = check_evidence({"source_id": "W1-1", "quote": "en månad"}, {"W1-1": (old, old.blocks[0])})
        self.assertIsNotNone(citation)
        self.assertIn("repealed", problem)
        self.assertEqual(web.repeal_date("Upphävd\n: \n2026-07-01"), "2026-07-01")
        self.assertIsNone(web.repeal_date("Upphävd: 2999-01-01"))


    def test_our_own_source_label_in_a_quote_is_ignored_but_other_text_is_not(self):
        rate = Document("W1", "Rates", "web", [Block("W1-1", "1 DKK = 1.47029 SEK", "SEKDKKPMI")])
        blocks = {"W1-1": (rate, rate.blocks[0])}
        for quote in ("[W1-1] (SEKDKKPMI) 1 DKK = 1.47029 SEK", "(SEKDKKPMI) 1 DKK = 1.47029 SEK"):
            citation, problem = check_evidence({"source_id": "W1-1", "quote": quote}, blocks)
            self.assertEqual((citation["quote"], problem), ("1 DKK = 1.47029 SEK", None))
        for quote in ("(SEKDKKPMI)", "(SEKNOKPMI) 1 DKK = 1.47029 SEK"):
            self.assertIsNone(check_evidence({"source_id": "W1-1", "quote": quote}, blocks)[0])


class AgentTests(unittest.TestCase):
    def test_supported_answer_is_verified_with_its_location(self):
        answer, _, _ = fill("fact", [submit(value="SEK 14,500 per month", evidence=[RENT])])
        self.assertEqual((answer["status"], answer["value"]), ("verified", "SEK 14,500 per month"))
        self.assertEqual(answer["citations"][0]["location"], "Page 1")

    def test_invented_quote_is_retried_once_then_withheld(self):
        bad = submit(value="SEK 14,500", evidence=[{"source_id": "D1-1", "quote": "rent is negotiable"}])
        answer, model, _ = fill("fact", [bad, bad])
        self.assertEqual((answer["status"], answer["value"]), ("unverified", ""))
        self.assertEqual(answer["suggestion"], "SEK 14,500")
        self.assertEqual(len(model.seen), 2)
        self.assertIn("failed verification", model.seen[1][-1]["content"])

    def test_agent_can_correct_itself(self):
        answer, _, _ = fill("fact", [submit(value="SEK 15,500", evidence=[RENT]),
                                     submit(value="SEK 14,500", evidence=[RENT])])
        self.assertEqual(answer["status"], "verified")

    def test_second_model_call_can_reject_a_real_quote(self):
        script = [submit(value="SEK 14,500", evidence=[RENT])] * 2
        answer, _, _ = fill("fact", script, reject=["S1"])
        self.assertEqual((answer["status"], answer["value"]), ("unverified", ""))

    def test_conflict_needs_proof_for_both_values(self):
        first = {"value": "14500", "evidence": [RENT]}
        second = {"value": "13900", "evidence": [{"source_id": "D2-1", "quote": "SEK 13,900"}]}
        answer, _, _ = fill("fact", [submit(status="conflict", value="", alternatives=[first, second])])
        self.assertEqual(answer["status"], "conflict")
        self.assertEqual([o["value"] for o in answer["alternatives"]], ["14500", "13900"])
        answer, _, _ = fill("fact", [submit(status="conflict", value="", alternatives=[first])] * 2)
        self.assertEqual(answer["status"], "unverified")

    def test_calculation_is_redone_in_code_from_proven_figures(self):
        answer, _, _ = fill("computed", [submit(value="29000", calculation="14500 * 2", evidence=[RENT])] * 2)
        self.assertIn("2", answer["problem"])  # the 2 has no evidence
        both = [RENT, {"source_id": "D2-1", "quote": "SEK 13,900"}]
        answer, _, _ = fill("computed", [submit(value="600", calculation="14500 - 13900", evidence=both)])
        self.assertEqual((answer["status"], answer["calculation"]), ("verified", "14500 - 13900 = 600.00"))
        answer, _, _ = fill("computed", [submit(value="700", calculation="14500 - 13900", evidence=both)] * 2)
        self.assertEqual(answer["status"], "unverified")
        answer, _, _ = fill("analysis", [submit(value="SEK 600 more", evidence=both,
                                                calculation="14500 - 13900 = 999; 14500 > 13900")])
        self.assertEqual(answer["calculation"], "14500 - 13900 = 600.00; 14500 > 13900 = true")
        self.assertEqual(answer["status"], "analysis")

    def dependent(self, *options, reject=(), tries=1):
        """Two sources disagree on the rent; the yearly rent is worked out from it."""
        rents = [{"value": "14500", "evidence": [RENT]},
                 {"value": "13900", "evidence": [{"source_id": "D2-1", "quote": "SEK 13,900"}]}]
        months = Document("D3", "note.txt", "file", [Block("D3-1", "We pay for 12 months.", "Line 1")])
        year = {"source_id": "D3-1", "quote": "12 months"}
        reply = call("submit_answers", {"answers": [
            {"slot_id": "S1", "status": "conflict", "value": "", "evidence": [], "alternatives": rents},
            {"slot_id": "S2", "status": "conflict", "value": "", "evidence": [], "depends_on": "S1", "alternatives": [
                {"value": value, "calculation": sum_, "evidence": [*rents[i % 2]["evidence"], year]}
                for i, (value, sum_) in enumerate(options)]}]})
        model = FakeModel({"t0:Rent": "fact", "t0:Year": "computed"}, [reply] * tries, reject)
        events = list(Run(model, word_template("Item", "Rent", "Year"), [CONTRACT, LISTING, months]).stream())
        return next(e["answers"] for e in events if e["type"] == "answers")[1]

    def test_a_blank_worked_out_from_a_disputed_one_has_an_answer_for_each_choice(self):
        good = ("174000", "14500 * 12"), ("166800", "13900 * 12")
        answer = self.dependent(*good)
        self.assertEqual((answer["status"], answer["depends_on"]), ("conflict", "S1"))
        self.assertEqual([(o["value"], o["calculation"], o["status"]) for o in answer["alternatives"]],
                         [("174000", "14500 * 12 = 174000.00", "verified"), ("166800", "13900 * 12 = 166800.00", "verified")])
        for options, reason in ((good[:1], "one alternative for each"), (good[::-1], "evidence|calculated with"),
                                ((good[0], ("166801", "13900 * 12")), "gives 166800")):
            answer = self.dependent(*options, tries=2)
            self.assertEqual((answer["status"], answer["alternatives"], answer["depends_on"]), ("unverified", [], ""))
            self.assertRegex(answer["problem"], reason)
        self.assertEqual(self.dependent(*good, reject=["S2/2"], tries=2)["status"], "unverified")

    def overlooked(self, script, rival, documents=(CONTRACT, LISTING)):
        """The agent reports the rent without saying that the listing gives another one."""
        model = FakeModel({"t0:Rent": "fact", "t0:Year": "computed"}, script, rivals=[rival])
        events = list(Run(model, word_template("Item", "Rent", "Year"), list(documents)).stream())
        return next(e["answers"] for e in events if e["type"] == "answers"), model

    def test_a_disagreement_the_agent_overlooked_is_sent_back_and_then_put_to_the_user(self):
        rival = {"slot_id": "S1", "same_thing": "the rent", "source_id": "D2-1", "quote": "SEK 13,900", "value": "13900"}
        months = Document("D3", "note.txt", "file", [Block("D3-1", "We pay for 12 months.", "Line 1")])
        year = {"source_id": "D3-1", "quote": "12 months"}
        silent = call("submit_answers", {"answers": [
            {"slot_id": "S1", "status": "filled", "value": "14500", "evidence": [RENT]},
            {"slot_id": "S2", "status": "filled", "value": "174000", "calculation": "14500 * 12", "evidence": [RENT, year]}]})
        listing = {"source_id": "D2-1", "quote": "SEK 13,900"}
        settled = call("submit_answers", {"answers": [
            {"slot_id": "S1", "status": "conflict", "value": "", "evidence": [], "alternatives": [
                {"value": "14500", "evidence": [RENT]}, {"value": "13900", "evidence": [listing]}]},
            {"slot_id": "S2", "status": "conflict", "value": "", "evidence": [], "depends_on": "S1", "alternatives": [
                {"value": "174000", "calculation": "14500 * 12", "evidence": [RENT, year]},
                {"value": "166800", "calculation": "13900 * 12", "evidence": [listing, year]}]}]})
        documents = (CONTRACT, LISTING, months)
        answers, model = self.overlooked([silent, settled], rival, documents)
        self.assertEqual([a["status"] for a in answers], ["conflict", "conflict"])
        self.assertIn("D2-1", model.seen[1][-1]["content"])
        # The agent repeats itself: the figure is still never shown as verified, nor what was worked out from it.
        answers, _ = self.overlooked([silent, silent], rival, documents)
        self.assertEqual([o["value"] for o in answers[0]["alternatives"]], ["14500", "13900"])
        self.assertEqual((answers[0]["status"], answers[1]["status"], answers[1]["value"]), ("conflict", "unverified", ""))
        self.assertNotIn("Submit", answers[1]["problem"])

    def test_only_a_single_amount_or_date_is_compared_between_files(self):
        for text in ("48.50", "SEK 14,500", "14 500 kr", "€45", "2026-12-02", "2 December 2026", "9.500 kr."):
            self.assertTrue(one_figure(text), text)
        for text in ("Testvej 9", "Testvej 9, 2. th., 5000 Odense C", "Clause 7: no access", "3 months", "1 to 3", "", "None",
                     "30 November to 3 December 2026", "The rent is DKK 4.200 per month."):
            self.assertFalse(one_figure(text), text)

    def test_a_reported_disagreement_must_be_real(self):
        plain = call("submit_answers", {"answers": [
            {"slot_id": "S1", "status": "filled", "value": "14500", "evidence": [RENT]},
            {"slot_id": "S2", "status": "missing", "value": "", "evidence": []}]})
        real = {"slot_id": "S1", "same_thing": "", "source_id": "listing.docx", "quote": "SEK 13,900", "value": "13900"}
        self.assertEqual(self.overlooked([plain] * 2, real)[0][0]["status"], "conflict")  # the file's name is enough
        both = call("submit_answers", {"answers": [{"slot_id": "S1", "status": "filled", "value": "14500", "evidence": [
            RENT, {"source_id": "D2-1", "quote": "Rent"}]}, {"slot_id": "S2", "status": "missing", "value": "", "evidence": []}]})
        self.assertEqual(self.overlooked([both] * 2, real)[0][0]["status"], "conflict")
        for wrong in ({"quote": "SEK 12,000"}, {"value": "12000"}, {"value": "14500"}, {"value": "2026-12-01"}, {"value": ""},
                      {"source_id": "D1-1", "quote": "SEK 14,500"}):
            answers, _ = self.overlooked([plain], real | wrong)
            self.assertEqual(answers[0]["status"], "verified", wrong)

    def test_retry_keeps_answers_that_already_passed(self):
        good = {"slot_id": "S1", "status": "filled", "value": "SEK 14,500", "evidence": [RENT]}
        bad = {"slot_id": "2", "status": "filled", "value": "SEK 99", "evidence": [RENT]}  # id without its S
        fixed = bad | {"value": "14500"}
        model = FakeModel({"t0:A": "fact", "t0:B": "fact"},
                          [call("submit_answers", {"answers": [good, bad]}), call("submit_answers", {"answers": [fixed]})])
        events = list(Run(model, word_template("Item", "A", "B"), [CONTRACT]).stream())
        answers = next(e["answers"] for e in events if e["type"] == "answers")
        self.assertEqual([(a["status"], a["value"]) for a in answers],
                         [("verified", "SEK 14,500"), ("verified", "14500")])
        self.assertNotIn("S1", model.seen[1][-1]["content"])

    def test_external_answers_come_from_the_files_or_the_web_and_flag_unofficial_pages(self):
        answer, _, _ = fill("external", [submit(value="SEK 14,500", evidence=[RENT])] * 2)
        self.assertEqual(answer["status"], "verified")  # the user's own file already had it
        for official, status in ((True, "verified"), (False, "unofficial")):
            page = Document("W1", "Law", "web", [Block("W1-1", "tidigast tre månader", "6 kap. 2 §")],
                            url="https://example.org", official=official)
            answer, _, _ = fill("external", [submit(value="Three months (6 kap. 2 §)", evidence=[
                {"source_id": "W1-1", "quote": "tidigast tre månader"}])], pages=[page])
            self.assertEqual(answer["status"], status)
        answer, _, _ = fill("external", [submit(value="SEK 14,500", evidence=[RENT, {"source_id": "W1-1", "quote": "tidigast tre månader"}])],
                            pages=[page])
        self.assertEqual(answer["status"], "verified")  # an extra page does not weaken what the file says

    def test_two_independent_websites_confirm_each_other_anywhere(self):
        def page(i, url, text="Boil the eggs for 7 minutes."):
            return Document(f"W{i}", f"Page {i}", "web", [Block(f"W{i}-1", text, "Web page")], url=url)

        def answer_from(*pages, value="7 minutes", kind="external", agree=True):
            evidence = [{"source_id": p.blocks[0].id, "quote": p.blocks[0].text} for p in pages]
            original = FakeModel.chat

            def chat(model, messages, tools, force=None):
                reply = original(model, messages, tools, force)
                if force == "submit_verdicts":
                    verdicts = json.loads(reply["tool_calls"][0]["function"]["arguments"])["verdicts"]
                    return call("submit_verdicts", {"verdicts": [v | {"each_website_supports": agree} for v in verdicts]})
                return reply
            with patch.object(FakeModel, "chat", chat):
                return fill(kind, [submit(value=value, evidence=evidence, calculation="7 * 1" if kind == "computed" else "")] * 2,
                            pages=pages)[0]["status"]
        one, two = page(1, "https://www.recipes.co.uk/a"), page(2, "https://cocina.example.mx/b")
        self.assertEqual(answer_from(one), "unofficial")
        self.assertEqual(answer_from(one, two), "verified")
        self.assertEqual(answer_from(one, two, agree=False), "unofficial")  # the second model call is not convinced
        self.assertEqual(answer_from(one, page(2, "https://m.recipes.co.uk/b")), "unofficial")  # one website, two pages
        self.assertEqual(answer_from(one, page(2, "https://other.org/b", "Eggs are cooked in water.")), "unofficial")
        copied = "Boil the eggs for 7 minutes. " * 5
        self.assertEqual(answer_from(page(1, "https://a.org/a", copied), page(2, "https://b.org/b", copied)), "unofficial")
        self.assertEqual(answer_from(one, value="7", kind="computed"), "unofficial")

    def test_public_bodies_of_any_country_are_official_and_lookalikes_are_not(self):
        for url in ("https://www.legislation.gov.uk/x", "https://www.irs.gov/", "https://www.nta.go.jp/", "https://www.sat.gob.mx/",
                    "https://www.legifrance.gouv.fr/", "https://www.india.gov.in/", "https://www.who.int/", "https://laws.justice.gc.ca/",
                    "https://www.gesetze-im-internet.de/bgb/", "https://www.borger.dk/"):
            self.assertTrue(web.is_official(url), url)
        for url in ("https://go.it/", "https://gov.example.com/", "https://irs.gov.example.com/", "https://mygov.uk.com/",
                    "https://fakeborger.dk/", "https://gob.io/", "https://recipes.com/"):
            self.assertFalse(web.is_official(url), url)
        self.assertEqual([web.site(u) for u in ("https://a.b.example.com/x", "https://shop.example.co.uk", "https://example.de")],
                         ["example.com", "example.co.uk", "example.de"])

    def test_the_agent_cannot_make_up_addresses_that_could_carry_private_details(self):
        run = Run(FakeModel({"t0:Answer": "external"}, []), word_template("Item", "Answer"), [CONTRACT])
        run.found_urls.add("https://shop.example/hours?id=1")
        page = Document("W1", "Hours", "web", [Block("W1-1", "Open 9 to 5", "Web page")], url="https://shop.example/hours")
        with patch("docfill.agent.web.open_page", return_value=page) as opened:
            for url in ("https://evil.example/karin", "https://www.legislation.gov.uk/x?q=karin"):
                self.assertIn("Refused", run._open_page(url, "", ""))
            opened.assert_not_called()
            self.assertIn("Open 9 to 5", run._open_page("https://shop.example/hours?id=1", "hours", ""))
            run._open_page("https://www.legislation.gov.uk/ukpga/1988/50/section/21", "", "")
        self.assertEqual(opened.call_count, 2)

    def test_quotes_dates_and_amounts_work_in_other_languages(self):
        self.assertTrue(quote_in("每月租金5000元", Block("D1-1", "合同约定每月租金5000元，押金两个月。", "Page 1")))
        self.assertTrue(quote_in("東京", Block("D1-1", "私は東京に住んでいます", "Page 1")))
        for text in ("2026年3月5日", "5. März 2026", "5 de marzo de 2026", "5 mars 2026", "5 marca 2026", "5 maart 2026"):
            self.assertEqual(dates(text)[0], {"2026-03-05"}, text)
        self.assertEqual(numbers("₹1,50,000"), numbers("150000"))
        self.assertEqual(numbers("Rp 150.000"), numbers("150000"))
        self.assertEqual(unsupported_figures("11:00-14:30", ["Open 11:00 am - 2:30 pm"]), [])
        self.assertEqual(unsupported_figures("15:30", ["Open 11:00 am - 2:30 pm"]), ["15"])

    def test_web_search_opens_pages_and_blocks_private_questions(self):
        mail = parse_document("D3", "landlord-emails.eml", load("rental-contract", "landlord-emails.eml"))
        page = Document("W1", "Law", "web", [Block("W1-1", "tre månader", "2 §")], url="https://riksdagen.se/x", official=True)
        script = [call("search_web", {"question": "Karin Exempelsson rental law", "find": "lag"}),
                  call("search_web", {"question": "notice period private rental Sweden", "find": "månader"}),
                  submit(value="Three months", evidence=[{"source_id": "W1-1", "quote": "tre månader"}])]
        with patch("docfill.agent.web.open_page", return_value=page) as opened, \
                patch.object(FakeModel, "web_search", autospec=True, side_effect=lambda s, q: s.questions.append(q) or
                             {"answer": "", "urls": ["https://blog.example/a", "https://riksdagen.se/x"]}):
            answer, model, _ = fill("external", script, documents=(CONTRACT, mail))
        self.assertEqual(answer["status"], "verified")
        self.assertEqual(len(model.questions), 1)
        self.assertEqual(opened.call_args_list[0].args[1], "https://riksdagen.se/x")  # official pages first

    def test_a_model_that_never_submits_is_stopped_without_crashing(self):
        script = [call("search_web", {"question": f"question {i}", "find": "x"}) for i in range(40)]
        offered = []
        original = FakeModel.chat

        def chat(model, messages, tools, force=None):
            offered.append([t["function"]["name"] for t in tools])
            return original(model, messages, tools, None if force == "submit_answers" else force)
        with patch.object(FakeModel, "chat", chat):
            answer, model, events = fill("external", script)
        self.assertEqual((answer["status"], answer["value"]), ("unverified", ""))
        self.assertEqual(len(model.questions), 4)
        self.assertLessEqual(len(model.seen), 15)
        self.assertEqual(offered[-1], ["submit_answers"])
        self.assertFalse([e for e in events if e["type"] == "failed"])

    def test_plan_matches_columns_however_the_model_names_them(self):
        for names in (("C1", "C2"), ("C1: Law", "C2 (title: Rate)"), ("Law", " rate"), ("t0:Law", "t0:Rate")):
            run = Run(FakeModel({names[0]: "external", names[1]: "computed"}, []),
                      word_template("Item", "Law", "Rate"), [CONTRACT])
            run.make_plan()
            self.assertEqual([c["kind"] for c in run.plan["columns"].values()], ["external", "computed"], names)
            self.assertEqual(run.unclassified, set())

    def test_columns_the_plan_missed_are_asked_again_and_keep_every_tool(self):
        model = FakeModel({"something else": "external"}, [])
        with patch.object(model, "chat", wraps=model.chat) as chat:
            run = Run(model, word_template("Item", "Law"), [CONTRACT])
            run.make_plan()
        self.assertEqual(chat.call_count, 2)
        self.assertIn("C1", chat.call_args.args[0][-1]["content"])
        offered = run._offered({"steps": 0, "searches": 0, "asked": []}, run.template.slots)
        self.assertIn("search_web", [t["function"]["name"] for t in offered])

    def test_plain_facts_never_go_online_and_repeated_calls_are_refused(self):
        again = call("search_files", {"query": "rent"})
        answer, model, _ = fill("fact", [call("search_web", {"question": "rent law", "find": "x"}), again, again,
                                         submit(value="SEK 14,500", evidence=[RENT])])
        self.assertEqual((answer["status"], model.questions), ("verified", []))
        self.assertIn("already made", model.seen[-1][-1]["content"])

    def test_missing_answer_and_model_failure_are_reported(self):
        answer, _, _ = fill("fact", [submit(status="missing", value="", note="Not in the files")])
        self.assertEqual(answer["status"], "missing")
        with patch.object(Run, "fill_group", side_effect=ModelError("busy")):
            _, _, events = fill("fact", [])
        self.assertEqual([e["message"] for e in events if e["type"] == "failed"], ["busy"])


def statute(doc_id, name, *blocks, **extra):
    return Document(doc_id, name, "web", [Block(f"{doc_id}-{i}", text, place) for i, (place, text) in enumerate(blocks, 1)],
                    url="https://riksdagen.se/" + doc_id, **({"official": True} | extra))


OWNER = Document("D1", "contract.pdf", "file", [
    Block("D1-1", "The landlord is a private individual.", "Page 1"), Block("D1-2", "Signed on 20 November 2025.", "Page 1")])


def new_law():
    return statute("W1", "New law (2026:772)", ("1 kap. 1 §", "Denna lag gäller när en fysisk person hyr ut."),
                   ("4 kap. 7 §", "I fråga om tillträde tillämpas 12 kap. 26 § jordabalken."),
                   ("Övergångsbestämmelser", "Denna lag träder i kraft den 1 juli 2026."))


def old_law():
    return statute("W2", "Old law (2012:978)", ("1 §", "Denna lag gäller hyresavtal utanför näringsverksamhet."),
                   repealed_on="2026-07-01")


def code_book():
    return statute("W3", "Jordabalk (1970:994)", ("12 kap. 26 §", "Hyresvärden har på begäran rätt till nödvändig tillsyn."),
                   ("12 kap. 54 §", "Villkor kan ändras efter meddelande."))


SIGNED = {"agreement_date": "2025-11-20", "agreement_date_evidence": {"source_id": "D1-2", "quote": "20 November 2025"}}


def choice(source, quote, **extra):
    return {"source_id": source, "reason": "The landlord is a private person.", "evidence": [
        {"source_id": source, "quote": quote}, {"source_id": "D1-1", "quote": "a private individual"}]} | extra


NEW, OLD = choice("W1-1", "gäller när en fysisk person hyr ut"), choice("W2-1", "gäller hyresavtal utanför näringsverksamhet")


class TracingTests(unittest.TestCase):
    class Recorder:
        """Stands in for Langfuse and its steps, and keeps everything it is given."""

        def __init__(self, log, broken=False):
            self.log, self.broken = log, broken

        def start_observation(self, **details):
            if self.broken:
                raise RuntimeError("offline")
            self.log.append(details)
            return type(self)(self.log)

        def update(self, **details):
            self.log.append(details)

        def end(self):
            self.log.append({"end": True})

    def run_traced(self, log, broken=False):
        script = [call("search_files", {"query": "secret question"}), submit(value="SEK 14,500", evidence=[RENT])]
        model = FakeModel({"t0:Answer": "fact"}, script)
        with patch("docfill.tracing.client", return_value=self.Recorder(log, broken)):
            trace = tracing.start("fill a form", files=2)
            events = list(Run(model, word_template("Item", "Answer"), [CONTRACT, LISTING], trace=trace).stream())
            trace.end()
        return next(e["answers"] for e in events if e["type"] == "answers")[0]

    def test_steps_are_recorded_without_any_text_from_the_user(self):
        log = []
        self.assertEqual(self.run_traced(log)["status"], "verified")
        names = [entry["name"] for entry in log if "name" in entry]
        self.assertEqual(names, ["fill a form", "plan", "part 1", "search_files"])
        self.assertEqual(sum("end" in entry for entry in log), len(names))
        self.assertIn({"metadata": {"verified": 1}}, log)
        for private in ("14,500", "Rent", "contract", "listing", "secret", "input", "output"):
            self.assertNotIn(private, json.dumps(log))

    def test_failures_record_only_their_type_and_never_stop_a_run(self):
        log = []
        with self.assertRaises(ValueError), tracing.step("x", parent=tracing.Step(self.Recorder(log))):
            raise ValueError("rent is 14,500")
        self.assertIn({"level": "ERROR", "status_message": "ValueError"}, log)
        self.assertNotIn("14,500", json.dumps(log))
        self.assertEqual(self.run_traced([], broken=True)["status"], "verified")

    def test_cached_tokens_are_counted_apart(self):
        self.assertEqual(token_counts({"usage": {"prompt_tokens": 100, "prompt_cache_hit_tokens": 60, "completion_tokens": 5}}),
                         {"input": 40, "input_cached_tokens": 60, "output": 5})


class LawTests(unittest.TestCase):
    def check(self, *laws, **extra):
        blocks = {b.id: (d, b) for d in (OWNER, new_law(), old_law(), code_book()) for b in d.blocks}
        accepted, problem = check_choice(blocks, {"laws": list(laws)} | extra)
        return [law["document"].id for law in accepted], problem

    def test_the_signing_date_decides_between_the_old_and_the_new_law(self):
        self.assertEqual(self.check(NEW), (["W1"], ""))
        self.assertIn("repealed", self.check(OLD)[1])
        self.assertEqual(self.check(OLD, **SIGNED), (["W2"], ""))
        self.assertIn("only in force from 2026-07-01", self.check(NEW, **SIGNED)[1])
        self.assertIn("no proof", self.check(OLD, agreement_date="2024-01-01")[1])

    def test_a_choice_needs_scope_facts_and_an_official_source(self):
        self.assertIn("facts", self.check(NEW | {"evidence": NEW["evidence"][:1]})[1])
        self.assertIn("covers", self.check(NEW | {"evidence": NEW["evidence"][1:]})[1])
        self.assertIn("not a law you opened", self.check(choice("D1-1", "x"))[1])
        self.assertEqual(self.check(), ([], "No law was given."))
        blog = statute("W1", "Blog", ("Web page", "Denna lag gäller när en fysisk person hyr ut."), official=False)
        blocks = {b.id: (d, b) for d in (OWNER, blog) for b in d.blocks}
        self.assertIn("not a known official source", check_choice(blocks, {"laws": [NEW]})[1])
        self.assertEqual(check_choice(blocks, {"laws": [NEW]}, unofficial_ok=True)[1], "")  # shown, but never as verified

    def test_sections_on_separate_pages_belong_to_one_law_but_neighbouring_laws_do_not(self):
        def law(path, host="www.example.org"):
            return Document("W1", "Law", "web", [], url=f"https://{host}{path}")
        for a, b, same in (("/bgb/__535.html", "/bgb/__551.html", True), ("/ukpga/1988/50/section/21", "/ukpga/1988/50/section/8", True),
                           ("/ukpga/1988/50", "/ukpga/1988/50/section/21", True), ("/ukpga/1988/50", "/ukpga/1988/52", False),
                           ("/eli/lta/2022/341", "/eli/lta/2022/99", False), ("/bgb/__535.html", "/stgb/__1.html", False)):
            self.assertEqual(_same_law(law(a), law(b)), same, (a, b))
        self.assertFalse(_same_law(law("/bgb/__1.html"), law("/bgb/__2.html", "other.org")))
        self.assertEqual([b.location for b in self.sections("§ 535 Inhalt", "Section 21 Recovery", "Article 5 Droit", "第五条 租赁")],
                         ["§ 535", "Section 21", "Article 5", "第五条"])

    def sections(self, *lines):
        page = Document("W1", "Law", "web")
        web._add_text(page, "\n\n".join(line + " and what it says about this, in a full sentence." for line in lines))
        return page.blocks

    def test_another_law_needs_a_reference_and_exact_sections(self):
        referral = [{"source_id": "W1-2", "quote": "tillämpas 12 kap. 26 § jordabalken"}]
        other = {"source_id": "W3-1", "reason": "r", "sections": ["12 kap. 26 §"], "evidence": referral}
        self.assertEqual(self.check(NEW, other), (["W1", "W3"], ""))
        self.assertIn("refers to it", self.check(NEW, other | {"evidence": []})[1])
        self.assertIn("exact sections", self.check(NEW, other | {"sections": []})[1])
        self.assertIn("exact sections", self.check(NEW, other | {"sections": ["12 kap. 2 §"]})[1])
        self.assertEqual(self.check(NEW, NEW), (["W1"], ""))  # the same law listed twice is one law

    def fill_law(self, script, reject=()):
        model = FakeModel({"t0:Answer": "law"}, [call("open_law", {"number": "2026:772", "find": ""}), *script], reject)
        laws = {"2026:772": new_law, "1970:994": code_book}

        def opened(doc_id, number):
            law = laws[number]()
            law.id = doc_id
            for i, block in enumerate(law.blocks, 1):
                block.id = f"{doc_id}-{i}"
            return law
        with patch("docfill.agent.web.open_law", side_effect=opened):
            events = list(Run(model, word_template("Item", "Answer"), [OWNER]).stream())
        chosen = next(e for e in events if e["type"] == "law")
        return next(e["answers"][0] for e in events if e["type"] == "answers"), chosen, model

    def test_rows_use_only_the_chosen_law_and_the_sections_it_refers_to(self):
        def cite(source, quote):
            return submit(value="On request", evidence=[{"source_id": source, "quote": quote}])
        choose = call("submit_law", {"laws": [NEW]})
        answer, chosen, model = self.fill_law([choose, cite("W2-1", "på begäran rätt")])
        self.assertEqual(answer["status"], "verified")
        self.assertEqual([law["sections"] for law in chosen["laws"]], [[], ["12 kap. 26 §"]])
        self.assertIn("nödvändig tillsyn", model.seen[-1][1]["content"])
        self.assertNotIn("Villkor kan ändras", model.seen[-1][1]["content"])
        wrong = cite("W2-2", "Villkor kan ändras")  # a real quote, from a section that does not apply
        answer, _, _ = self.fill_law([choose, wrong, wrong])
        self.assertEqual((answer["status"], answer["value"]), ("unverified", ""))
        self.assertIn("not chosen", answer["problem"])

    def test_without_a_proven_law_an_answer_is_shown_only_as_something_to_check(self):
        choose = [call("submit_law", {"laws": [NEW]})] * 4
        answer, chosen, _ = self.fill_law(choose + [submit(status="missing", value="")], reject=["L1"])
        self.assertEqual((answer["status"], answer["value"], chosen["laws"]), ("missing", "", []))
        self.assertIn("not proven", chosen["problem"])
        cite = submit(value="Private landlords", evidence=[{"source_id": "W1-1", "quote": "Denna lag gäller när en fysisk person hyr ut"}])
        answer, _, _ = self.fill_law(choose + [cite], reject=["L1"])
        self.assertEqual(answer["status"], "unofficial")  # real official words, but perhaps from the wrong law
        blog = Document("W1", "Blog", "web", [Block("W1-1", "Two months at most", "Web page")], url="https://blog.example/a")
        with patch("docfill.agent.law.establish", return_value=(None, "Unknown country")):
            answer, _, _ = fill("law", [submit(value="Two months", evidence=[{"source_id": "W1-1", "quote": "Two months at most"}])] * 2,
                                pages=[blog])
        self.assertEqual((answer["status"], answer["value"]), ("unverified", ""))  # one blog is no proof of a law

    def test_a_danish_law_also_covers_older_agreements_when_it_says_when_it_starts(self):
        law = statute("W1", "Lejeloven (LOV nr 341 af 22/03/2022)", ("§ 1, stk. 1", "§ 1. Loven gælder for leje."),
                      ("§ 207, stk. 1", "§ 207. Loven træder i kraft den 1. juli 2022."))
        law.url = "https://www.retsinformation.dk/eli/lta/2022/341"
        blocks = {b.id: (d, b) for d in (OWNER, law) for b in d.blocks}
        signed = {"agreement_date": "2020-11-20", "agreement_date_evidence": {"source_id": "D1-2", "quote": "20 November 2020"}}
        blocks["D1-2"][1].text, before = "Signed on 20 November 2020.", blocks["D1-2"][1].text
        self.addCleanup(setattr, OWNER.blocks[1], "text", before)
        scope = choice("W1-1", "Loven gælder for leje")
        self.assertIn("when this law takes effect", check_choice(blocks, {"laws": [scope]} | signed)[1])
        scope["evidence"].append({"source_id": "W1-2", "quote": "Loven træder i kraft den 1. juli 2022"})
        self.assertEqual(check_choice(blocks, {"laws": [scope]} | signed)[1], "")
        law.repealed_on = "2025-01-01"  # a replaced Danish law is never used
        self.assertIn("repealed", check_choice(blocks, {"laws": [scope]} | signed)[1])

    def test_a_danish_law_is_shown_with_its_later_changes(self):
        def lines(text):
            return f"<Exitus><Linea><Char>{text}</Char></Linea></Exitus>"
        act = f"""<Dokument><Meta><DocumentType>LOV</DocumentType><DocumentTitle>Lov om leje</DocumentTitle><DiesSigni>2022-03-22
            </DiesSigni><Status>Valid</Status><PopularTitle>Lejeloven</PopularTitle><Ref_Accn>A20230001230</Ref_Accn></Meta>
            <DokumentIndhold><Kapitel><Explicatus>Kapitel 1</Explicatus><Rubrica><Linea><Char>Leje</Char></Linea></Rubrica>
            <ParagrafGruppe><Rubrica><Linea><Char>Depositum</Char></Linea></Rubrica>
            <Paragraf><Explicatus>§ 59.</Explicatus><Stk>{lines("Højst 3 måneders leje.")}</Stk>
            <Stk><Explicatus>Stk. 2.</Explicatus>{lines("Undtagelse.")}</Stk></Paragraf></ParagrafGruppe>
            <Paragraf><Explicatus>§ 60.</Explicatus><Stk>{lines("Regulering.")}</Stk></Paragraf></Kapitel></DokumentIndhold></Dokument>"""
        change = f"""<Dokument><Meta><DocumentTitle>Ændring</DocumentTitle></Meta><DokumentIndhold>
            <AendringCentreretParagraf><Explicatus>§ 1</Explicatus>{lines("I lov nr. 99 af 1. maj 2020 om andet ændres:")}
            <AendringsNummer><Aendring><AendringDefinition>{lines("I § 59 udgår alt.")}</AendringDefinition></Aendring></AendringsNummer>
            </AendringCentreretParagraf>
            <AendringCentreretParagraf><Explicatus>§ 2</Explicatus>{lines("I lov nr. 341 af 22. marts 2022 om leje ændres:")}
            <AendringsNummer><Aendring><AendringDefinition>{lines("I § 59, stk. 1, ændres »3«, jf. § 60: til »2«.")}</AendringDefinition>
            </Aendring></AendringsNummer></AendringCentreretParagraf>
            <IkraftCentreretParagraf><Stk>{lines("Loven træder i kraft den 1. juli 2023.")}</Stk>
            <Stk>{lines("§§ 2-4 træder i kraft den 1. januar 2027.")}</Stk></IkraftCentreretParagraf></DokumentIndhold></Dokument>"""
        pages = {"2022/341": act.encode(), "2023/12": change.encode()}
        with patch.object(denmark, "_act", side_effect=lambda number, day: pages[number]):
            law = web.open_law("W1", "lov nr. 341 af 22. marts 2022")
        self.assertEqual((law.name, law.official, law.repealed_on), ("Lejeloven (LOV nr 341 af 22/03/2022)", True, None))
        self.assertEqual([(b.location, b.text) for b in law.blocks], [
            ("§ 59", "Kapitel 1 Leje. Depositum"), ("§ 59, stk. 1", "§ 59. Højst 3 måneders leje."),
            ("§ 59, stk. 2", "Stk. 2. Undtagelse."),
            ("§ 59, changed by law 12/2023 from 2027-01-01", "I § 59, stk. 1, ændres »3«, jf. § 60: til »2«."),
            ("§ 60", "§ 60. Regulering.")])
        found = Governing([{"document": law, "sections": [], "reason": "", "citations": []}])
        with patch("docfill.law.FULL_TEXT", 10):
            found = Governing(found.laws)
        self.assertEqual(found.contents(), "§ 59: Kapitel 1 Leje. Depositum")
        self.assertEqual([b.id for b in found.search("undtagelse")[0][1]], ["W1-1", "W1-2", "W1-3", "W1-4"])  # whole section
        self.assertEqual(denmark.act_number("https://www.retsinformation.dk/eli/lta/2022/341"), "2022/341")
        with self.assertRaises(web.FetchError):
            web.open_law("W1", "lejeloven")

    def test_law_pages_are_read_once_and_labelled_by_section(self):
        document = Document("W1", "Law", "web")
        scope = "1 § " + "Denna lag gäller hyresavtal för bostad. " * 3
        costs = "I kostnader tillämpas 12 kap.\n6 § rättegångsbalken."
        web._add_text(document, "\n\n".join(["Innehåll:", "Övergångsbestämmelser", scope, costs, "Övergångsbestämmelser",
                                             "1. Denna lag träder i kraft den 1 juli 2026.", scope]))
        places = [(b.location, b.text[:12]) for b in document.blocks]
        self.assertEqual(places[2:], [("1 §", "1 § Denna la"), ("1 §", "I kostnader "),
                                      ("Övergångsbestämmelser", "Övergångsbes"), ("Övergångsbestämmelser", "1. Denna lag")])


class FileTests(unittest.TestCase):
    def test_word_export_fills_cells_and_placeholders_and_keeps_formatting(self):
        doc = Docx()
        paragraph = doc.add_paragraph("Landlord: ")
        paragraph.add_run("[Na").bold = True
        paragraph.add_run("me] and [Date]")
        doc.add_paragraph("Signed: ____")
        data = io.BytesIO()
        doc.save(data)
        template = parse_template("a.docx", data.getvalue())
        self.assertEqual([s.label for s in template.slots], ["Name", "Date", "Signed"])
        filled = Docx(io.BytesIO(export_template("a.docx", data.getvalue(), {"S1": "Karin", "S3": "Yes"})))
        self.assertEqual([p.text for p in filled.paragraphs], ["Landlord: Karin and [Date]", "Signed: Yes"])
        self.assertTrue(filled.paragraphs[0].runs[1].bold)

    def test_excel_export_keeps_formulas_and_never_writes_new_ones(self):
        data = load("trip-spending", "trip-spending.xlsx")
        template = parse_template("trip-spending.xlsx", data)
        ids = {s.ref: s.id for s in template.slots}
        output = export_template("trip-spending.xlsx", data, {
            ids["x:0:B3"]: "=HYPERLINK(1)", ids["x:0:A9"]: "2026-12-01", ids["x:0:F9"]: "670.64"})
        sheet = load_workbook(io.BytesIO(output)).active
        self.assertEqual((sheet["B3"].value, sheet["B3"].data_type), ("=HYPERLINK(1)", "s"))
        self.assertEqual(sheet["A9"].value.date().isoformat(), "2026-12-01")
        self.assertEqual((sheet["F9"].value, sheet["F15"].value), (670.64, "=SUM(F9:F14)"))

    def test_unusable_files_explain_what_to_do(self):
        for name, data, message in (("a.gif", b"x", "use a photo"), ("a.exe", b"x", "use a photo"),
                                    ("a.docx", b"not a zip", "not a valid"), ("a.txt", b"", "empty")):
            with self.assertRaisesRegex(DocumentError, message):
                parse_document("D1", name, data)
        book = io.BytesIO()
        Workbook().save(book)
        with self.assertRaisesRegex(DocumentError, "No blanks"):
            parse_template("a.xlsx", book.getvalue())

    def test_search_combines_meaning_and_keywords_and_survives_embedding_failure(self):
        documents = [CONTRACT, LISTING]
        vectors = lambda texts: [[1.0, 0.0] if "listing" in t or t == "price" else [0.0, 1.0] for t in texts]
        self.assertEqual(HybridIndex(documents, vectors).search("price")[0][0].id, "D2")

        def broken(_):
            raise RuntimeError("offline")
        self.assertEqual(HybridIndex(documents, broken).search("14,500")[0][0].id, "D1")

    def test_private_addresses_are_refused(self):
        for url in ("http://127.0.0.1/", "http://169.254.169.254/", "file:///etc/passwd", "http://[::1]/"):
            with self.assertRaises(web.FetchError):
                web.assert_public(url)


class RateTests(unittest.TestCase):
    ROWS = [{"date": "2026-12-01", "value": 11.196}, {"date": "2026-12-04", "value": 11.2}]

    def setUp(self):
        web._rates.clear()
        self.addCleanup(web._rates.clear)

    def reply(self, status, **options):
        return httpx.Response(status, request=httpx.Request("GET", "https://api.riksbank.se"), **options)

    def test_danish_rates_come_from_the_european_central_bank(self):
        data = io.BytesIO()
        with zipfile.ZipFile(data, "w") as archive:
            archive.writestr("eurofxref-hist.csv", "Date,USD,JPY,DKK,SEK,RUB,\n2026-12-02,1.1,185,7.4734,11.2,N/A,\n"
                                                   "2026-12-01,1.1,186.5,7.4737,11.196,N/A,\n2025-12-31,1.1,180,7.46,11,N/A,\n")
        with patch("docfill.web.httpx.get", return_value=self.reply(200, content=data.getvalue())):
            rate = web.exchange_rate("W1", "EUR", "DKK", "2026-12-01")
            self.assertEqual(rate.blocks[0].text, "1 EUR = 7.4737 DKK on 2026-12-01")
            self.assertTrue(web.is_rate(rate.url) and web.is_official(rate.url))
            self.assertIn("1 SEK = 0.6675 DKK", web.exchange_rate("W2", "SEK", "DKK", "2026-12-01").blocks[0].text)
            self.assertIn("1 JPY = 0.040073 DKK", web.exchange_rate("W3", "JPY", "DKK", "2026-12-01").blocks[0].text)
            with self.assertRaisesRegex(web.FetchError, "last rate before it is from 2026-12-02"):
                web.exchange_rate("W4", "EUR", "DKK", "2026-12-05")
            for currency in ("RUB", "XXX"):
                with self.assertRaisesRegex(web.FetchError, "has no"):
                    web.exchange_rate("W5", currency, "DKK", "2026-12-01")
            for home, text in (("EUR", "1 USD = 0.9091 EUR"), ("JPY", "1 USD = 169.5455 JPY")):  # any pair, not only kroner
                self.assertIn(text, web.exchange_rate("W6", "USD", home, "2026-12-01").blocks[0].text)
            with self.assertRaisesRegex(web.FetchError, "Search the web"):
                web.exchange_rate("W7", "EUR", "VND", "2026-12-01")
            with self.assertRaisesRegex(web.FetchError, "three-letter"):
                web.exchange_rate("W8", "EUR", "EUR", "2026-12-01")

    def test_one_request_serves_every_date_and_a_busy_service_is_retried(self):
        replies = [self.reply(429, headers={"retry-after": "7"}), self.reply(200, json=self.ROWS)]
        with patch("docfill.web.httpx.get", side_effect=replies) as get, patch("docfill.web.time.sleep") as sleep:
            self.assertEqual(web.exchange_rate("W1", "EUR", "SEK", "2026-12-01").blocks[0].text, "1 EUR = 11.1960 SEK on 2026-12-01")
            self.assertIn("11.2000 SEK", web.exchange_rate("W2", "eur", "SEK", "2026-12-04").blocks[0].text)
            with self.assertRaisesRegex(web.FetchError, "weekend.*2026-12-04"):
                web.exchange_rate("W3", "EUR", "SEK", "2026-12-05")
        self.assertEqual(get.call_count, 2)
        sleep.assert_called_once_with(8)

    def test_a_busy_service_is_not_reported_as_a_missing_rate(self):
        with patch("docfill.web.httpx.get", return_value=self.reply(429)), patch("docfill.web.time.sleep"):
            with self.assertRaisesRegex(web.FetchError, "could not be looked up"):
                web.exchange_rate("W1", "EUR", "SEK", "2026-12-01")
        self.assertEqual(web._rates, {})


class PhotoTests(unittest.TestCase):
    def test_tilted_receipt_keeps_each_price_with_its_item_and_place(self):
        photo = parse_document("D1", "dinner-receipt.jpg", load("trip-spending", "dinner-receipt.jpg"))
        texts = [b.text for b in photo.blocks]
        for line in ("02.12.2026 19:42", "1 Mineralwasser 6,50", "SUMME EUR 48,50", "Vielen Dank für Ihren Besuch"):
            self.assertIn(line, texts)
        total = photo.blocks[texts.index("SUMME EUR 48,50")]
        self.assertEqual(total.box[-2:], [1200, 1600])
        self.assertLess(total.box[0], 300)  # from the label on the left
        self.assertGreater(total.box[2], 850)  # to the price on the right
        self.assertFalse(total.unclear)

    def test_scanned_pdf_and_screenshot_are_read(self):
        scan = parse_document("D1", "scan.pdf", load("trip-spending", "hotel-invoice-scan.pdf"))
        self.assertIn(("Page 1, line 8", "Total including VAT: EUR 258,00"), [(b.location, b.text) for b in scan.blocks])
        bank = parse_document("D1", "bank.png", load("trip-spending", "bank-app.png"))
        self.assertIn("Restaurant Muster Berlin -84,50 EUR", [b.text for b in bank.blocks])

    def test_phone_photos_are_turned_upright_or_explained(self):
        upright = Image.open(io.BytesIO(load("trip-spending", "bank-app.png"))).convert("RGB")
        turned = upright.rotate(90, expand=True)

        def saved(kind, **options):
            data = io.BytesIO()
            turned.save(data, kind, **options)
            return data.getvalue()
        exif = Image.Exif()
        exif[0x0112] = 6  # the phone's note: turn this a quarter to the right
        self.assertIn("Prøvebanken", [b.text for b in parse_document("D1", "a.jpg", saved("JPEG", exif=exif)).blocks])
        with self.assertRaisesRegex(DocumentError, "lies on its side"):
            parse_document("D1", "a.jpg", saved("JPEG"))

    def test_bad_and_empty_pictures_explain_what_to_do(self):
        blank = io.BytesIO()
        Image.new("RGB", (400, 400), "white").save(blank, "PNG")
        with self.assertRaisesRegex(DocumentError, "better light"):
            parse_document("D1", "a.png", blank.getvalue())
        with self.assertRaisesRegex(DocumentError, "could not be read"):
            parse_document("D1", "a.jpg", b"not a picture")

    def test_an_answer_from_an_unclear_line_is_never_marked_verified(self):
        photo = Document("D1", "a.jpg", "file", [Block("D1-1", "TOTAL 14,500", "Line 1", [0] * 10, unclear=True)])
        answer, model, _ = fill("fact", [submit(value="14500", evidence=[{"source_id": "D1-1", "quote": "14,500"}])],
                                documents=(photo,))
        self.assertEqual((answer["status"], answer["value"], answer["suggestion"]), ("unverified", "", "14500"))
        self.assertIn("hard to read", answer["problem"])
        self.assertEqual(len(model.seen), 1)  # asking again cannot make the photo clearer


class ApiTests(unittest.TestCase):
    def setUp(self):
        api._runs.clear()
        self.addCleanup(api._runs.clear)

    def test_paid_runs_are_limited_per_visitor_and_per_day(self):
        with TestClient(app) as client, patch("docfill.api.DeepSeek"), patch("docfill.api.Run") as run, \
                patch("docfill.api.RUNS_PER_VISITOR", 1), patch("docfill.api.RUNS_PER_DAY", 2):
            run.return_value.stream.return_value = []

            def start(visitor):
                return client.post("/fill/run", data={"sample_id": "rental-contract"}, headers={"X-Forwarded-For": visitor})
            self.assertEqual([start(v).status_code for v in ("1.1.1.1", "1.1.1.1", "2.2.2.2")], [200, 429, 200])
            self.assertIn("limit for today", start("3.3.3.3").json()["detail"])

    def test_guest_can_run_an_example_and_export_it(self):
        model = FakeModel({}, [])
        with TestClient(app) as client, patch("docfill.api.DeepSeek", return_value=model), \
                patch("docfill.api.embed_texts", side_effect=RuntimeError), patch("main.authenticate") as auth, \
                patch.object(Run, "fill_group", side_effect=lambda slots: [{"slot_id": s.id} for s in slots]):
            self.assertEqual(len(client.get("/fill/samples").json()), 2)
            response = client.post("/fill/run", data={"sample_id": "rental-contract"})
            events = [json.loads(line) for line in response.text.splitlines()]
            exported = client.post("/fill/export", data={"sample_id": "rental-contract",
                                                         "answers": json.dumps({"S2": "Karin Eksempelsen"})})
            auth.assert_not_called()
            self.assertEqual(client.get("/fill/samples/rental-contract/..%2Fsamples.json").status_code, 404)
        self.assertEqual(events[-1]["type"], "done")
        self.assertEqual(sum(len(e["answers"]) for e in events if e["type"] == "answers"), 43)
        self.assertIn("Landlord: Karin Eksempelsen", [p.text for p in Docx(io.BytesIO(exported.content)).paragraphs])

    def test_every_sample_file_can_be_previewed(self):
        with TestClient(app) as client:
            for item in client.get("/fill/samples").json():
                for name in [item["template"], *item["files"]]:
                    self.assertTrue(client.get(f"/fill/samples/{item['id']}/{name}/preview").json(), name)
            base = "/fill/samples/trip-spending/"
            table = client.get(base + "trip-spending.xlsx/preview").json()[0]["rows"]
            self.assertEqual(table[7][:2], ["Payment date", "What I paid for"])
            self.assertEqual(table[8], [""] * 7)  # blanks stay visible
            for query, kind in (("", "attachment"), ("?inline=true", "inline")):
                header = client.get(base + "hotel-invoice-scan.pdf" + query).headers["content-disposition"]
                self.assertTrue(header.startswith(kind))
            self.assertEqual(client.get(base + "secret.txt/preview").status_code, 404)

    def test_bad_uploads_return_a_clear_message(self):
        with TestClient(app) as client:
            response = client.post("/fill/run", files=[("template", ("t.txt", b"x")), ("files", ("a.txt", b"hi"))])
            self.assertEqual((response.status_code, response.json()["detail"]),
                             (400, "Templates must be Word (.docx), Excel (.xlsx) or PDF files."))
            self.assertEqual(client.post("/fill/run").status_code, 400)
            with patch("docfill.api.DeepSeek"):
                response = client.post("/fill/run", files=[("template", ("t.docx", load("rental-contract", "rental-checklist.docx"))),
                                                           ("files", ("a.jpg", b"not a picture"))])
            events = [json.loads(line) for line in response.text.splitlines()]
            self.assertEqual([e["type"] for e in events], ["step", "error"])
            self.assertIn("a.jpg could not be read", events[1]["message"])


if __name__ == "__main__":
    unittest.main()
