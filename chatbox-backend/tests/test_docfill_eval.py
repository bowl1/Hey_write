import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

EVALS = Path(__file__).resolve().parent / "evals"
sys.path.insert(0, str(EVALS))
import build_docfill_cases  # noqa: E402
import run_docfill_eval as ev  # noqa: E402

DATA = json.loads((EVALS / "docfill_cases.json").read_text(encoding="utf-8"))


def answer(value="", status="verified", options=()):
    return {"slot_id": "S1", "status": status, "value": value, "citations": [],
            "alternatives": [{"value": o} for o in options]}


def submit(answers):
    return {"role": "assistant", "tool_calls": [{"id": "c", "type": "function", "function": {
        "name": "submit_answers", "arguments": json.dumps({"answers": answers})}}]}


class DocfillEvalTests(unittest.TestCase):
    def test_every_label_points_to_a_real_blank(self):
        self.assertEqual(DATA, json.loads(json.dumps(build_docfill_cases.build())), "Rebuild docfill_cases.json")
        for case in DATA["cases"]:
            template, documents = ev.load_case(case)
            self.assertTrue(documents)
            self.assertEqual(set(case["labels"]) - set(ev.slot_ids(template)), set(), case["id"])

    def test_judge_labels_are_balanced_and_quotes_are_real(self):
        self.assertEqual(sum(j["supported"] for j in DATA["judge"]) * 2, len(DATA["judge"]))
        for item in DATA["judge"]:
            self.assertIn(item["quote"], item["context"], item["slot_id"])

    def test_grading(self):
        for label, given, expected in (
            ({"exact": "670.64"}, answer("SEK 670.64"), "correct"),
            ({"exact": "2027-05-14"}, answer("14 May 2027"), "correct"),
            ({"exact": "2027-05-14"}, answer("2027-05-21"), "wrong"),
            ({"numbers": ["3"]}, answer("Three months (6 kap. 2 §)"), "correct"),
            ({"numbers": ["14500"]}, answer("SEK 14,600"), "wrong"),
            ({"any": ["index"]}, answer("Follows an Index"), "correct"),
            ({"any": ["index"]}, answer(status="unverified"), "withheld"),
            ({"blank": True}, answer(status="missing"), "correct"),
            ({"blank": True}, answer("070-000"), "wrong"),
            ({"blank": True}, answer("No difference: the listing says the same"), "correct"),
            ({"blank": True}, answer("None stated"), "correct"),
            ({"blank": True}, answer("Nonetheless SEK 500"), "wrong"),
            ({"numbers": ["13900"]}, answer("No difference"), "wrong"),
            ({"conflict": ["48.50", "84.50"]}, answer(status="conflict", options=["84.5", "48.50"]), "correct"),
            ({"conflict": ["48.50", "84.50"]}, answer("48.50"), "wrong"),
        ):
            self.assertEqual(ev.grade(label, given), expected, (label, given))

    def test_summary_counts_only_labelled_and_shown_answers(self):
        rows = [{"kind": "value", "grade": g, "value": v, "status": "x"} for g, v in
                (("correct", "1"), ("wrong", "2"), ("withheld", ""))]
        run = {"scores": rows, "answers": [answer("1"), answer("")], "seconds": 1, "calls": 2, "tokens": 3}
        result = ev.summarize([run])
        self.assertEqual((result["correct_values"], result["wrong_among_shown"], result["shown_without_real_quote"]),
                         ([1, 3], [1, 2], [1, 1]))

    def test_single_prompt_scores_answers_and_refuses_an_unreadable_reply(self):
        case = next(c for c in DATA["cases"] if c["id"] == "dinner-plan")
        template, documents = ev.load_case(case)
        ids = ev.slot_ids(template)
        reply = submit([{"slot_id": ids["Chicken breast / Amount to buy"], "status": "filled", "value": "1000 g",
                         "evidence": [{"source_id": "D1-7", "quote": "chicken breast, 1000 g"}]}])

        class Model:
            def chat(self, *args, **kwargs):
                return reply
        rows = {r["slot"]: r["grade"] for r in ev.score(case, template, ev.run_single(Model(), template, documents))}
        self.assertEqual(rows["Chicken breast / Amount to buy"], "wrong")
        self.assertEqual(rows["Details / Budget"], "correct")
        reply = {"role": "assistant", "content": "Sorry"}
        with self.assertRaises(ev.ModelError):
            ev.run_single(Model(), template, documents)

    def test_judge_score_separates_missed_errors_from_false_alarms(self):
        with patch.object(ev, "judge_claims", side_effect=lambda m, c: {c[0]["slot_id"]: {"supported": True}}):
            result = ev.run_judge(None, DATA["judge"][:4])
        self.assertEqual((result["wrong_answers_caught"], result["right_answers_rejected"]), ([0, 2], [0, 2]))

    def test_failed_run_never_writes_a_report(self):
        with patch.object(ev, "MeteredModel", side_effect=ev.ModelError("bad key")), \
                patch.object(sys, "argv", ["x"]), patch.object(ev, "print", create=True), \
                patch.object(Path, "write_text") as write:
            self.assertEqual(ev.main(), 1)
        write.assert_not_called()


if __name__ == "__main__":
    unittest.main()
