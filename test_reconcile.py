#!/usr/bin/env python3
"""RxSentinel — Phase 5 reconciliation tests.

Two layers:
  * focused unit tests for the engine's behaviour (notes, the
    unverified flag, candidate preference, no match without data);
  * VALIDATION_CASES — a 20-case data-driven validation set over
    the engine, covering every status and the edge cases (this is
    the validation set for the phase; real-photo validation is out
    of scope — it needs Asif's sample images).

The demo database from safety_engine is the DrugDB: Napa,
Napa Extra, Seclo, Plavix, Warfarin, Aspirin, Ace Plus.

Run:  python test_reconcile.py
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from reconcile import UNVERIFIED_NOTE, reconcile  # noqa: E402
from safety_engine import DrugDB, _demo_db  # noqa: E402


def _napa(doses=2):
    return {"brand": "Napa", "doses_per_day": doses}


def _napa_extra(doses=2):
    return {"brand": "Napa Extra", "doses_per_day": doses}


def _seclo(doses=1):
    return {"brand": "Seclo", "doses_per_day": doses}


def _aspirin(doses=1):
    return {"brand": "Aspirin", "doses_per_day": doses}


def _ace_plus(doses=2):
    return {"brand": "Ace Plus", "doses_per_day": doses}


# ---------------------------------------------------------------- validation
# (name, prescribed, dispensed, expected status, expected summary
#  keys, expected row statuses in order)
VALIDATION_CASES = [
    ("clean match, one medicine",
     [_napa()], [_napa()],
     "all_matched", {"matched": 1}, ["matched"]),
    ("clean match, two medicines, order swapped",
     [_napa_extra(), _seclo()], [_seclo(), _napa_extra()],
     "all_matched", {"matched": 2}, ["matched", "matched"]),
    ("substitution, same strengths",
     [_napa_extra()], [_ace_plus()],
     "needs_attention", {"substituted": 1}, ["substituted"]),
    ("substitution, different strengths",
     [_napa_extra()],
     [{"brand": "Ace Plus", "generic": "Paracetamol + Caffeine",
       "strength_parts": ["500 mg", "325 mg"], "doses_per_day": 2}],
     "needs_attention", {"substituted": 1}, ["substituted"]),
    ("missing",
     [_napa_extra(), _seclo()], [_napa_extra()],
     "needs_attention", {"matched": 1, "missing": 1},
     ["matched", "missing"]),
    ("extra",
     [_napa()], [_napa(), _seclo()],
     "needs_attention", {"matched": 1, "extra": 1},
     ["matched", "extra"]),
    ("wrong strength, explicit ingredients",
     [_napa()],
     [{"brand": "Napa", "ingredients": ["Paracetamol"],
       "strength_parts": ["250 mg"], "doses_per_day": 2}],
     "needs_attention", {"wrong_strength": 1}, ["wrong_strength"]),
    ("wrong strength, generic + strength_parts",
     [{"generic": "Paracetamol", "strength_mg": 500, "doses_per_day": 2}],
     [{"generic": "Paracetamol", "strength_parts": ["250 mg"],
       "doses_per_day": 2}],
     "needs_attention", {"wrong_strength": 1}, ["wrong_strength"]),
    ("dose difference on a match",
     [_napa(2)], [_napa(1)],
     "needs_attention", {"matched": 1, "dose_differences": 1},
     ["matched"]),
    ("unresolved, same name",
     [{"brand": "MadeUpBrand", "doses_per_day": 1}],
     [{"brand": "MadeUpBrand", "doses_per_day": 1}],
     "all_matched", {"matched": 1}, ["matched"]),
    ("unresolved, different names",
     [{"brand": "MadeUpA", "doses_per_day": 1}],
     [{"brand": "MadeUpB", "doses_per_day": 1}],
     "needs_attention", {"missing": 1, "extra": 1},
     ["missing", "extra"]),
    ("one-to-one, two prescribed one dispensed",
     [_napa(), {"generic": "Paracetamol", "strength_mg": 500,
                "doses_per_day": 2}],
     [_napa()],
     "needs_attention", {"matched": 1, "missing": 1},
     ["matched", "missing"]),
    ("empty dispensed",
     [_napa(), _seclo()], [],
     "needs_attention", {"missing": 2}, ["missing", "missing"]),
    ("salt form canonicalised",
     [{"brand": "Cefuroxime", "generic": "Cefuroxime axetil",
       "strength_parts": ["250 mg"], "doses_per_day": 2}],
     [{"brand": "Cefuroxime", "ingredients": ["Cefuroxime"],
       "strength_parts": ["250 mg"], "doses_per_day": 2}],
     "all_matched", {"matched": 1}, ["matched"]),
    ("alias Acetaminophen = Paracetamol",
     [{"generic": "Acetaminophen", "strength_parts": ["500 mg"],
       "doses_per_day": 2}],
     [{"generic": "Paracetamol", "strength_parts": ["500 mg"],
       "doses_per_day": 2}],
     "all_matched", {"matched": 1}, ["matched"]),
    ("strength missing on one side",
     [_napa()],
     [{"brand": "Napa", "generic": "Paracetamol", "doses_per_day": 2}],
     "all_matched", {"matched": 1}, ["matched"]),
    ("case and spacing tolerant",
     [{"brand": "napa extra", "doses_per_day": 2}], [_napa_extra()],
     "all_matched", {"matched": 1}, ["matched"]),
    ("empty both",
     [], [],
     "all_matched",
     {"matched": 0, "substituted": 0, "missing": 0, "extra": 0,
      "wrong_strength": 0, "dose_differences": 0}, []),
    ("empty prescribed, dispensed present",
     [], [_napa()],
     "needs_attention", {"extra": 1}, ["extra"]),
    ("mixed bag",
     [_napa_extra(), _seclo(), _aspirin()],
     [_ace_plus(), _seclo(), {"brand": "Plavix", "doses_per_day": 1}],
     "needs_attention",
     {"matched": 1, "substituted": 1, "missing": 1, "extra": 1},
     ["substituted", "matched", "missing", "extra"]),
]


class TestReconcileValidation(unittest.TestCase):
    def setUp(self):
        self.drugdb = DrugDB(_demo_db())

    def test_validation_cases(self):
        self.assertEqual(len(VALIDATION_CASES), 20,
                         "the validation set must stay at 20 cases")
        for name, prescribed, dispensed, status, summary, rows in \
                VALIDATION_CASES:
            with self.subTest(case=name):
                report = reconcile(prescribed, dispensed, self.drugdb)
                self.assertEqual(report["status"], status)
                for key, expected in summary.items():
                    self.assertEqual(report["summary"][key], expected,
                                     f"summary[{key}]")
                self.assertEqual([r["status"] for r in report["rows"]], rows)

    def test_validation_runs_without_a_database_too(self):
        # The demo fixtures carry full data (generic + strength_parts),
        # so reconciliation must not depend on the DB being there.
        # Brand-only dicts cannot be resolved without a DB — that is
        # the unresolved path, tested separately.
        report = reconcile(
            [{"brand": "Napa Extra", "generic": "Paracetamol + Caffeine",
              "strength_parts": ["500 mg", "65 mg"], "doses_per_day": 2}],
            [{"brand": "Ace Plus", "generic": "Paracetamol + Caffeine",
              "strength_parts": ["500 mg", "65 mg"], "doses_per_day": 2}],
            drugdb=None)
        self.assertEqual(report["status"], "needs_attention")
        self.assertEqual(report["summary"]["substituted"], 1)


class TestReconcileBehaviour(unittest.TestCase):
    def setUp(self):
        self.drugdb = DrugDB(_demo_db())

    def test_substitution_note_names_both_brands(self):
        report = reconcile([_napa_extra()], [_ace_plus()], self.drugdb)
        row = report["rows"][0]
        self.assertEqual(row["status"], "substituted")
        self.assertIn("Ace Plus", row["note"])
        self.assertIn("Napa Extra", row["note"])
        self.assertIn("same ingredients", row["note"])

    def test_substitution_with_different_strengths_notes_it(self):
        report = reconcile(
            [_napa_extra()],
            [{"brand": "Ace Plus", "generic": "Paracetamol + Caffeine",
              "strength_parts": ["500 mg", "325 mg"], "doses_per_day": 2}],
            self.drugdb)
        row = report["rows"][0]
        self.assertEqual(row["status"], "substituted")
        self.assertIn("Strength also differs", row["note"])
        self.assertIn("325 mg", row["note"])

    def test_unverified_flag_only_on_unresolved_rows(self):
        report = reconcile(
            [{"brand": "MadeUpBrand", "doses_per_day": 1}],
            [{"brand": "MadeUpBrand", "doses_per_day": 1}], self.drugdb)
        row = report["rows"][0]
        self.assertTrue(row["unverified"])
        self.assertIn(UNVERIFIED_NOTE, row["note"])
        clean = reconcile([_napa()], [_napa()], self.drugdb)
        self.assertFalse(clean["rows"][0]["unverified"])

    def test_no_match_without_ingredient_data(self):
        # Resolved prescribed vs an unresolved dispensed brand with a
        # different name: the ingredients cannot be compared, so no
        # match is claimed — missing + extra, never a guess.
        report = reconcile([_napa()],
                           [{"brand": "MadeUpB", "doses_per_day": 2}],
                           self.drugdb)
        self.assertEqual([r["status"] for r in report["rows"]],
                         ["missing", "extra"])

    def test_same_brand_preferred_over_same_set(self):
        # Two dispensed candidates share the ingredient set; the one
        # with the same brand must win for the branded prescription —
        # even when it comes second in the dispensed list.
        report = reconcile(
            [_napa(), {"generic": "Paracetamol + Caffeine",
                       "strength_parts": ["500 mg", "65 mg"],
                       "doses_per_day": 2}],
            [_ace_plus(), _napa()], self.drugdb)
        self.assertEqual([r["status"] for r in report["rows"]],
                         ["matched", "substituted"])
        self.assertEqual(report["rows"][1]["dispensed"]["brand"], "Ace Plus")

    def test_strength_note_when_comparison_skipped(self):
        report = reconcile(
            [_napa()],
            [{"brand": "Napa", "generic": "Paracetamol", "doses_per_day": 2}],
            self.drugdb)
        self.assertEqual(report["rows"][0]["status"], "matched")
        self.assertIn("could not be compared", report["rows"][0]["note"])

    def test_wrong_strength_note_shows_both_strengths(self):
        report = reconcile(
            [_napa()],
            [{"brand": "Napa", "ingredients": ["Paracetamol"],
              "strength_parts": ["250 mg"], "doses_per_day": 2}],
            self.drugdb)
        row = report["rows"][0]
        self.assertEqual(row["status"], "wrong_strength")
        self.assertIn("500 mg", row["note"])
        self.assertIn("250 mg", row["note"])

    def test_dose_difference_flag_on_substituted_row(self):
        report = reconcile([_napa_extra(2)], [_ace_plus(1)], self.drugdb)
        row = report["rows"][0]
        self.assertEqual(row["status"], "substituted")
        self.assertTrue(row["dose_difference"])
        self.assertIn("Dose differs", row["note"])
        self.assertEqual(report["summary"]["dose_differences"], 1)
        self.assertEqual(report["status"], "needs_attention")

    def test_inputs_are_not_mutated(self):
        prescribed = [_napa_extra(), _seclo()]
        dispensed = [_ace_plus(), _seclo()]
        import copy
        before_p, before_d = copy.deepcopy(prescribed), copy.deepcopy(dispensed)
        reconcile(prescribed, dispensed, self.drugdb)
        self.assertEqual(prescribed, before_p)
        self.assertEqual(dispensed, before_d)


if __name__ == "__main__":
    unittest.main(verbosity=2)
