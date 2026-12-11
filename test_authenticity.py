#!/usr/bin/env python3
"""RxSentinel — authenticity / batch / recall tests. Offline.

Run:  python test_authenticity.py
"""
import re
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from authenticity import check_authenticity, _norm_company  # noqa: E402
from safety_engine import DrugDB, _demo_db, assess, load_max_doses  # noqa: E402


class _Coll:
    """Minimal query-honouring collection for the recalls tests."""

    def __init__(self, docs):
        self.docs = list(docs)

    def _match(self, doc, query):
        for key, cond in query.items():
            val = doc.get(key)
            if isinstance(cond, dict) and "$regex" in cond:
                if isinstance(val, list):
                    if not any(re.search(cond["$regex"], str(v), re.I) for v in val):
                        return False
                elif not re.search(cond["$regex"], str(val or ""), re.I):
                    return False
            elif val != cond:
                return False
        return True

    def find(self, query=None):
        return [d for d in self.docs if self._match(d, query or {})]

    def find_one(self, query=None):
        found = self.find(query)
        return found[0] if found else None

    def count_documents(self, query):
        return len(self.find(query))


class _DB:
    def __init__(self, recalls=None):
        base = _demo_db()
        self.brands = base.brands
        self.generics = base.generics
        self.interactions = base.interactions
        self.aliases = base.aliases
        # The demo brand docs carry no manufacturer — add one so the
        # company comparison has a database side (the real dataset has
        # one for every brand).
        for doc in self.brands.docs:
            if doc.get("brand_name") == "Napa":
                doc["company"] = "Beximco Pharmaceuticals Ltd."
                doc["strength_parts"] = ["500 mg"]
        if recalls is not None:
            self.recalls = _Coll(recalls)


class TestCompanyNorm(unittest.TestCase):
    def test_suffixes_and_case_are_noise(self):
        self.assertEqual(_norm_company("Beximco Pharmaceuticals Ltd."),
                         _norm_company("BEXIMCO PHARMACEUTICALS LIMITED"))
        self.assertNotEqual(_norm_company("Beximco Pharmaceuticals Ltd."),
                            _norm_company("Square Pharmaceuticals PLC"))


class TestAuthenticity(unittest.TestCase):
    def setUp(self):
        self.drugdb = DrugDB(_DB())

    def codes(self, meds):
        findings, cov = check_authenticity(self.drugdb, meds)
        return [f["code"] for f in findings], findings, cov

    def test_matching_company_is_clean(self):
        codes, _, cov = self.codes([{
            "brand": "Napa",
            "company": "Beximco Pharmaceuticals Ltd.",
            "batch": "6E03391",
        }])
        self.assertEqual(codes, [])
        self.assertEqual(cov["authenticity_checked"], 1)
        self.assertEqual(cov["batch_format_checked"], 1)

    def test_company_mismatch_warns(self):
        codes, findings, _ = self.codes([{
            "brand": "Napa",
            "company": "Square Pharmaceuticals PLC",
        }])
        self.assertIn("company_mismatch", codes)
        self.assertEqual(findings[0]["severity"], "Warning")

    def test_strength_mismatch_warns(self):
        codes, findings, _ = self.codes([{
            "brand": "Napa",
            "strength_parts": ["999 mg"],
        }])
        self.assertIn("strength_mismatch", codes)
        self.assertEqual(findings[0]["severity"], "Warning")

    def test_batch_format_only_flags_garbage(self):
        codes, _, _ = self.codes([{"brand": "Napa", "batch": "!!"}])
        self.assertIn("batch_format_unusual", codes)
        # A normal batch passes the format check (no authenticity claim).
        codes2, _, _ = self.codes([{"brand": "Napa", "batch": "6E03391"}])
        self.assertNotIn("batch_format_unusual", codes2)

    def test_recall_hit_is_high_and_sourced(self):
        db = _DB(recalls=[{
            "brand_name": "Napa",
            "ingredients": ["Paracetamol"],
            "reason": "Batch recalled for label mix-up",
            "source": "https://example.gov.bd/notice/1",
            "date": "2026-02-01",
            "status": "active",
        }])
        findings, cov = check_authenticity(DrugDB(db),
                                          [{"brand": "Napa"}])
        codes = [f["code"] for f in findings]
        self.assertIn("recall_match", codes)
        f = next(f for f in findings if f["code"] == "recall_match")
        self.assertEqual(f["severity"], "High")
        self.assertIn("label mix-up", f["detail"])
        self.assertIn("example.gov.bd", f["detail"])
        self.assertTrue(cov["recalls_checked"])
        self.assertEqual(cov["recall_hits"], 1)

    def test_empty_recalls_is_not_checked_not_clear(self):
        findings, cov = check_authenticity(DrugDB(_DB()),
                                           [{"brand": "Napa"}])
        self.assertFalse(cov["recalls_checked"])
        self.assertNotIn("recall_match", [f["code"] for f in findings])


class TestAssessIntegration(unittest.TestCase):
    def test_authenticity_flows_into_report(self):
        db = DrugDB(_DB(recalls=[{
            "brand_name": "Napa", "reason": "Recalled batch",
            "source": "https://example.gov.bd/x", "status": "active",
        }]))
        report = assess(db, [{"brand": "Napa", "doses_per_day": 2,
                              "company": "Square Pharmaceuticals PLC"}],
                        load_max_doses())
        codes = [f["code"] for f in report["findings"]]
        self.assertIn("company_mismatch", codes)
        self.assertIn("recall_match", codes)
        self.assertEqual(report["risk_level"], "High")  # recall is High
        self.assertIn("recalls_checked", report["coverage"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
