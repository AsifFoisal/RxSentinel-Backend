#!/usr/bin/env python3
"""RxSentinel — disease ↔ medicine check tests. Offline.

Run:  python test_disease_check.py
"""
import re
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from disease_check import (  # noqa: E402
    _indications_mention, _terms, check_disease, gather_evidence,
)
from safety_engine import DrugDB, _demo_db  # noqa: E402


class _GenericColl:
    def __init__(self, docs):
        self.docs = docs

    def find_one(self, query):
        for d in self.docs:
            for k, v in query.items():
                cond = v
                if isinstance(cond, dict) and "$regex" in cond:
                    if not re.search(cond["$regex"], str(d.get(k, "")), re.I):
                        break
                elif d.get(k) != cond:
                    break
            else:
                return d
        return None

    def find(self, query=None):
        return list(self.docs)


class _DB:
    def __init__(self):
        base = _demo_db()
        self.brands = base.brands
        self.aliases = base.aliases
        self.interactions = base.interactions
        napa = next(d for d in self.brands.docs if d["brand_name"] == "Napa")
        napa["generic_id"] = "g1"
        napa["company"] = "Beximco Pharmaceuticals Ltd."
        seclo = next(d for d in self.brands.docs if d["brand_name"] == "Seclo")
        seclo["generic_id"] = "g2"
        self.generics = _GenericColl([
            {"generic_id": "g1", "title": "Paracetamol",
             "indications": "fever, headache, toothache, bodyache"},
            {"generic_id": "g2", "title": "Omeprazole",
             "indications": "peptic ulcer disease, acid reflux, GERD"},
            {"title": "Metformin", "indications": "type 2 diabetes mellitus"},
        ])


class FakeLLM:
    def __init__(self, reply):
        self.reply = reply

    def generate(self, prompt):
        self.prompt = prompt
        return self.reply


class TestTerms(unittest.TestCase):
    def test_terms_drop_stopwords(self):
        self.assertIn("ulcer", _terms("Peptic ulcer disease"))
        self.assertNotIn("disease", _terms("Peptic ulcer disease"))

    def test_mention(self):
        self.assertTrue(_indications_mention("fever, headache", ["fever"]))
        self.assertFalse(_indications_mention("fever, headache", ["ulcer"]))
        self.assertIsNone(_indications_mention("", ["fever"]))


class TestEvidence(unittest.TestCase):
    def test_resolves_brand_to_generic_indications(self):
        rows = gather_evidence(DrugDB(_DB()), ["Seclo", "Metformin"])
        self.assertTrue(rows[0]["found"])
        self.assertIn("ulcer", rows[0]["indications"])
        self.assertIn("diabetes", rows[1]["indications"])

    def test_unknown_brand_has_no_data(self):
        rows = gather_evidence(DrugDB(_DB()), ["NoSuchDrug"])
        self.assertFalse(rows[0]["found"])
        self.assertEqual(rows[0]["indications"], "")


class TestCheckDisease(unittest.TestCase):
    def setUp(self):
        self.drugdb = DrugDB(_DB())

    def test_database_only_fallback_suitable(self):
        out = check_disease(self.drugdb, "peptic ulcer", ["Seclo"],
                            client=FakeLLM("not json"))
        self.assertEqual(out["items"][0]["verdict"], "suitable")
        self.assertEqual(out["verdict"], "suitable")
        self.assertIn("শুধু তথ্যের জন্য", out["disclaimer"])

    def test_fallback_not_indicated_is_worded_honestly(self):
        out = check_disease(self.drugdb, "peptic ulcer", ["Napa"],
                            client=FakeLLM("nope"))
        item = out["items"][0]
        self.assertEqual(item["verdict"], "not_indicated")
        self.assertIn("প্রমাণ নেই", item["reason"])

    def test_llm_verdicts_are_used_but_cannot_invent_data(self):
        reply = ('{"verdict":"suitable","summary":"ঠিক আছে",'
                 '"items":[{"medicine":"Seclo","verdict":"suitable",'
                 '"reason":"আলসারে ব্যবহৃত হয়"},'
                 '{"medicine":"Napa","verdict":"suitable",'
                 '"reason":"বানানো"}]}')
        out = check_disease(self.drugdb, "peptic ulcer",
                            ["Seclo", "Napa"], client=FakeLLM(reply))
        verdicts = {i["medicine"]: i["verdict"] for i in out["items"]}
        self.assertEqual(verdicts["Seclo"], "suitable")
        # Napa has indications on file that do NOT mention ulcer — the
        # model must not be able to upgrade that to "suitable".
        self.assertEqual(verdicts["Napa"], "not_indicated")
        self.assertTrue(out["ai"])

    def test_llm_cannot_downgrade_a_mentioned_indication(self):
        reply = ('{"verdict":"not_indicated","summary":"x","items":'
                 '[{"medicine":"Seclo","verdict":"not_indicated","reason":"y"}]}')
        out = check_disease(self.drugdb, "peptic ulcer", ["Seclo"],
                            client=FakeLLM(reply))
        self.assertEqual(out["items"][0]["verdict"], "suitable")
        self.assertEqual(out["verdict"], "suitable")

    def test_no_monograph_stays_unknown_even_if_llm_claims(self):
        reply = ('{"verdict":"suitable","summary":"x","items":'
                 '[{"medicine":"NoSuchDrug","verdict":"suitable","reason":"y"}]}')
        out = check_disease(self.drugdb, "fever", ["NoSuchDrug"],
                            client=FakeLLM(reply))
        self.assertEqual(out["items"][0]["verdict"], "unknown")

    def test_missing_inputs_raise(self):
        with self.assertRaises(ValueError):
            check_disease(self.drugdb, "", ["Napa"], client=FakeLLM("{}"))
        with self.assertRaises(ValueError):
            check_disease(self.drugdb, "fever", [], client=FakeLLM("{}"))

    def test_prompt_carries_evidence(self):
        llm = FakeLLM("{}")
        check_disease(self.drugdb, "peptic ulcer", ["Seclo"], client=llm)
        self.assertIn("Omeprazole", llm.prompt)
        self.assertIn("peptic ulcer", llm.prompt)
        self.assertIn("mentions the disease", llm.prompt)


if __name__ == "__main__":
    unittest.main(verbosity=2)
