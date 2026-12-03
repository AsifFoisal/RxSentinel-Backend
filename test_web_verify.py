#!/usr/bin/env python3
"""RxSentinel — web_verify tests. Offline, no LLM key, no MongoDB needed.

Run:  python test_web_verify.py
"""
import json
import os
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))

import web_verify
from web_verify import (append_to_cache, lookup_db, needs_web_search,
                        parse_verdict, remove_pair_from_db, rescue_to_csv,
                        store_in_db, verify_pair,
                        web_verify_pair)  # noqa: E402


class StubClient:
    def __init__(self, text):
        self.text = text
        self.prompts = []

    def generate(self, prompt):
        self.prompts.append(prompt)
        return self.text


class FakeCollection:
    def __init__(self, docs=None):
        self.docs = {(d["drug_a"], d["drug_b"]): dict(d) for d in (docs or [])}

    def find_one(self, query):
        return self.docs.get((query["drug_a"], query["drug_b"]))

    def update_one(self, query, update, upsert=False):
        key = (query["drug_a"], query["drug_b"])
        doc = dict(self.docs.get(key, {}))
        doc.update(update["$set"])
        self.docs[key] = doc

    def delete_one(self, query):
        key = (query["drug_a"], query["drug_b"])
        existed = key in self.docs
        self.docs.pop(key, None)
        return mock.Mock(deleted_count=1 if existed else 0)


class FakeDB:
    def __init__(self, docs=None):
        self.interactions = FakeCollection(docs)


def _verdict(a="Cefuroxime", b="Warfarin", severity="Moderate"):
    return {
        "drug_a": a, "drug_b": b, "severity": severity,
        "mechanism": "May increase bleeding risk.",
        "management": "Monitor INR.",
        "source": "https://www.drugs.com/drug-interactions/cefuroxime-warfarin.html",
        "confidence": "medium",
    }


class TestWebVerify(unittest.TestCase):
    def test_major_verdict_parses(self):
        v = verify_pair("Cefuroxime", "Paracetamol", client=StubClient(json.dumps({
            "drug_a": "Cefuroxime", "drug_b": "Paracetamol",
            "severity": "Major", "mechanism": "Increases bleeding risk.",
            "management": "Avoid together.",
            "source": "https://www.drugs.com/drug-interactions/cefuroxime-with-paracetamol.html",
            "confidence": "high"})))
        self.assertEqual(v["severity"], "Major")
        self.assertIn("drugs.com", v["source"])

    def test_none_verdict_parses(self):
        v = verify_pair("Cefuroxime", "Paracetamol", client=StubClient(json.dumps({
            "drug_a": "Cefuroxime", "drug_b": "Paracetamol",
            "severity": "None", "mechanism": "No interactions found.",
            "management": "No action.",
            "source": "https://www.drugs.com/drug-interactions/cefuroxime-with-paracetamol.html",
            "confidence": "high"})))
        self.assertEqual(v["severity"], "None")

    def test_untrusted_source_is_rejected(self):
        with self.assertRaises(ValueError):
            parse_verdict(json.dumps({
                "drug_a": "A", "drug_b": "B", "severity": "Major",
                "mechanism": "x", "management": "y",
                "source": "https://random-blog.example.com/interactions",
                "confidence": "high"}))

    def test_checker_index_source_is_rejected(self):
        # The Nov 2026 Amoxicillin + Serratiopeptidase Moderate was
        # stored citing only the checker's index — a page that says
        # nothing about the pair. The domain check passes it; the
        # pair-specificity check must not.
        with self.assertRaises(ValueError):
            parse_verdict(json.dumps({
                "drug_a": "Amoxicillin", "drug_b": "Serratiopeptidase",
                "severity": "Moderate",
                "mechanism": "Proteolytic enzymes may decrease the effect of penicillins.",
                "management": "Separate by 2 hours.",
                "source": "https://www.drugs.com/drug-interactions",
                "confidence": "medium"}))

    def test_homepage_source_is_rejected(self):
        with self.assertRaises(ValueError):
            parse_verdict(json.dumps({
                "drug_a": "A", "drug_b": "B", "severity": "None",
                "mechanism": "x", "management": "y",
                "source": "https://www.drugs.com/",
                "confidence": "high"}))

    def test_pair_page_and_deep_link_sources_are_accepted(self):
        for source in (
                "https://www.drugs.com/drug-interactions/diclofenac-pantoprazole/",
                "https://www.drugs.com/drug-interactions/amoxicillin-with-pantoprazole-187-0-1790-0.html",
                "https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid=abc-123"):
            v = parse_verdict(json.dumps({
                "drug_a": "A", "drug_b": "B", "severity": "None",
                "mechanism": "x", "management": "y", "source": source,
                "confidence": "high"}))
            self.assertEqual(v["source"], source)

    def test_remove_pair_deletes_row_and_missing_row_returns_false(self):
        db = FakeDB([{"drug_a": "amoxicillin", "drug_b": "serratiopeptidase",
                      "severity": "Moderate", "source": "https://www.drugs.com/drug-interactions",
                      "verified_via": "web"}])
        self.assertTrue(remove_pair_from_db(
            "Amoxicillin", "Serratiopeptidase", db))
        self.assertEqual(db.interactions.docs, {})
        self.assertFalse(remove_pair_from_db(
            "Amoxicillin", "Serratiopeptidase", db))

    def test_invented_severity_is_rejected(self):
        with self.assertRaises(ValueError):
            parse_verdict(json.dumps({
                "drug_a": "A", "drug_b": "B", "severity": "Deadly",
                "mechanism": "x", "management": "y",
                "source": "https://www.drugs.com/drug-interactions/a-with-b.html",
                "confidence": "high"}))

    def test_no_json_is_rejected(self):
        with self.assertRaises(ValueError):
            parse_verdict("I think these two are probably fine together.")

    def test_graded_verdict_stored_in_db(self):
        db = FakeDB()
        self.assertTrue(store_in_db(_verdict(), db))
        row = db.interactions.docs[("cefuroxime", "warfarin")]
        self.assertEqual(row["severity"], "Moderate")
        self.assertEqual(row["verified_via"], "web")
        self.assertIn("drugs.com", row["source"])
        self.assertIn("checked_at", row)

    def test_names_canonicalised_before_store(self):
        # Salt form + US synonym must land under the engine's names.
        db = FakeDB()
        self.assertTrue(store_in_db(
            _verdict("Cefuroxime axetil", "Acetaminophen", "Minor"), db))
        self.assertIn(("cefuroxime", "paracetamol"), db.interactions.docs)

    def test_unknown_is_not_stored(self):
        db = FakeDB()
        self.assertFalse(store_in_db(_verdict(severity="Unknown"), db))
        self.assertEqual(db.interactions.docs, {})

    def test_graded_row_is_never_overwritten(self):
        db = FakeDB([{
            "drug_a": "cefuroxime", "drug_b": "warfarin", "severity": "Major",
            "mechanism": "DDInter text.", "management": "",
            "source": "DDInter 2.0"}])
        self.assertFalse(store_in_db(_verdict(), db))
        row = db.interactions.docs[("cefuroxime", "warfarin")]
        self.assertEqual(row["severity"], "Major")
        self.assertEqual(row["source"], "DDInter 2.0")

    def test_ungraded_row_is_upgraded(self):
        db = FakeDB([{
            "drug_a": "cefuroxime", "drug_b": "warfarin", "severity": "Unknown",
            "mechanism": "", "management": "", "source": "DDInter 2.0"}])
        self.assertTrue(store_in_db(_verdict(), db))
        row = db.interactions.docs[("cefuroxime", "warfarin")]
        self.assertEqual(row["severity"], "Moderate")
        self.assertEqual(row["verified_via"], "web")

    def test_lookup_db_finds_canonical_pair(self):
        db = FakeDB([{"drug_a": "cefuroxime", "drug_b": "warfarin",
                      "severity": "Moderate", "source": "Drugs.com"}])
        # Salt form + reversed order must still find the stored row.
        row = lookup_db("Warfarin", "Cefuroxime axetil", db)
        self.assertIsNotNone(row)
        self.assertEqual(row["severity"], "Moderate")
        self.assertIsNone(lookup_db("Cefuroxime", "Paracetamol", db))

    def test_needs_web_search(self):
        self.assertTrue(needs_web_search(None))  # missing
        self.assertTrue(needs_web_search({"severity": "Unknown"}))  # ungraded
        for sev in ("Major", "Moderate", "Minor", "None"):
            self.assertFalse(needs_web_search({"severity": sev}),
                             f"{sev} should answer from the DB")

    def test_rescue_to_csv_writes_graded_skips_unknown_and_duplicates(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "sub" / "rescue.csv"  # parent dir may not exist
            self.assertFalse(rescue_to_csv(_verdict(severity="Unknown"), path))
            self.assertFalse(path.is_file())
            self.assertTrue(rescue_to_csv(_verdict(), path))
            self.assertTrue(path.is_file())
            self.assertFalse(rescue_to_csv(_verdict(), path))  # no duplicate
            self.assertEqual(len(path.read_text().splitlines()), 2)

    def test_main_answers_from_db_without_web_call(self):
        db = FakeDB([{"drug_a": "cefuroxime", "drug_b": "warfarin",
                      "severity": "Moderate", "mechanism": "Bleeding risk.",
                      "management": "", "source": "Drugs.com"}])
        client = StubClient("must never be called")
        with mock.patch.object(web_verify, "_connect_db", return_value=db), \
             mock.patch.object(web_verify, "_make_client", return_value=client), \
             mock.patch.object(sys, "argv",
                               ["web_verify.py", "--pair", "Cefuroxime", "Warfarin"]):
            self.assertEqual(web_verify.main(), 0)
        self.assertEqual(client.prompts, [])  # no LLM call was made

    def test_main_searches_web_and_stores_when_pair_missing(self):
        db = FakeDB()
        client = StubClient(json.dumps({
            "drug_a": "Cefuroxime", "drug_b": "Warfarin",
            "severity": "Moderate", "mechanism": "May increase bleeding risk.",
            "management": "Monitor INR.",
            "source": "https://www.drugs.com/drug-interactions/cefuroxime-warfarin.html",
            "confidence": "medium"}))
        with mock.patch.object(web_verify, "_connect_db", return_value=db), \
             mock.patch.object(web_verify, "_make_client", return_value=client), \
             mock.patch.object(sys, "argv",
                               ["web_verify.py", "--pair", "Cefuroxime", "Warfarin"]):
            self.assertEqual(web_verify.main(), 0)
        self.assertEqual(len(client.prompts), 1)
        row = db.interactions.docs[("cefuroxime", "warfarin")]
        self.assertEqual(row["severity"], "Moderate")
        self.assertEqual(row["verified_via"], "web")

    def _none_client(self):
        return StubClient(json.dumps({
            "drug_a": "Aspirin", "drug_b": "Paracetamol",
            "severity": "None", "mechanism": "No interactions found.",
            "management": "No action.",
            "source": "https://www.drugs.com/drug-interactions/aspirin-with-paracetamol.html",
            "confidence": "high"}))

    def test_adapter_answers_from_db_without_web_call(self):
        db = FakeDB([{"drug_a": "aspirin", "drug_b": "paracetamol",
                      "severity": "Minor", "mechanism": "", "management": "",
                      "source": "DDInter 2.0"}])
        client = self._none_client()
        row = web_verify_pair(db, "Aspirin", "Paracetamol", client=client)
        self.assertEqual(row["severity"], "Minor")
        self.assertEqual(client.prompts, [])  # graded row: no LLM call

    def test_adapter_searches_and_stores_when_ungraded(self):
        db = FakeDB([{"drug_a": "aspirin", "drug_b": "paracetamol",
                      "severity": "Unknown", "mechanism": "", "management": "",
                      "source": "DDInter 2.0"}])
        client = self._none_client()
        row = web_verify_pair(db, "Aspirin", "Paracetamol", client=client)
        self.assertEqual(len(client.prompts), 1)
        self.assertEqual(row["severity"], "None")
        self.assertEqual(row["verified_via"], "web")
        self.assertEqual(db.interactions.docs[("aspirin", "paracetamol")]["severity"],
                         "None")

    def test_adapter_searches_and_stores_when_missing(self):
        db = FakeDB()
        client = self._none_client()
        row = web_verify_pair(db, "Aspirin", "Paracetamol", client=client)
        self.assertEqual(row["severity"], "None")
        self.assertEqual(row["verified_via"], "web")

    def test_adapter_returns_none_when_llm_fails(self):
        class FailingClient:
            def generate(self, prompt):
                raise RuntimeError("provider down")

        db = FakeDB()
        self.assertIsNone(web_verify_pair(db, "Aspirin", "Paracetamol",
                                          client=FailingClient()))

    def test_failed_web_check_says_why_on_stderr(self):
        """A failed check must not fail silently: the reason goes to
        stderr (never into the report JSON on stdout), so a silent
        Unknown can be told apart from 'never ran' and 'found nothing'."""
        import io
        from contextlib import redirect_stderr

        class FailingClient:
            def generate(self, prompt):
                raise RuntimeError("provider down")

        db = FakeDB()
        buf = io.StringIO()
        with redirect_stderr(buf):
            result = web_verify_pair(db, "Aspirin", "Paracetamol",
                                     client=FailingClient())
        self.assertIsNone(result)
        self.assertIn("Aspirin + Paracetamol", buf.getvalue())
        self.assertIn("provider down", buf.getvalue())

    def test_adapter_returns_none_when_no_key(self):
        db = FakeDB()
        with mock.patch.dict("os.environ", {"LLM_API_KEY": "",
                                            "LLM_BASE_URL": "",
                                            "LLM_MODEL": ""}):
            self.assertIsNone(web_verify_pair(db, "Aspirin", "Paracetamol"))

    def test_csv_export_still_works_when_asked(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            cache = Path(d) / "cache.csv"
            append_to_cache(_verdict(), cache)
            rows = cache.read_text().splitlines()
            self.assertEqual(rows[0], "drug_a,drug_b,severity,mechanism,management,source")
            self.assertIn("Cefuroxime,Warfarin,Moderate", rows[1])


if __name__ == "__main__":
    unittest.main(verbosity=2)
