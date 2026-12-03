#!/usr/bin/env python3
"""RxSentinel — MedEx search tests. Offline (stub fetcher)."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from medex_search import _brand_from_title, search_medex  # noqa: E402

# Real result markup from medex.com.bd/search?search=Ecospirin,
# 2026-11-29 (trimmed to two results).
ECOSPIRIN_HTML = """
<div class="search-result-title">
  <img src='https://medex.com.bd/img/dosage-forms/tablet.png' alt='Tablet'>
  <a href="https://medex.com.bd/brands/3282/ecosprin-plus-75-mg-tablet">
    Ecosprin Plus 75 mg+75 mg (Tablet)
  </a>
</div>
<p>Ecosprin Plus 75 mg+75 mg <i>(Clopidogrel + Aspirin)</i> is manufactured by ACME Laboratories Ltd.</p>
<div class="search-result-title">
  <a href="https://medex.com.bd/brands/3283/ecosprin-75-mg-tablet">
    Ecosprin 75 mg (EC Tablet)
  </a>
</div>
<p>Ecosprin 75 mg <i>(Aspirin)</i> is manufactured by ACME Laboratories Ltd.</p>
"""


class TestBrandFromTitle(unittest.TestCase):
    def test_strips_strength_and_form(self):
        self.assertEqual(_brand_from_title("Ecosprin Plus 75 mg+75 mg (Tablet)"),
                         "Ecosprin Plus")
        self.assertEqual(_brand_from_title("Ecosprin 75 mg (EC Tablet)"),
                         "Ecosprin")
        self.assertEqual(_brand_from_title("Tridosil 500 mg (Tablet)"),
                         "Tridosil")
        self.assertEqual(_brand_from_title("Navit 500 mg (Capsule)"),
                         "Navit")

    def test_bare_name_unchanged(self):
        self.assertEqual(_brand_from_title("Tridosil"), "Tridosil")


class TestSearchMedex(unittest.TestCase):
    def test_parses_result_titles_in_order(self):
        names = search_medex("Ecospirin",
                             fetcher=lambda url: ECOSPIRIN_HTML)
        self.assertEqual(names, ["Ecosprin Plus", "Ecosprin"])

    def test_fetch_failure_returns_empty(self):
        def boom(url):
            raise ConnectionError("down")
        self.assertEqual(search_medex("Ecospirin", fetcher=boom), [])

    def test_empty_name_returns_empty(self):
        self.assertEqual(
            search_medex("   ", fetcher=lambda url: ECOSPIRIN_HTML), [])

    def test_no_results_returns_empty(self):
        self.assertEqual(
            search_medex("Xyz", fetcher=lambda url: "<html></html>"), [])


if __name__ == "__main__":
    unittest.main()
