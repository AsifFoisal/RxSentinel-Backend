#!/usr/bin/env python3
"""Tests for live_search.py — the real internet search for pair
verdicts. No network: every test uses stub fetchers/searchers, except
the snippets themselves, which are verbatim from a live DuckDuckGo
search on 2026-11-29 (azithromycin+nexium, omeprazole+clopidogrel)."""
import io
import json
import os
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from live_search import (_unwrap_ddg_url, live_verify_pair, main,
                         parse_pair_verdict, search_ddg, search_tavily)

# Verbatim DuckDuckGo results, 2026-11-29.
NEXIUM_TITLE = "Azithromycin + Nexium: Can You Take Them Together? - Drugs.com"
NEXIUM_URL = ("https://www.drugs.com/drug-interactions/"
              "azithromycin-with-nexium-300-0-1015-567.html")
NEXIUM_SNIPPET = ("Can you take Azithromycin with Nexium? "
                  "No drug interactions found, but 15 warnings to review "
                  "for the following 2 drugs: azithromycin Nexium "
                  "(esomeprazole) Add/remove drugs Consumer Professional "
                  "Drug interactions There we")
CLOPIDOGREL_TITLE = ("Clopidogrel + Omeprazole: Can You Take Them "
                     "Together? - Drugs.com")
CLOPIDOGREL_URL = ("https://www.drugs.com/drug-interactions/"
                   "clopidogrel-with-omeprazole-705-0-1750-0.html")
CLOPIDOGREL_SNIPPET = ("A major drug interaction exists between "
                       "Clopidogrel and Omeprazole. View detailed "
                       "information regarding this drug interaction.")
INDEX_URL = "https://www.drugs.com/drug-interactions/azithromycin.html"

DDG_HTML = """
<div class="result">
<a class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fwww.drugs.com%2Fdrug%2Dinteractions%2Fazithromycin%2Dwith%2Dnexium%2D300%2D0%2D1015%2D567.html&amp;rut=abc">Azithromycin + Nexium: Can You Take Them Together? - Drugs.com</a>
<a class="result__snippet" href="https://www.drugs.com/drug-interactions/azithromycin-with-nexium-300-0-1015-567.html">Can you take Azithromycin with Nexium? No drug interactions found, but 15 warnings to review</a>
</div>
<div class="result">
<a class="result__a" href="https://www.drugs.com/drug-interactions/azithromycin.html">Azithromycin Interactions Checker - Drugs.com</a>
<a class="result__snippet" href="https://www.drugs.com/drug-interactions/azithromycin.html">Azithromycin Interactions There are 400 drugs known to interact with azithromycin.</a>
</div>
"""


class TestUnwrapDdgUrl(unittest.TestCase):
    def test_unwraps_uddg_redirect(self):
        wrapped = ("//duckduckgo.com/l/?uddg="
                   "https%3A%2F%2Fwww.drugs.com%2Fdrug%2Dinteractions%2F"
                   "azithromycin%2Dwith%2Dnexium%2D300%2D0%2D1015%2D567.html"
                   "&rut=abc")
        self.assertEqual(_unwrap_ddg_url(wrapped), NEXIUM_URL)

    def test_plain_url_passes_through(self):
        self.assertEqual(_unwrap_ddg_url(INDEX_URL), INDEX_URL)

    def test_empty_url(self):
        self.assertEqual(_unwrap_ddg_url(""), "")


class TestSearchDdg(unittest.TestCase):
    def test_parses_results_in_order(self):
        results = search_ddg("azithromycin nexium drug interactions",
                             fetcher=lambda url: DDG_HTML)
        self.assertEqual(len(results), 2)
        title, url, snip = results[0]
        self.assertEqual(title, NEXIUM_TITLE)
        self.assertEqual(url, NEXIUM_URL)
        self.assertIn("No drug interactions found", snip)
        self.assertEqual(results[1][1], INDEX_URL)

    def test_empty_query_returns_no_results(self):
        self.assertEqual(search_ddg("   ", fetcher=lambda u: DDG_HTML), [])

    def test_fetcher_failure_returns_no_results(self):
        def boom(url):
            raise RuntimeError("no network")
        self.assertEqual(search_ddg("azithromycin nexium", fetcher=boom), [])

    def test_no_results_page_returns_empty(self):
        self.assertEqual(search_ddg("x", fetcher=lambda u: "<html></html>"), [])


class TestParsePairVerdict(unittest.TestCase):
    def test_no_interaction_pair(self):
        got = parse_pair_verdict(NEXIUM_TITLE, NEXIUM_URL, NEXIUM_SNIPPET,
                                 "esomeprazole", "azithromycin")
        self.assertIsNotNone(got)
        severity, detail, source = got
        self.assertEqual(severity, "None")
        self.assertEqual(source, NEXIUM_URL)
        self.assertIn("No drug interactions found", detail)

    def test_major_pair(self):
        got = parse_pair_verdict(CLOPIDOGREL_TITLE, CLOPIDOGREL_URL,
                                 CLOPIDOGREL_SNIPPET,
                                 "omeprazole", "clopidogrel")
        self.assertIsNotNone(got)
        self.assertEqual(got[0], "Major")
        self.assertEqual(got[2], CLOPIDOGREL_URL)

    def test_moderate_and_minor_phrases(self):
        for phrase, severity in [
                ("A moderate drug interaction exists between A and B.",
                 "Moderate"),
                ("A minor drug interaction exists between A and B.",
                 "Minor")]:
            got = parse_pair_verdict("A + B: Can You Take Them Together?",
                                     "https://www.drugs.com/drug-interactions/"
                                     "a-with-b-1-0-2-0.html",
                                     phrase, "a", "b")
            self.assertIsNotNone(got, phrase)
            self.assertEqual(got[0], severity)

    def test_index_page_is_not_a_pair_page(self):
        self.assertIsNone(parse_pair_verdict(
            "Azithromycin Interactions Checker - Drugs.com",
            INDEX_URL,
            "Azithromycin Interactions There are 400 drugs known to "
            "interact with azithromycin.",
            "azithromycin", "paracetamol"))

    def test_wrong_pair_is_rejected(self):
        # The result is a real pair page, but for different drugs.
        self.assertIsNone(parse_pair_verdict(
            NEXIUM_TITLE, NEXIUM_URL, NEXIUM_SNIPPET,
            "warfarin", "azithromycin"))

    def test_snippet_without_a_verdict_phrase_is_rejected(self):
        self.assertIsNone(parse_pair_verdict(
            NEXIUM_TITLE, NEXIUM_URL,
            "View drug interactions between Azithromycin and Nexium.",
            "esomeprazole", "azithromycin"))

    def test_ddg_wrapped_url_is_unwrapped(self):
        wrapped = ("//duckduckgo.com/l/?uddg="
                   "https%3A%2F%2Fwww.drugs.com%2Fdrug%2Dinteractions%2F"
                   "azithromycin%2Dwith%2Dnexium%2D300%2D0%2D1015%2D567.html"
                   "&rut=abc")
        got = parse_pair_verdict(NEXIUM_TITLE, wrapped, NEXIUM_SNIPPET,
                                 "esomeprazole", "azithromycin")
        self.assertIsNotNone(got)
        self.assertEqual(got[2], NEXIUM_URL)


class TestLiveVerifyPair(unittest.TestCase):
    def test_returns_verdict_dict_for_a_clear_pair(self):
        def searcher(query):
            self.assertIn("esomeprazole", query)
            self.assertIn("azithromycin", query)
            return [(NEXIUM_TITLE, NEXIUM_URL, NEXIUM_SNIPPET)]
        verdict = live_verify_pair("esomeprazole", "azithromycin",
                                   searcher=searcher)
        self.assertIsNotNone(verdict)
        self.assertEqual(verdict["severity"], "None")
        self.assertEqual(verdict["drug_a"], "esomeprazole")
        self.assertEqual(verdict["drug_b"], "azithromycin")
        self.assertEqual(verdict["source"], NEXIUM_URL)
        self.assertIn("No drug interactions found", verdict["mechanism"])

    def test_skips_index_pages_and_keeps_looking(self):
        def searcher(query):
            return [("Azithromycin Interactions Checker - Drugs.com",
                     INDEX_URL,
                     "Azithromycin Interactions There are 400 drugs."),
                    (NEXIUM_TITLE, NEXIUM_URL, NEXIUM_SNIPPET)]
        verdict = live_verify_pair("esomeprazole", "azithromycin",
                                   searcher=searcher)
        self.assertIsNotNone(verdict)
        self.assertEqual(verdict["severity"], "None")

    def test_no_usable_result_returns_none(self):
        self.assertIsNone(live_verify_pair("a", "b",
                                           searcher=lambda q: []))

    def test_searcher_failure_returns_none(self):
        def boom(query):
            raise RuntimeError("search is down")
        self.assertIsNone(live_verify_pair("a", "b", searcher=boom))


class TestDdgChallengeIsReported(unittest.TestCase):
    def test_challenge_page_returns_no_results_and_says_so(self):
        challenge = ("<html><body>Unfortunately, bots use DuckDuckGo too. "
                     "Please complete the following challenge.</body></html>")
        buf = io.StringIO()
        with redirect_stderr(buf):
            results = search_ddg("azithromycin nexium",
                                 fetcher=lambda u: challenge)
        self.assertEqual(results, [])
        self.assertIn("bot challenge", buf.getvalue())


class TestSearchTavily(unittest.TestCase):
    def _fake_response(self, body):
        resp = mock.MagicMock()
        resp.read.return_value = json.dumps(body).encode("utf-8")
        resp.__enter__.return_value = resp
        resp.__exit__.return_value = False
        return resp

    def test_returns_pair_pages_only(self):
        body = {"results": [
            {"title": "Azithromycin + Nexium - Drugs.com",
             "url": NEXIUM_URL, "content": NEXIUM_SNIPPET},
            {"title": "Azithromycin Interactions - Drugs.com",
             "url": INDEX_URL, "content": "Azithromycin Interactions"},
            {"title": "Something else",
             "url": "https://random-blog.example.com/x",
             "content": "No drug interactions found"},
        ]}
        with mock.patch("urllib.request.urlopen",
                        return_value=self._fake_response(body)):
            results = search_tavily("esomeprazole azithromycin drug interactions")
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0][1], NEXIUM_URL)
        self.assertIn("No drug interactions found", results[0][2])

    def test_keyless_mode_sends_no_bearer_key(self):
        seen = {}

        def fake_urlopen(request, timeout=None):
            seen["headers"] = dict(request.headers)
            return self._fake_response({"results": []})

        with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
            with mock.patch.dict("os.environ", {}, clear=False):
                os.environ.pop("TAVILY_API_KEY", None)
                search_tavily("a b drug interactions")
        self.assertNotIn("Authorization", seen["headers"])
        self.assertEqual(seen["headers"].get("X-tavily-access-mode"),
                         "keyless")

    def test_failure_returns_no_results(self):
        with mock.patch("urllib.request.urlopen",
                        side_effect=RuntimeError("no network")):
            self.assertEqual(search_tavily("a b"), [])


class TestLiveVerifyTavilyFallback(unittest.TestCase):
    def test_tavily_used_when_duckduckgo_finds_nothing(self):
        ddg_calls, tavily_calls = [], []

        def ddg(query):
            ddg_calls.append(query)
            return []

        def tavily(query):
            tavily_calls.append(query)
            return [(NEXIUM_TITLE, NEXIUM_URL, NEXIUM_SNIPPET)]

        verdict = live_verify_pair("esomeprazole", "azithromycin",
                                   searcher=ddg, tavily_searcher=tavily)
        self.assertIsNotNone(verdict)
        self.assertEqual(verdict["severity"], "None")
        self.assertEqual(verdict["confidence"], "live search (tavily)")
        self.assertEqual(len(ddg_calls), 1)
        self.assertEqual(len(tavily_calls), 1)

    def test_tavily_not_called_when_duckduckgo_answers(self):
        def tavily(query):
            raise AssertionError("Tavily must not run when DDG answered")

        verdict = live_verify_pair(
            "esomeprazole", "azithromycin",
            searcher=lambda q: [(NEXIUM_TITLE, NEXIUM_URL, NEXIUM_SNIPPET)],
            tavily_searcher=tavily)
        self.assertEqual(verdict["severity"], "None")
        self.assertEqual(verdict["confidence"], "live search")

    def test_tavily_tried_when_duckduckgo_raises(self):
        def boom(query):
            raise RuntimeError("ddg down")

        verdict = live_verify_pair(
            "esomeprazole", "azithromycin", searcher=boom,
            tavily_searcher=lambda q: [(NEXIUM_TITLE, NEXIUM_URL,
                                        NEXIUM_SNIPPET)])
        self.assertIsNotNone(verdict)
        self.assertEqual(verdict["severity"], "None")

    def test_none_when_both_sources_find_nothing(self):
        self.assertIsNone(live_verify_pair(
            "a", "b", searcher=lambda q: [], tavily_searcher=lambda q: []))


class TestMainCli(unittest.TestCase):
    def test_prints_verdict_and_returns_zero(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = main(["esomeprazole", "azithromycin"],
                        searcher=lambda q: [(NEXIUM_TITLE, NEXIUM_URL,
                                             NEXIUM_SNIPPET)],
                        tavily_searcher=lambda q: [])
        self.assertEqual(code, 0)
        self.assertIn("None", buf.getvalue())
        self.assertIn(NEXIUM_URL, buf.getvalue())

    def test_no_verdict_returns_one(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = main(["a", "b"], searcher=lambda q: [],
                        tavily_searcher=lambda q: [])
        self.assertEqual(code, 1)
        self.assertIn("stays Unknown", buf.getvalue())


if __name__ == "__main__":
    unittest.main()
