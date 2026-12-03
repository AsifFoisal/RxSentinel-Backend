"""RxSentinel — real internet search for interaction verdicts.

Why this exists: the web check used to ask the LLM to search, but
Asif's one provider (River AI) has no live browsing, so the check
ran and came back with nothing usable — every pair the database
could not answer stayed Unknown. This module searches the internet
for real instead: DuckDuckGo's HTML endpoint (plain urllib, no key)
finds the pair's Drugs.com page, and the verdict is read from that
page's own words in the search snippet.

Verified 2026-11-29: Drugs.com and HelloPharmacist both return 403
to plain fetches (even with full browser headers), the r.jina.ai
reader is 403 too, and the Wayback copy is not the clean page — so
the pair page itself cannot be fetched. What DOES work: the
DuckDuckGo snippet for the pair page carries the verdict in
Drugs.com's own words ("No drug interactions found" / "A major drug
interaction exists between ..."). Quoted-phrase queries return
nothing on DuckDuckGo HTML — queries are unquoted.

Scope: Drugs.com pair pages only. Drugs.com does not cover
supplement pairs (spirulina has no pair page there), so those still
fall through to the LLM path and honestly stay Unknown. A verdict is
only stored when all three guards hold (pair-page URL, both drug
names named, verdict phrase in the snippet) — anything less falls
through, never a guessed severity.

Fallback (added 2026-11-29, after the DDG check): DuckDuckGo's HTML
endpoint serves a bot-challenge captcha from some networks — seen
live 2026-11-29, and it already timed out from a server on Nov 28 —
so when DuckDuckGo returns no verdict, the same pair is tried
through the Tavily Search API (free Researcher plan, 1,000
searches/month, NO credit card; TAVILY_API_KEY in backend/.env, or
keyless with no signup — same key and same pattern as the Nov 28
medicine-lookup fix). Tavily is an API, not a scrape, so no captcha.
The same three guards apply to Tavily results, unchanged. A failed
search on either path just means no verdict — the scan continues.
A DuckDuckGo challenge page is reported on stderr, so "search was
blocked" can be told apart from "no pair page exists".

Test the search from your own machine with:
    python live_search.py esomeprazole azithromycin
"""

import html
import json
import os
import re
import sys
import urllib.parse
import urllib.request

DDG_SEARCH_URL = "https://html.duckduckgo.com/html/?q={}"
USER_AGENT = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
              "AppleWebKit/537.36 (KHTML, like Gecko) "
              "Chrome/120.0 Safari/537.36")

# A Drugs.com pair page, not the checker index and not a single-drug
# page: /drug-interactions/<a>-with-<b>-<ids>.html
_PAIR_PAGE_RE = re.compile(
    r"^https?://(?:www\.)?drugs\.com/drug-interactions/"
    r"[^/]*-with-[^/]*\.html$", re.I)

# Drugs.com's own words on a pair page, as the snippet renders them.
_VERDICT_RES = [
    (re.compile(r"no drug interactions (were )?found", re.I), "None"),
    (re.compile(r"\ba major drug interaction exists\b", re.I), "Major"),
    (re.compile(r"\ba moderate drug interaction exists\b", re.I), "Moderate"),
    (re.compile(r"\ba minor drug interaction exists\b", re.I), "Minor"),
]


def _fetch(url: str, timeout: int = 15) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read().decode("utf-8", "replace")


def _unwrap_ddg_url(url: str) -> str:
    """A DuckDuckGo result link -> the real page URL. DDG wraps
    results as //duckduckgo.com/l/?uddg=<urlencoded page>; a plain
    link is returned as-is."""
    url = html.unescape(url or "").strip()
    if not url:
        return ""
    if url.startswith("//"):
        url = "https:" + url
    try:
        qs = urllib.parse.parse_qs(urllib.parse.urlparse(url).query)
        if "uddg" in qs:
            return urllib.parse.unquote(qs["uddg"][0])
    except Exception:
        pass
    return url


def search_ddg(query: str, fetcher=None) -> list:
    """DuckDuckGo HTML results for a query, in order: a list of
    (title, url, snippet). `fetcher` is a callable taking a URL and
    returning HTML (the tests pass a stub). Any failure returns [] —
    a failed search never fails the scan."""
    if not (query or "").strip():
        return []
    url = DDG_SEARCH_URL.format(urllib.parse.quote(query.strip()))
    try:
        page = fetcher(url) if fetcher is not None else _fetch(url)
    except Exception:
        return []
    if "bots use duckduckgo" in (page or "").lower():
        # DuckDuckGo is captcha-gating this network (seen 2026-11-29,
        # and it timed out from a server on Nov 28). Not an error and
        # not "no pair page" — say so on stderr, and let the caller
        # try the Tavily fallback instead of silently finding nothing.
        print("  DuckDuckGo returned a bot challenge for this network — "
              "search skipped, trying the next source.",
              file=sys.stderr)
        return []
    titles = [html.unescape(re.sub(r"<[^>]+>", "", m.group(2))).strip()
              for m in re.finditer(
                  r'class="result__a"[^>]*href="([^"]+)"[^>]*>(.*?)</a>',
                  page or "", re.S)]
    urls = [m.group(1) for m in re.finditer(
        r'class="result__a"[^>]*href="([^"]+)"[^>]*>(.*?)</a>',
        page or "", re.S)]
    snips = [html.unescape(re.sub(r"<[^>]+>", "", m.group(1))).strip()
             for m in re.finditer(
                 r'class="result__snippet"[^>]*>(.*?)</a>', page or "", re.S)]
    out = []
    for title, raw_url, snip in zip(titles, urls, snips):
        real = _unwrap_ddg_url(raw_url)
        if real:
            out.append((title, real, snip))
    return out


TAVILY_ENDPOINT = "https://api.tavily.com/search"


def search_tavily(query: str, api_key: str | None = None) -> list:
    """Tavily Search API results for a query, in order: a list of
    (title, url, snippet) from drugs.com only. Same shape as
    search_ddg, so the same guards apply. Keyless (no signup) or a
    free key (TAVILY_API_KEY in .env, 1,000 searches/month, no card)
    — same key as the Nov 28 medicine-lookup fix. Any failure
    returns [] — a failed search never fails the scan."""
    key = api_key or os.environ.get("TAVILY_API_KEY", "")
    payload = json.dumps({
        "query": query.strip(),
        "search_depth": "basic",  # 1 credit per search on the free plan
        "max_results": 5,
        "include_domains": ["drugs.com"],
    }).encode("utf-8")
    headers = {"Content-Type": "application/json",
               "User-Agent": USER_AGENT}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    else:
        headers["X-Tavily-Access-Mode"] = "keyless"
    request = urllib.request.Request(TAVILY_ENDPOINT, data=payload,
                                     headers=headers, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            body = json.loads(response.read().decode("utf-8"))
    except Exception as exc:  # HTTPError, URLError, timeout, bad JSON
        print(f"  Tavily search failed: {exc}", file=sys.stderr)
        return []
    out = []
    try:
        items = body.get("results", []) or []
    except AttributeError:
        return []
    for item in items:
        url = str(item.get("url") or "").strip()
        if not url or not _PAIR_PAGE_RE.match(url):
            # Tavily is already restricted to drugs.com, but only a
            # pair page (not the checker index or a single-drug page)
            # can carry a verdict — the same guard as parse_pair_verdict.
            continue
        out.append((str(item.get("title") or "").strip(), url,
                    str(item.get("content") or "").strip()))
    return out


def _names_drug(title: str, snippet: str, drug_a: str, drug_b: str) -> bool:
    """Both drugs named in the result (title or snippet, word
    boundaries) — so a result about the wrong pair cannot pass. The
    snippet usually names the generic too ("Nexium (esomeprazole)"),
    which is what makes this work when the page title uses a brand."""
    text = f"{title} {snippet}".lower()
    for name in (drug_a, drug_b):
        if not re.search(r"\b" + re.escape(name.lower()) + r"\b", text):
            return False
    return True


def parse_pair_verdict(title: str, url: str, snippet: str,
                       drug_a: str, drug_b: str):
    """One search result -> (severity, detail, source_url) or None.
    All three guards must hold: the URL is a Drugs.com pair page; the
    result names both drugs; the snippet states a verdict in
    Drugs.com's own words. Anything less is not a verdict."""
    real = _unwrap_ddg_url(url)
    if not _PAIR_PAGE_RE.match(real):
        return None
    if not _names_drug(title, snippet, drug_a, drug_b):
        return None
    for rx, severity in _VERDICT_RES:
        if rx.search(snippet or ""):
            return severity, (snippet or "").strip(), real
    return None


def live_verify_pair(a: str, b: str, searcher=None, tavily_searcher=None):
    """Search the internet for this pair's Drugs.com verdict. Returns
    a verdict dict (drug_a, drug_b, severity, mechanism, management,
    source) in the shape web_verify.store_in_db expects, or None.
    DuckDuckGo first (no key), Tavily second when DuckDuckGo finds
    nothing (captcha-gated or empty) — both under the same three
    guards in parse_pair_verdict. Never raises: any search or parse
    failure means no verdict, and the caller falls back to the LLM
    path."""
    query = f"{a} {b} drug interactions drugs.com"
    search = searcher or search_ddg
    try:
        results = search(query)
    except Exception:
        results = []
    for title, url, snippet in results or []:
        parsed = parse_pair_verdict(title, url, snippet, a, b)
        if parsed is None:
            continue
        severity, detail, source = parsed
        return {"drug_a": a, "drug_b": b, "severity": severity,
                "mechanism": detail, "management": "", "source": source,
                "confidence": "live search"}
    tavily = tavily_searcher or search_tavily
    try:
        results = tavily(query)
    except Exception:
        results = []
    for title, url, snippet in results or []:
        parsed = parse_pair_verdict(title, url, snippet, a, b)
        if parsed is None:
            continue
        severity, detail, source = parsed
        return {"drug_a": a, "drug_b": b, "severity": severity,
                "mechanism": detail, "management": "", "source": source,
                "confidence": "live search (tavily)"}
    return None


def main(argv=None, searcher=None, tavily_searcher=None) -> int:
    """One-command check: python live_search.py <drug_a> <drug_b>.
    Prints the verdict (or that none was found) — the quick way to
    tell whether the live search works from this machine before
    re-scanning a prescription."""
    import argparse

    ap = argparse.ArgumentParser(
        description="Search the internet for one pair's Drugs.com verdict.")
    ap.add_argument("drug_a", help="First drug, e.g. esomeprazole")
    ap.add_argument("drug_b", help="Second drug, e.g. azithromycin")
    args = ap.parse_args(argv)
    verdict = live_verify_pair(args.drug_a, args.drug_b,
                               searcher=searcher,
                               tavily_searcher=tavily_searcher)
    if verdict is None:
        print(f"No verdict found for {args.drug_a} + {args.drug_b} — "
              "pair stays Unknown.")
        return 1
    print(f"{verdict['severity']} — {verdict['source']}")
    print(f"{verdict['mechanism'][:300]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
