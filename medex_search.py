"""RxSentinel — MedEx search for correcting misread brand names.

When a scanned name cannot be grounded, the corrector (see
intake.correct_name) asks MedEx — the Bangladeshi medicine index —
what it returns for that name. MedEx search is a plain prefix search
(`?search=`), server-rendered, so a single stdlib-urllib GET reads
it; no browser, no key. Verified 2026-11-29: searching "Ecospirin"
returns "Ecosprin 75 mg" (a late slip is corrected), while "Tredosil"
returns only "Tre*" brands across two pages — an early slip is NOT
corrected, because the wrong letter is the 2nd one and the prefix
breaks. That is why the local DB match runs first (intake.correct_name)
and MedEx second.

MedEx is a best-effort source: any fetch or parse failure returns []
and the scan continues with the name as read. One request per
unresolved name, never bulk.
"""

import re
import urllib.parse
import urllib.request

MEDEX_SEARCH_URL = "https://medex.com.bd/search?search={}"
USER_AGENT = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
              "AppleWebKit/537.36 (KHTML, like Gecko) "
              "Chrome/120.0 Safari/537.36")


def _fetch(url: str, timeout: int = 8) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read().decode("utf-8", "replace")


def _brand_from_title(title: str) -> str:
    """A search-result title -> the brand name:
    'Ecosprin Plus 75 mg+75 mg (Tablet)' -> 'Ecosprin Plus',
    'Tridosil 500 mg (Tablet)' -> 'Tridosil'. The brand is the leading
    words before the first strength token (a token starting with a
    digit); a trailing dosage-form note in brackets is dropped first."""
    title = re.sub(r"\s*\([^)]*\)\s*$", "", title.strip())
    title = re.sub(r"\s+", " ", title)
    words = []
    for w in title.split(" "):
        if w and w[0].isdigit():
            break
        words.append(w)
    return " ".join(words)


def search_medex(name: str, fetcher=None) -> list[str]:
    """Brand names MedEx returns for a search, in result order.
    `fetcher` is a callable taking a URL and returning HTML (the tests
    pass a stub; production uses a plain urllib GET). Any failure
    returns [] — a failed search never fails the scan."""
    if not (name or "").strip():
        return []
    url = MEDEX_SEARCH_URL.format(urllib.parse.quote(name.strip()))
    try:
        html = fetcher(url) if fetcher is not None else _fetch(url)
    except Exception:
        return []
    names: list[str] = []
    for m in re.finditer(
            r'search-result-title.*?href="[^"]*/brands/[^"]*"[^>]*>([^<]+)</a>',
            html or "", re.S):
        brand = _brand_from_title(m.group(1))
        if brand and brand not in names:
            names.append(brand)
    return names
