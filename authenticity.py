#!/usr/bin/env python3
"""RxSentinel — packaging authenticity & batch/recall verification.

This is the honest version of the "authenticity" spec item. We do NOT
have a batch registry (no authority publishes one for BD packs), so we
never claim a batch is genuine. What we CAN verify from real data:

  1. Brand on the pack exists in our verified medicine database.
     (A brand that resolves only through a web draft stays
     "web-unverified" — reported by the caller's provenance, not here.)
  2. Manufacturer printed on the pack matches the brand's recorded
     company (normalised; a mismatch is a Warning — possible
     counterfeit, repackaging, or a misprint).
  3. Strength printed on the pack matches one of the brand's recorded
     strengths (a mismatch is a Warning — wrong product display).
  4. Batch number is structurally plausible (ASCII alphanumeric,
     3-24 chars). This is a FORMAT check only, never a authenticity
     verdict.
  5. Recalls / safety notices: the `recalls` collection is queried for
     the brand or any of its ingredients. A hit is High and carries
     the notice's own reason/source/date. When the collection is empty
     (or absent) the check is reported as NOT CHECKED in coverage —
     never as "clear".

Findings use the same dict shape as safety_engine so the Bangla UI
renders them without special-casing. Codes:
  company_mismatch (Warning), strength_mismatch (Warning),
  batch_format_unusual (Warning), recall_match (High).
"""
from __future__ import annotations

import re

_BATCH_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9\-\/.]{2,23}$")

# Company comparison: strip legal suffixes and punctuation so
# "Beximco Pharmaceuticals Ltd." == "BEXIMCO PHARMACEUTICALS LIMITED".
_COMPANY_NOISE = re.compile(
    r"\b(ltd|limited|plc|pvt|private|co|company|inc|llc|industries|"
    r"pharmaceuticals?|pharma|pharmaceutical)\b\.?", re.I)
_NON_ALNUM = re.compile(r"[^a-z0-9 ]+")


def _norm_company(name: object) -> str:
    s = str(name or "").lower()
    s = _NON_ALNUM.sub(" ", s)
    s = _COMPANY_NOISE.sub(" ", s)
    return re.sub(r"\s+", " ", s).strip()


def _norm_strength_parts(med: dict) -> list[str]:
    parts = [str(p).lower().replace(" ", "") for p in med.get("strength_parts") or []]
    if not parts and med.get("strength"):
        parts = [str(med["strength"]).lower().replace(" ", "")]
    return parts


def _recall_docs(db, brand: str, ingredients: list[str]) -> list[dict]:
    """Recall rows matching this brand or any of its ingredients.

    Tolerates a missing collection / mongomock / a plain list. Matching
    is case-insensitive on brand_name or an ingredients array entry.
    """
    if db is None:
        return []
    coll = getattr(db, "recalls", None)
    if coll is None:
        return []
    docs: list[dict] = []
    try:
        brand_docs = coll.find(
            {"brand_name": {"$regex": f"^{re.escape(brand)}$", "$options": "i"}})
        docs.extend(list(brand_docs or []))
    except Exception:
        pass
    for ing in ingredients:
        try:
            docs.extend(list(coll.find(
                {"ingredients": {"$regex": f"^{re.escape(ing)}$", "$options": "i"}}
            ) or []))
        except Exception:
            continue
    # Dedupe by (brand, reason)
    seen, out = set(), []
    for d in docs:
        key = (str(d.get("brand_name") or "").lower(),
               str(d.get("reason") or d.get("detail") or "").lower())
        if key in seen:
            continue
        seen.add(key)
        out.append(d)
    return out


def _recalls_available(db) -> bool:
    if db is None:
        return False
    coll = getattr(db, "recalls", None)
    if coll is None:
        return False
    try:
        return bool(coll.find_one({}) or coll.count_documents({}) > 0)
    except Exception:
        return False


def check_authenticity(drugdb, medicines: list[dict]) -> tuple[list[dict], dict]:
    """Verify packaging claims against our database and recall notices.

    Returns (findings, coverage). Never raises: any lookup failure
    degrades to "not checked" in coverage. `medicines` are the raw
    medicine dicts from a scan (brand/generic/strength_parts/
    strength/company/batch)."""
    findings: list[dict] = []
    checked = 0
    batch_checked = 0
    recall_hits = 0
    db = getattr(drugdb, "db", None)
    recalls_ok = _recalls_available(db)
    for med in medicines:
        label = (med.get("brand") or med.get("generic") or med.get("name") or "?")
        # Structured strength from the vision read, when present.
        company = str(med.get("company") or "").strip()
        batch = str(med.get("batch") or "").strip()
        doc = None
        try:
            if med.get("brand"):
                doc = drugdb.resolve_brand(str(med["brand"]))
            if doc is None and med.get("generic"):
                doc = drugdb.resolve_generic(str(med["generic"]))
        except Exception:
            doc = None

        if doc is not None:
            checked += 1
            # 1) Manufacturer match.
            db_company = str(doc.get("company") or "").strip()
            # Only compare when the pack value really looks like a
            # manufacturer name — composition text ("Cefixime USP")
            # mis-read as a company must not fake a mismatch.
            looks_like_company = bool(company) and not re.search(
                r"(usp|bp|ip|mg|ml|mcg|iu|tablet|capsule|suspension|"
                r"powder|syrup|ointment|cream|injection|drops|extract)",
                company, re.I)
            if looks_like_company and db_company:
                a, b = _norm_company(company), _norm_company(db_company)
                if a and b and a not in b and b not in a:
                    findings.append({
                        "code": "company_mismatch", "severity": "Warning",
                        "medicine": label, "spoken": company,
                        "database": db_company,
                        "title": f"Manufacturer does not match: {label}",
                        "detail": (f"The pack says '{company}', but our database records "
                                   f"'{db_company}' for {label}. That can mean a "
                                   f"counterfeit, a repack, or a misprint — check the "
                                   f"source before trusting this pack."),
                        "action": "Buy from a licensed pharmacy; ask the pharmacist to verify the pack.",
                    })
            # 2) Strength match (only when both sides are comparable).
            spoken = _norm_strength_parts(med)
            db_parts = [str(p).lower().replace(" ", "")
                        for p in doc.get("strength_parts") or []]
            if spoken and db_parts and not any(
                    any(sp.startswith(dp) or dp.startswith(sp) for dp in db_parts)
                    for sp in spoken):
                findings.append({
                    "code": "strength_mismatch", "severity": "Warning",
                    "medicine": label, "spoken": ", ".join(spoken),
                    "database": ", ".join(db_parts),
                    "title": f"Strength does not match: {label}",
                    "detail": (f"The pack shows {', '.join(spoken)}, but our database "
                               f"records {label} at {', '.join(db_parts)}. Confirm the "
                               f"pack with the pharmacy before use."),
                    "action": "Check the pack's printed strength with your pharmacist.",
                })
        # 3) Batch format (never an authenticity verdict).
        if batch:
            batch_checked += 1
            if not _BATCH_RE.match(batch):
                findings.append({
                    "code": "batch_format_unusual", "severity": "Warning",
                    "medicine": label, "batch": batch,
                    "title": f"Batch number looks unusual: {label}",
                    "detail": (f"The batch value '{batch}' does not look like a normally "
                               f"printed batch number. We cannot verify batches against "
                               f"a registry — check the pack at the pharmacy."),
                    "action": "Ask the pharmacist to verify the batch on the pack.",
                })
        # 4) Recall / safety-notice match.
        ingredients = [str(i) for i in med.get("ingredients") or []]
        if not ingredients and doc is not None:
            ingredients = [str(i) for i in doc.get("ingredients") or []]
        for notice in _recall_docs(db, str(med.get("brand") or ""), ingredients)[:3]:
            recall_hits += 1
            reason = (notice.get("reason") or notice.get("detail")
                      or "safety notice on file")
            source = notice.get("source") or ""
            when = notice.get("date") or notice.get("notice_date") or ""
            findings.append({
                "code": "recall_match", "severity": "High",
                "medicine": label,
                "title": f"Safety notice on file: {label}",
                "detail": (f"{reason}"
                           + (f" (notice dated {when})" if when else "")
                           + (f" — source: {source}" if source else "")
                           + " Do not use this pack until the notice is checked."),
                "action": "Return the pack to the pharmacy and check official notices.",
                **({"source": source} if source else {}),
            })
    coverage = {
        "authenticity_checked": checked,
        "batch_format_checked": batch_checked,
        "recalls_checked": recalls_ok,
        "recall_hits": recall_hits,
    }
    return findings, coverage
