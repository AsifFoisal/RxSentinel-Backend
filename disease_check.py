#!/usr/bin/env python3
"""RxSentinel — disease ↔ medicine appropriateness check.

The user states a disease (Bangla or English) and gives medicine names
(or a photo the vision reader turns into names). For each medicine we
ground the judgement in OUR database:

  * resolve the brand/generic,
  * pull the generic monograph's `indications` text,
  * test whether the disease terms appear in that text.

Then the SAME OpenAI-compatible LLM (web_verify._make_client) is asked
to weigh the evidence and give a verdict per medicine plus a short
Bangla summary. Grounding rules are strict:

  - "not_indicated" means the monograph does NOT list the disease — it
    is missing evidence, NOT proof the medicine is wrong. The wording
    must say so.
  - "unknown" when we have no monograph for that medicine at all.
  - The LLM may never invent an indication; it only reasons over the
    evidence we pass.

Verdicts: suitable | partial | not_indicated | unknown.
The response always carries the standard disclaimer.
"""
from __future__ import annotations

import json
import re

DISCLAIMER = ("শুধু তথ্যের জন্য — এটি চিকিৎসা পরামর্শ নয়। "
              "ওষুধ বদলানোর আগে ফার্মাসিস্ট বা ডাক্তারকে জিজ্ঞেস করুন।")

VERDICTS = ("suitable", "partial", "not_indicated", "unknown")

SYSTEM_PROMPT = """You check whether medicines fit a disease, using ONLY
the evidence provided (disease name and each medicine's database
monograph `indications` excerpt). Rules:
- For each medicine give verdict "suitable" (its indications clearly
  cover the disease), "partial" (related/adjunct use only), 
  "not_indicated" (the indications text does NOT mention the disease —
  this means missing evidence, say exactly that, never say the
  medicine is dangerous or wrong), or "unknown" (no monograph data).
- NEVER invent indications, diseases, doses or mechanisms.
- Answer ONLY in Bangla for `summary` and each `reason` — no English
  verdict words like "suitable"; write "উপযুক্ত", "আংশিক", "উল্লেখ নেই",
  "তথ্য নেই" instead.
- `reason` must cite what the indications say, in one short sentence.
Reply with JSON ONLY:
{"verdict": "suitable|partial|not_indicated|unknown",
 "summary": "এক-দুই বাক্যের সারসংক্ষেপ",
 "items": [{"medicine": "<name>", "verdict": "...", "reason": "..."}]}
The overall `verdict` is the most restrictive item verdict when they
differ, except that mixed suitable/not_indicated gives "partial"."""

# Words too generic to count as disease evidence.
_STOP = {
    "the", "and", "for", "with", "disease", "diseases", "disorder",
    "syndrome", "condition", "infection", "রোগ", "ব্যাধি", "সমস্যা",
}


def _terms(disease: str) -> list[str]:
    """Disease terms for indication matching (>=4 chars, no stopwords)."""
    words = re.findall(r"[A-Za-z\u0980-\u09FF]{4,}", (disease or "").lower())
    return [w for w in dict.fromkeys(words) if w not in _STOP]


def _indications_mention(indications: str, terms: list[str]) -> bool | None:
    """True/False when we have text to judge, None when there is none."""
    text = str(indications or "").strip()
    if not text or not terms:
        return None
    low = text.lower()
    return any(t in low for t in terms)


def gather_evidence(drugdb, medicine_names: list[str]) -> list[dict]:
    """One evidence row per medicine: resolved title + indications + terms."""
    rows: list[dict] = []
    for name in medicine_names:
        name = str(name or "").strip()
        if not name:
            continue
        row = {"input": name, "title": None, "generic": None,
               "indications": "", "therapeutic_class": "",
               "found": False, "indication_hit": None}
        doc = None
        try:
            if drugdb is not None:
                brand = drugdb.resolve_brand(name)
                if brand:
                    row["title"] = brand.get("brand_name") or name
                    row["generic"] = brand.get("generic_title") or ""
                    gid = brand.get("generic_id")
                    if gid:
                        doc = drugdb.db.generics.find_one({"generic_id": gid}) \
                            or drugdb.db.generics.find_one({"_id": gid})
                    if doc is None and brand.get("generic_title"):
                        doc = drugdb.resolve_generic(
                            str(brand["generic_title"]).split(" + ")[0])
                    row["found"] = True
                else:
                    doc = drugdb.resolve_generic(name)
                    if doc:
                        row["title"] = doc.get("title") or name
                        row["generic"] = doc.get("title") or ""
                        row["found"] = True
        except Exception:
            doc = None
        if doc:
            row["indications"] = str(doc.get("indications") or "")
            row["therapeutic_class"] = str(doc.get("therapeutic_class") or "")
        rows.append(row)
    return rows


def _evidence_block(rows: list[dict], terms: list[str]) -> str:
    lines = []
    for r in rows:
        hit = _indications_mention(r["indications"], terms)
        r["indication_hit"] = hit
        state = ("mentions the disease" if hit is True
                 else "does NOT mention the disease" if hit is False
                 else "no indications data on file")
        excerpt = re.sub(r"\s+", " ", r["indications"])[:700]
        lines.append(
            f"- {r['input']} → {r['title'] or '?'}"
            + (f" (generic: {r['generic']})" if r["generic"] else "")
            + f"\n  indications excerpt: {excerpt or '(none)'}"
            + f"\n  database verdict on mention: {state}"
            + (f"\n  therapeutic class: {r['therapeutic_class']}"
               if r["therapeutic_class"] else ""))
    return "\n".join(lines)


def _fallback_verdicts(rows: list[dict]) -> dict:
    """Deterministic verdicts when no LLM is available: pure evidence."""
    items = []
    for r in rows:
        if r["indication_hit"] is True:
            v, why = "suitable", ("ডাটাবেজের ইন্ডিকেশনে এই রোগের উল্লেখ আছে।")
        elif r["indication_hit"] is False:
            v, why = "not_indicated", (
                "ডাটাবেজের ইন্ডিকেশনে এই রোগের উল্লেখ নেই — এর মানে "
                "প্রমাণ নেই, ওষুধটি ভুল বলে প্রমাণ নয়।")
        else:
            v, why = "unknown", "এই ওষুধের ইন্ডিকেশন তথ্য আমাদের ডেটাবেজে নেই।"
        items.append({"medicine": r["input"], "verdict": v, "reason": why})
    suits = [i for i in items if i["verdict"] == "suitable"]
    bad = [i for i in items if i["verdict"] == "not_indicated"]
    unk = [i for i in items if i["verdict"] == "unknown"]
    if items and len(suits) == len(items):
        overall = "suitable"
    elif items and len(bad) == len(items):
        overall = "not_indicated"
    elif len(unk) == len(items):
        overall = "unknown"
    elif not items:
        overall = "unknown"
    else:
        overall = "partial"
    summary = (f"{len(items)}টি ওষুধের তথ্য ডাটাবেজে দেখে যাচাই করা হয়েছে — "
               f"{len(suits)}টি রোগের ইন্ডিকেশনে মিলেছে, {len(bad)}টিতে "
               f"মেলেনি, {len(unk)}টির ডেটা নেই।")
    return {"verdict": overall, "summary": summary, "items": items,
            "engine": "database"}


def _english_terms(disease: str, client) -> list[str]:
    """English medical terms for a Bangla disease name.

    The medicine monographs are English, so a Bangla disease ("গ্যাস্ট্রিক
    আলসার") never matches them literally. One cheap LLM call turns the
    name into English terms; without a client (or on any failure) the
    caller falls back to the original text — the verdict then honestly
    degrades to "no mention", never a guess."""
    if not re.search(r"[ঀ-৿]", disease or ""):
        return []
    if client is None:
        return []
    try:
        reply = client.generate(
            "Translate this Bangla disease/condition name into 1-3 common "
            "English medical terms. Reply with JSON only: "
            '{"terms": ["...", "..."]}' + "\n\nDisease: " + disease)
        data = _parse_llm_json(reply) or {}
        terms = [str(t).strip().lower() for t in data.get("terms") or []
                 if str(t).strip()]
        return [t for t in terms if len(t) >= 3][:3]
    except (SystemExit, Exception):
        return []


def _parse_llm_json(text: str) -> dict | None:
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        return None
    try:
        data = json.loads(m.group(0))
    except ValueError:
        return None
    return data if isinstance(data, dict) else None


def check_disease(drugdb, disease: str, medicine_names: list[str],
                  client=None) -> dict:
    """The disease check. Returns
    {disease, medicines, verdict, summary, items, engine, disclaimer}.
    `client` defaults to the project's OpenAI-compatible LLM; without
    one (or on an unusable reply) the deterministic evidence verdicts
    are returned instead — never a made-up claim."""
    disease = str(disease or "").strip()
    names = [str(n).strip() for n in medicine_names if str(n).strip()]
    if not disease:
        raise ValueError("রোগের নাম লিখুন।")
    if not names:
        raise ValueError("অন্তত একটি ওষুধের নাম দিন, অথবা ছবি দিন।")
    terms = _terms(disease)
    if client is None:
        try:
            from web_verify import _make_client
            client = _make_client(None)
        except (SystemExit, Exception):
            client = None
    # Bangla disease -> English terms so the English monographs can be
    # matched at all.
    for extra in _english_terms(disease, client):
        if extra not in terms:
            terms.append(extra)
    rows = gather_evidence(drugdb, names)
    evidence = _evidence_block(rows, terms)
    result = _fallback_verdicts(rows)

    if client is None:
        return {**result, "disease": disease, "medicines": names,
                "disclaimer": DISCLAIMER}
    prompt = (f"{SYSTEM_PROMPT}\n\nDisease: {disease}\n"
              f"Medicines and database evidence:\n{evidence}\n\n"
              f"Give the JSON now.")
    try:
        reply = client.generate(prompt)
        data = _parse_llm_json(reply)
    except (SystemExit, Exception):
        data = None
    if data is None:
        return {**result, "disease": disease, "medicines": names,
                "disclaimer": DISCLAIMER, "ai": False}

    # Merge the LLM's verdicts onto OUR evidence rows; anything the
    # model gets wrong (invented medicine, invalid verdict, claiming an
    # unlisted indication is fine) falls back to the evidence verdict.
    by_input = {i["medicine"].strip().lower(): i for i in result["items"]}
    items = []
    for row in rows:
        base = by_input.get(row["input"].lower())
        item = dict(base) if base else {
            "medicine": row["input"], "verdict": "unknown",
            "reason": "তথ্য নেই।"}
        items.append(item)
    for got in data.get("items") or []:
        if not isinstance(got, dict):
            continue
        key = str(got.get("medicine") or "").strip().lower()
        target = next((i for i in items
                       if i["medicine"].strip().lower() == key), None)
        if target is None:
            continue
        verdict = str(got.get("verdict") or "").strip().lower()
        if verdict not in VERDICTS:
            continue
        # The database evidence is the anchor — the model may refine
        # wording, never contradict it:
        #   no monograph      -> only "unknown"
        #   no mention in text-> "suitable" is impossible
        #   text mentions it  -> "not_indicated" is impossible
        row = next(r for r in rows
                   if r["input"].strip().lower() == key)
        hit = row["indication_hit"]
        if hit is None and verdict != "unknown":
            continue
        if verdict == "suitable" and hit is not True:
            continue
        if verdict == "not_indicated" and hit is True:
            continue
        target["verdict"] = verdict
        reason = str(got.get("reason") or "").strip()
        if reason:
            target["reason"] = reason
    # Overall verdict is computed from the FINAL item verdicts, not
    # taken from the model (it must match what the cards show).
    final = [i["verdict"] for i in items]
    if final and all(v == "suitable" for v in final):
        overall = "suitable"
    elif final and all(v == "not_indicated" for v in final):
        overall = "not_indicated"
    elif final and all(v == "unknown" for v in final):
        overall = "unknown"
    elif not final:
        overall = result["verdict"]
    else:
        overall = "partial"
    summary = str(data.get("summary") or "").strip() or result["summary"]
    return {"disease": disease, "medicines": names, "verdict": overall,
            "summary": summary, "items": items, "engine": "ai+database",
            "ai": True, "disclaimer": DISCLAIMER}
