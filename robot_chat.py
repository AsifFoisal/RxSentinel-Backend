#!/usr/bin/env python3
"""RxSentinel — homepage robot assistant chat.

The floating robot on the landing page talks here. Unlike /api/chat
(which explains ONE scan's report), this answers general medicine
questions grounded in two live sources, using the SAME
OpenAI-compatible LLM as web_verify / doc_chat (_make_client):

  1. Our MongoDB (brands / generics / interactions / aliases via
     DrugDB) — brand, generic and interaction lookups spun out of
     the user's question.
  2. The internet — MedEx (search_medex) for Bangladeshi brands and
     DuckDuckGo/Tavily (live_search) for everything else. Search
     failures degrade to DB-only, never to an error.

Grounding rules mirror doc_chat: simple Bangla, never invent a
severity, never call anything "safe" beyond what the data says,
cite sources, end with the standard disclaimer. The reply carries
a `sources` list (DB vs web labelled by the UI) and a `grounding`
summary so the frontend can show where the answer came from.

No scan context is needed — the robot lives on the homepage.
"""
from __future__ import annotations

import os
import re
import sys

DISCLAIMER = ("শুধু তথ্যের জন্য — এটি চিকিৎসা পরামর্শ নয়। "
              "ওষুধ বদলানোর আগে ফার্মাসিস্ট বা ডাক্তারকে জিজ্ঞেস করুন।")

ROBOT_SYSTEM = """You are the RxSentinel robot assistant — a friendly
medicine-safety helper on the RxSentinel homepage. Answer the user's
question in simple Bangla, short and to the point, using ONLY the
grounded facts below (our medicine database and/or live web search
results). Rules:
- Our database facts outrank web snippets when they disagree; say
  so when they do.
- NEVER invent ingredients, doses, severities or prices. If neither
  source answers the question, say so plainly and suggest asking a
  pharmacist or doctor.
- NEVER call a medicine combination "safe": a missing interaction
  record means NOT CHECKED. Only repeat a severity (Major/Moderate/
  Minor/None) when the database states it, with its source.
- Prices in the database are dated snapshots, never live — if you
  mention a price, say it is the database snapshot price and give
  its date.
- Do NOT write citation tags like [database: ...] or [web: ...] in
  your answer — the UI shows sources separately below your reply.
  Just answer naturally.
- You may explain how RxSentinel works (scan a prescription or pack,
  duplicate-ingredient / interaction / dose / expiry checks,
  prescription-vs-dispensed reconciliation, admin review queue).
End your answer with this exact line:
""" + DISCLAIMER

_MONOGRAPH_FIELDS = (
    ("indications", "Indications"),
    ("dosage_administration", "Dosage"),
    ("interaction", "Interaction"),
    ("side_effects", "Side effects"),
    ("pregnancy_lactation", "Pregnancy/lactation"),
    ("storage_conditions", "Storage"),
)

# Words that are never medicine names — stripped before DB/web lookup
# so "Napa ki kaj kore?" does not search for "ki kaj kore".
_QUESTION_WORDS = {
    "ki", "k", "kore", "korte", "hobe", "hobe?", "কি", "করে",
    "খেলে", "খাওয়া", "খাওয়া", "যাবে", "যায়", "যায়", "হয়", "হয়",
    "কাজ", "উপকার", "ভালো", "খারাপ", "নিরাপদ", "safe", "dangerous",
    "the", "a", "an", "is", "are", "does", "do", "can", "i", "take",
    "with", "and", "or", "what", "about", "for", "use", "used",
    "medicine", "drug", "tablet", "capsule", "syrup",
    "eik", "ei", "akhane", "এই", "ওই", "আমার", "আপনি",
    "একসাথে", "সাথে", "খেতে", "দেওয়া", "দেওয়া",
}


def _candidate_terms(question: str) -> list[str]:
    """Likely medicine/ingredient names from a Bangla/English question.

    Everything after dropping question words and punctuation, in
    order, longest-first-ish: full phrase, then 2-grams, then singles.
    Bounded (<=8 terms) — each term costs at most a DB probe."""
    text = (question or "").strip()
    if not text:
        return []
    cleaned = re.sub(r"[?।,!;:\"'()\[\]{}<>*`]", " ", text)
    tokens = [t for t in cleaned.split()
              if t.lower() not in _QUESTION_WORDS and len(t) > 1]
    terms: list[str] = []

    def add(t: str) -> None:
        t = t.strip()
        if t and t not in terms and len(terms) < 8:
            terms.append(t)

    if tokens:
        add(" ".join(tokens))
    for n in (3, 2):
        for i in range(len(tokens) - n + 1):
            add(" ".join(tokens[i:i + n]))
    for t in tokens:
        add(t)
    return terms


def _clip(text: object, limit: int = 700) -> str:
    s = re.sub(r"\s+", " ", str(text or "")).strip()
    return s if len(s) <= limit else s[:limit].rstrip() + "…"


def _db_facts(question: str, drugdb) -> tuple[list[dict], list[str]]:
    """(documents, brand/generic terms found) from MongoDB.

    documents: {id, text, metadata{source}} for the prompt/sources.
    Terms found are returned so interaction pairs can be probed."""
    docs: list[dict] = []
    found: list[str] = []
    if drugdb is None:
        return docs, found
    for term in _candidate_terms(question)[:6]:
        brand = None
        try:
            brand = drugdb.resolve_brand(term)
        except Exception:
            brand = None
        if brand:
            name = brand.get("brand_name") or term
            lines = [
                f"Brand: {name}",
                f"Generic: {brand.get('generic_title') or '?'}",
                f"Ingredients: {', '.join(str(i) for i in brand.get('ingredients') or []) or '?'}",
                f"Strength parts: {', '.join(str(i) for i in brand.get('strength_parts') or []) or '?'}",
                f"Dosage form: {brand.get('dosage_form') or '?'}",
                f"Company: {brand.get('company') or '?'}",
            ]
            if brand.get("pack_price_bdt"):
                lines.append(
                    f"Snapshot pack price: {brand['pack_price_bdt']} BDT "
                    f"(as of {brand.get('price_as_of') or '?'})")
            if brand.get("medex_url"):
                lines.append(f"MedEx: {brand['medex_url']}")
            docs.append({
                "id": f"db-brand-{len(docs)}",
                "text": "\n".join(lines),
                "metadata": {"source": f"database: brand {name}"},
            })
            if name not in found:
                found.append(str(name))
            # Generic monograph for this brand.
            generic_doc = None
            gid = brand.get("generic_id")
            if gid:
                generic_doc = drugdb.db.generics.find_one({"generic_id": gid}) \
                    or drugdb.db.generics.find_one({"_id": gid})
            if generic_doc is None and brand.get("generic_title"):
                try:
                    generic_doc = drugdb.resolve_generic(
                        str(brand["generic_title"]).split(" + ")[0])
                except Exception:
                    generic_doc = None
            if generic_doc:
                title = generic_doc.get("title") or brand.get("generic_title") or name
                body = [f"Monograph — {title}"]
                for field, label in _MONOGRAPH_FIELDS:
                    val = generic_doc.get(field)
                    if val:
                        body.append(f"{label}: {_clip(val, 450)}")
                docs.append({
                    "id": f"db-generic-{len(docs)}",
                    "text": "\n".join(body),
                    "metadata": {"source": f"database: generic {title}"},
                })
            continue
        generic = None
        try:
            generic = drugdb.resolve_generic(term)
        except Exception:
            generic = None
        if generic:
            title = generic.get("title") or term
            body = [f"Generic: {title}",
                    f"Ingredients: {', '.join(str(i) for i in generic.get('ingredients') or []) or '?'}"]
            for field, label in _MONOGRAPH_FIELDS:
                val = generic.get(field)
                if val:
                    body.append(f"{label}: {_clip(val, 450)}")
            docs.append({
                "id": f"db-generic-{len(docs)}",
                "text": "\n".join(body),
                "metadata": {"source": f"database: generic {title}"},
            })
            if title not in found:
                found.append(str(title))
    # Interaction pairs among found terms (brands resolve to their
    # ingredients inside the engine; here probe ingredient names).
    ingredients: list[str] = []
    for term in found:
        try:
            b = drugdb.resolve_brand(term)
            if b:
                for ing in b.get("ingredients") or []:
                    if str(ing) not in ingredients:
                        ingredients.append(str(ing))
                continue
            g = drugdb.resolve_generic(term)
            if g:
                for ing in g.get("ingredients") or []:
                    if str(ing) not in ingredients:
                        ingredients.append(str(ing))
        except Exception:
            continue
    for i in range(len(ingredients)):
        for j in range(i + 1, len(ingredients)):
            try:
                doc = drugdb.find_interaction(ingredients[i], ingredients[j])
            except Exception:
                doc = None
            if doc:
                docs.append({
                    "id": f"db-interaction-{len(docs)}",
                    "text": (f"Interaction {ingredients[i]} + {ingredients[j]}: "
                             f"severity {doc.get('severity') or '?'} — "
                             f"{_clip(doc.get('detail') or doc.get('description') or '', 450)}"),
                    "metadata": {"source": "database: DDInter interaction"},
                })
    return docs, found


def _web_facts(question: str, terms: list[str]) -> list[dict]:
    """Live web grounding: MedEx for the question terms, then a
    DuckDuckGo/Tavily search of the most specific term. Never raises."""
    docs: list[dict] = []
    try:
        from medex_search import search_medex
    except Exception:
        search_medex = None
    if search_medex is not None:
        for term in terms[:3]:
            try:
                names = search_medex(term)
            except Exception:
                names = []
            for name in names[:3]:
                docs.append({
                    "id": f"web-medex-{len(docs)}",
                    "text": f"MedEx lists '{name}' (for search: {term}).",
                    "metadata": {"source": f"web: MedEx search for {term}"},
                })
            if docs:
                break
    try:
        from live_search import search_ddg, search_tavily
    except Exception:
        return docs
    query_term = terms[0] if terms else (question or "").strip()
    if not query_term:
        return docs
    results = []
    try:
        results = search_ddg(f"{query_term} medicine Bangladesh")
    except Exception:
        results = []
    if not results:
        try:
            results = search_tavily(f"{query_term} medicine Bangladesh")
        except Exception:
            results = []
    for title, url, snippet in results[:4]:
        docs.append({
            "id": f"web-search-{len(docs)}",
            "text": f"{title} — {_clip(snippet, 500)} ({url})",
            "metadata": {"source": f"web: {title}"},
        })
    return docs


def answer_robot_question(messages: list[dict], drugdb=None,
                          client=None, db_facts_fn=None,
                          web_facts_fn=None) -> dict:
    """Answer one robot-chat turn. `messages` is the wire history
    ({role, content}[]); the last user message is the question.

    Returns {answer, sources, grounding{db, web, terms}} where
    sources are the grounded documents actually used (empty when
    neither source answered — the LLM must then say so). Raises
    RuntimeError when no usable reply can be produced; the API
    turns that into a 503, never a made-up answer."""
    history = [m for m in (messages or [])
               if isinstance(m, dict) and m.get("content")]
    question = ""
    for m in reversed(history):
        if m.get("role") == "user":
            question = str(m["content"]).strip()
            break
    if not question:
        raise RuntimeError("রোবটকে কোনো প্রশ্ন করা হয়নি।")

    terms = _candidate_terms(question)
    db_fn = db_facts_fn or _db_facts
    web_fn = web_facts_fn or _web_facts
    try:
        db_docs, found_terms = db_fn(question, drugdb)
    except Exception as exc:  # DB down must not kill the robot
        print(f"Robot chat: DB grounding failed ({exc})", file=sys.stderr)
        db_docs, found_terms = [], []
    try:
        web_docs = web_fn(question, terms)
    except Exception as exc:
        print(f"Robot chat: web grounding failed ({exc})", file=sys.stderr)
        web_docs = []

    documents = db_docs + web_docs
    grounding = {"db": len(db_docs) > 0, "web": len(web_docs) > 0,
                 "terms": found_terms or terms[:3]}
    facts = "\n\n".join(
        f"[{d['metadata'].get('source', d['id'])}]\n{d['text']}"
        for d in documents) or (
        "(No database or web facts were found for this question.)")

    convo = "\n".join(
        f"{'User' if m.get('role') == 'user' else 'Robot'}: {m['content']}"
        for m in history[-8:])
    prompt = (
        f"{ROBOT_SYSTEM}\n\nGROUNDED FACTS:\n{facts}\n\n"
        f"CONVERSATION:\n{convo}\n\n"
        f"Answer the last user question now, in simple Bangla. "
        f"End your answer with the disclaimer line exactly as written "
        f"in the system rules.")

    if client is None:
        from web_verify import _make_client
        client = _make_client(None)
    try:
        answer = client.generate(prompt)
    except SystemExit:
        raise
    except Exception as exc:
        raise RuntimeError(f"Robot LLM unavailable: {exc}") from exc
    if not (answer or "").strip():
        raise RuntimeError("রোবট উত্তর তৈরি করতে পারেনি। আবার চেষ্টা করুন।")
    answer = answer.strip()
    if DISCLAIMER not in answer:
        answer = f"{answer}\n\n{DISCLAIMER}"
    return {
        "answer": answer,
        "sources": [
            {"id": d["id"], "source": d["metadata"].get("source", d["id"]),
             "text": d["text"][:500]} for d in documents],
        "grounding": grounding,
    }
