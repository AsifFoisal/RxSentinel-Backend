#!/usr/bin/env python3
"""RxSentinel — Phase 4: FastAPI backend (port 8000).

Endpoints (see PHASE4_SPEC.md §2, PHASE5_SPEC.md §2):
    GET  /api/health
    POST /api/scan      — multipart image; returns {prescription, report, provenance}
    POST /api/reconcile — {prescription, dispensed} -> reconciliation report
    GET  /api/admin/medicine-requests?status=pending|approved|rejected
    POST /api/admin/medicine-requests/{id}/approve
    POST /api/admin/medicine-requests/{id}/reject
    POST /api/chat      — {messages, context} -> {answer, sources}

Scan flow (§3): the upload is saved under backend/uploads/, run
through intake.run_intake, and for each needs_confirmation brand a
web lookup (lookup_medicine.lookup_brand + verify_source) is tried.
A composition that passes BOTH is used for THIS assessment only
(safety_engine.expand_medicine's explicit-ingredients path), labelled
provenance "web-unverified" with its source URL, and upserted into
the `medicine_requests` review queue (one pending request per brand,
case-insensitive). Anything unverifiable stays in needs_confirmation
— never invented. Database-resolved medicines get provenance
"database".

Admin endpoints need header X-Admin-Password matching ADMIN_PASSWORD
from .env. This is demo-grade protection for a course project, not
production auth: a single shared password, no per-user accounts, no
rate limiting. It fails closed (401) when ADMIN_PASSWORD is unset.

Errors are always {"detail": "..."} with a proper HTTP status, never
a stack trace. No scan persistence: /api/chat takes back exactly
what /api/scan returned.

Run from backend/ (Windows PowerShell — see PHASE4_RUN.md):
    uvicorn api:app --port 8000
"""
from __future__ import annotations

import os
import re
import sys
import uuid
from datetime import datetime, timezone
from functools import partial
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from add_medicine import add_entry, validate_entry
from disease_check import check_disease
from doc_chat import answer_question
from intake import correct_name, run_intake
from lookup_medicine import lookup_brand, verify_source
from reconcile import reconcile
from robot_chat import answer_robot_question
from safety_engine import (
    DrugDB, assess, check_expiry, indications_for, load_max_doses,
)
from web_verify import _load_dotenv, web_verify_pair

DISCLAIMER = ("শুধু তথ্যের জন্য — এটি চিকিৎসা পরামর্শ নয়। "
              "ওষুধ বদলানোর আগে ফার্মাসিস্ট বা ডাক্তারকে জিজ্ঞেস করুন।")

BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "uploads"
REQUESTS_STATUSES = ("pending", "approved", "rejected")

app = FastAPI(title="RxSentinel API")
# CORS: local dev (any localhost / 127.0.0.1 port + private-LAN) plus
# production. The old list allowed exactly http://localhost:3000, so a
# dev server on :3001 or an http://127.0.0.1:3000 tab got a 400 on the
# CORS preflight (OPTIONS) and the browser never sent the real POST.
# A JSON POST preflights; the multipart /api/scan upload does not,
# which is why only the JSON endpoints (reconcile, chat) hit this.
# Production origins: set CORS_ORIGINS on the host (comma-separated
# exact origins, e.g. https://your-app.vercel.app); *.vercel.app
# preview/production domains are also allowed by regex.
_extra_origins = [o.strip() for o in
                   os.environ.get("CORS_ORIGINS", "").split(",") if o.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_extra_origins,
    allow_origin_regex=(
        r"http://(localhost|127\.0\.0\.1|192\.168\.\d+\.\d+|10\.\d+\.\d+\.\d+)(:\d+)?"
        r"|https://([a-z0-9-]+\.)*vercel\.app"
    ),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ------------------------------------------------------------------ DB deps
def get_db():
    """MongoDB database handle (MONGO_URI / MONGO_DB from .env).
    Overridden by tests via app.dependency_overrides."""
    _load_dotenv()
    uri = os.environ.get("MONGO_URI", "mongodb://127.0.0.1:27017")
    name = os.environ.get("MONGO_DB", "rxsentinel")
    try:
        from pymongo import MongoClient
        client = MongoClient(uri, serverSelectionTimeoutMS=5000)
        client.admin.command("ping")
        return client[name]
    except Exception as exc:
        raise HTTPException(status_code=503,
                            detail=f"MongoDB unavailable: {exc}")


def get_drugdb(db=Depends(get_db)) -> DrugDB:
    return DrugDB(db)


# ------------------------------------------------------------------ admin auth
def _admin_password() -> str:
    _load_dotenv()
    return os.environ.get("ADMIN_PASSWORD", "").strip()


def _require_admin(x_admin_password: str | None = Header(default=None)):
    """Demo-grade admin check: fail closed with 401 when the password
    is unset in .env or the header does not match it."""
    expected = _admin_password()
    if not expected or not x_admin_password or x_admin_password != expected:
        raise HTTPException(status_code=401,
                            detail="Admin password required.")
    return True


# ------------------------------------------------------------------ helpers
def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _serialize_request(doc: dict) -> dict:
    out = {
        "id": str(doc.get("_id", "")),
        "brand": doc.get("brand", ""),
        "generic_title": doc.get("generic_title", ""),
        "ingredients": list(doc.get("ingredients") or []),
        "strength_parts": list(doc.get("strength_parts") or []),
        "dosage_form": doc.get("dosage_form", ""),
        "company": doc.get("company", ""),
        "source": doc.get("source", ""),
        "source_verified": bool(doc.get("source_verified", False)),
        "scan_count": int(doc.get("scan_count", 0) or 0),
        "first_seen": doc.get("first_seen", ""),
        "last_seen": doc.get("last_seen", ""),
        "status": doc.get("status", "pending"),
    }
    if doc.get("reason"):
        out["reason"] = doc["reason"]
    return out


def _find_request(coll, request_id: str):
    """Find one medicine_requests doc by id — works for ObjectId ids
    (real MongoDB) and plain-string ids (test stubs)."""
    doc = coll.find_one({"_id": request_id})
    if doc is not None:
        return doc
    try:
        from bson import ObjectId
        oid = ObjectId(request_id)
    except Exception:
        return None
    return coll.find_one({"_id": oid})


def _upsert_medicine_request(db, draft: dict, source_verified: bool) -> None:
    """One pending request per brand (case-insensitive brand_key).
    A repeat scan of a pending brand bumps scan_count/last_seen and
    refreshes the composition/source; otherwise a fresh pending doc
    is inserted (a later scan may re-open a fresh request after a
    rejection — a rejection is about that data, not a ban)."""
    coll = getattr(db, "medicine_requests", None)
    if coll is None:
        return
    brand = str(draft.get("brand") or "").strip()
    brand_key = brand.lower()
    now = _now_iso()
    existing = coll.find_one({"brand_key": brand_key})
    if existing is not None and existing.get("status") == "pending":
        coll.update_one(
            {"brand_key": brand_key},
            {"$set": {
                "brand": brand,
                "generic_title": draft.get("generic_title", ""),
                "ingredients": list(draft.get("ingredients") or []),
                "strength_parts": list(draft.get("strength_parts") or []),
                "dosage_form": draft.get("dosage_form", ""),
                "company": draft.get("company", ""),
                "source": draft.get("source", ""),
                "source_verified": bool(source_verified),
                "scan_count": int(existing.get("scan_count", 0) or 0) + 1,
                "last_seen": now,
            }})
        return
    doc = {
        "brand": brand,
        "brand_key": brand_key,
        "generic_title": draft.get("generic_title", ""),
        "ingredients": list(draft.get("ingredients") or []),
        "strength_parts": list(draft.get("strength_parts") or []),
        "dosage_form": draft.get("dosage_form", ""),
        "company": draft.get("company", ""),
        "source": draft.get("source", ""),
        "source_verified": bool(source_verified),
        "verified_via": "verify_source",
        "scan_count": 1,
        "first_seen": now,
        "last_seen": now,
        "status": "pending",
    }
    if hasattr(coll, "insert_one"):
        coll.insert_one(doc)
    else:  # pragma: no cover - pymongo always has insert_one
        coll.update_one({"brand_key": brand_key}, {"$set": doc}, upsert=True)


def _resolve_unconfirmed(prescription: dict, db) -> None:
    """Try the web lookup for each needs_confirmation item. A brand
    whose composition passes lookup + source-page check moves into
    medicines[] with provenance "web-unverified" for this assessment
    only, and upserts its review-queue record. Anything else stays
    in needs_confirmation — never invented."""
    remaining = []
    for item in prescription.get("needs_confirmation") or []:
        name = (item.get("brand") or item.get("name") or "").strip()
        if not name:
            remaining.append(item)
            continue
        try:
            draft = lookup_brand(name)
        except Exception:
            draft = None
        if not draft:
            remaining.append(item)
            continue
        try:
            verified = bool(verify_source(draft.get("source", ""),
                                          draft.get("ingredients") or []))
        except Exception:
            verified = False
        if not verified:
            remaining.append(item)
            continue
        med: dict = {
            "brand": str(draft.get("brand") or name),
            "generic": draft.get("generic_title", ""),
            "ingredients": list(draft.get("ingredients") or []),
            "strength_parts": list(draft.get("strength_parts") or []),
            "provenance": "web-unverified",
            "source": draft.get("source", ""),
        }
        if item.get("doses_per_day") is not None:
            med["doses_per_day"] = item["doses_per_day"]
        for key in ("expiry", "batch"):
            if item.get(key):
                med[key] = item[key]
        prescription.setdefault("medicines", []).append(med)
        try:
            _upsert_medicine_request(db, draft, verified)
        except Exception as exc:  # never break a scan over the queue
            print(f"  medicine_requests upsert failed for {name}: {exc}",
                  file=sys.stderr)
    prescription["needs_confirmation"] = remaining


# At most this many images in one batch scan — each image is a full
# vision-LLM call, so a batch of 10 is already a long request.
MAX_BATCH_IMAGES = 10


def _merge_prescriptions(prescriptions: list[dict]) -> dict:
    """Merge one prescription per image into a single prescription:
    all confirmed medicines together, all needs-confirmation items
    together, identical medicines counted once (the same strip
    photographed twice, or the same drug on two packs). The first
    image's header, source and document dates are kept; each medicine
    already carries its own expiry/batch from its image. A date found
    ONLY on a later image (the usual case: front photo + a separate
    photo of the packet's EXP strip) is propagated to medicines that
    have no expiry of their own, mirroring intake's per-image
    doc_meta rule."""
    medicines, confirm = [], []
    seen_meds, seen_conf = set(), set()
    for rx in prescriptions:
        for med in rx.get("medicines") or []:
            key = (
                med.get("brand"), med.get("generic"),
                med.get("doses_per_day"), med.get("strength_mg"),
                tuple(med.get("strength_parts") or []),
            )
            if key in seen_meds:
                continue
            seen_meds.add(key)
            medicines.append(med)
        for item in rx.get("needs_confirmation") or []:
            key = (item.get("brand") or item.get("name") or ""
                   ).strip().lower()
            if key in seen_conf:
                continue
            seen_conf.add(key)
            confirm.append(item)
    merged = dict(prescriptions[0]) if prescriptions else {}
    merged["medicines"] = medicines
    merged["needs_confirmation"] = confirm
    merged["image_count"] = len(prescriptions)
    # Expiry/batch propagation across images: the first date found on
    # ANY medicine, confirm item, or prescription header fills those
    # that carry none (the front photo rarely shows EXP; the strip
    # photo does — and may name no medicine at all).
    pool = medicines + confirm
    first_expiry = next(
        (m.get("expiry") for m in pool if m.get("expiry")),
        next((rx.get("expiry") for rx in prescriptions if rx.get("expiry")), None))
    first_batch = next(
        (m.get("batch") for m in pool if m.get("batch")),
        next((rx.get("batch") for rx in prescriptions if rx.get("batch")), None))
    for med in pool:
        if not med.get("expiry") and first_expiry:
            med["expiry"] = first_expiry
        if not med.get("batch") and first_batch:
            med["batch"] = first_batch
    return merged


def _pack_only_report(expiry: str, batch: str | None) -> dict:
    """Assessment-shaped report for a scan that found a pack date but
    no assessable medicine (a close-up of the packet back). Runs the
    engine's expiry check on the date itself so an expired pack is
    still flagged — High when expired, Warning inside 30 days, Unknown
    when the date cannot be parsed."""
    findings, coverage = check_expiry(
        [{"label": "প্যাক / pack", "expiry": expiry, "batch": batch}])
    severities = [f["severity"] for f in findings]
    if any(s in ("High", "Major") for s in severities):
        level = "High"
    elif any(s in ("Warning", "Moderate") for s in severities):
        level = "Warning"
    elif "Unknown" in severities:
        level = "Unknown"
    else:
        level = "Low"
    return {
        "risk_level": level,
        "medicines_checked": 0,
        "medicines_resolved": 0,
        "findings": findings,
        "counts": {s: severities.count(s) for s in sorted(set(severities))},
        "coverage": coverage,
        "disclaimer": DISCLAIMER,
    }


def _finish_scan(prescription: dict, drugdb: DrugDB, db) -> dict:
    """Shared tail of /api/scan and /api/scan-batch: web-resolve the
    unconfirmed items, assess the (merged) medicines once, and build
    the {prescription, report, provenance} response. The assessment
    runs once on the merged list, so interactions between medicines
    from different images are checked too."""
    for med in prescription.get("medicines") or []:
        med.setdefault("provenance", "database")
    _resolve_unconfirmed(prescription, db)
    medicines = list(prescription.get("medicines") or [])
    # A date printed once on the pack (EXP. :MAY.28 / Exp. date
    # 20/6/2020) lives at the prescription level. Propagate it into
    # medicines that carry none BEFORE assessing — a single-scan pack
    # close-up must still trigger the expired / expiring-soon check.
    pack_expiry = prescription.get("expiry")
    pack_batch = prescription.get("batch")
    if pack_expiry or pack_batch:
        for med in medicines + list(prescription.get("needs_confirmation") or []):
            if pack_expiry and not med.get("expiry"):
                med["expiry"] = pack_expiry
            if pack_batch and not med.get("batch"):
                med["batch"] = pack_batch
    report = None
    if medicines:
        try:
            report = assess(drugdb, medicines, load_max_doses(),
                            web_verify=partial(web_verify_pair, drugdb))
        except (Exception, SystemExit) as exc:
            raise HTTPException(status_code=500,
                                detail=f"Assessment failed: {exc}")
    # Pack date with NO assessed medicine at all (close-up of the
    # packet back, or every name stayed unconfirmed): still warn on
    # the date itself instead of showing it in the banner and never
    # flagging it. With medicines present, propagation above already
    # puts the date on each one and the engine checks it normally.
    if pack_expiry and not medicines:
        report = _pack_only_report(pack_expiry, pack_batch)
    provenance = {}
    for med in medicines:
        label = med.get("brand") or med.get("generic") or med.get("name") or "?"
        provenance[str(label)] = med.get("provenance", "database")
        # "What is it for": a short excerpt from the generic
        # monograph's indications, attached for display only — the
        # engine never reads it. Absent from the response (not null)
        # when the database has nothing on file.
        try:
            ind = indications_for(drugdb, med)
        except Exception:
            ind = None
        if ind:
            med["indications"] = ind
    return {"prescription": prescription, "report": report,
            "provenance": provenance}


# ------------------------------------------------------------------ models
class RejectRequest(BaseModel):
    reason: str = ""


class ReconcileRequest(BaseModel):
    prescription: dict
    dispensed: dict


class ChatRequest(BaseModel):
    messages: list[dict] = []
    context: dict = {}


# ------------------------------------------------------------------ endpoints
@app.get("/", include_in_schema=False)
@app.head("/", include_in_schema=False)
def root():
    return {"service": "RxSentinel API", "health": "/api/health"}


@app.get("/api/health")
@app.head("/api/health")
def health():
    return {"ok": True}


@app.post("/api/scan")
async def scan(image: UploadFile = File(...),
               list_: str = Form("prescription", alias="list"),
               handwritten: str = Form("false"),
               reader: str = Form(""),
               drugdb: DrugDB = Depends(get_drugdb),
               db=Depends(get_db)):
    if list_ not in ("prescription", "dispensed"):
        raise HTTPException(status_code=400,
                            detail="list must be 'prescription' or 'dispensed'.")
    try:
        UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        suffix = Path(image.filename or "").suffix or ".jpg"
        saved = UPLOAD_DIR / f"{uuid.uuid4().hex}{suffix}"
        saved.write_bytes(await image.read())
        # The reader mode is the user's choice: "llm" sends the image
        # straight to the vision LLM (no PaddleOCR pass); "auto" runs
        # PaddleOCR first with the vision fallback. `reader` wins when
        # given; anything else (absent, unknown) uses the default
        # "llm" — it won the Dec 1 A/B test on the Seclo strip (1–5 s,
        # exact result) while Auto was slower and still showed only
        # the generic. The older `handwritten` field is accepted for
        # compatibility but no longer changes the mode.
        reader = reader.strip().lower()
        mode = reader if reader in ("auto", "llm") else "llm"
        prescription = run_intake(str(saved), mode=mode, drugdb=drugdb,
                                  name_corrector=correct_name)
    except HTTPException:
        raise
    except (Exception, SystemExit) as exc:
        raise HTTPException(status_code=500,
                            detail=f"Scan failed: {exc}")
    if not isinstance(prescription, dict):
        raise HTTPException(status_code=500,
                            detail="Scan failed: intake returned no prescription.")
    prescription["list"] = list_
    return _finish_scan(prescription, drugdb, db)


@app.post("/api/scan-batch")
async def scan_batch(images: list[UploadFile] = File(...),
                     list_: str = Form("prescription", alias="list"),
                     handwritten: str = Form("false"),
                     reader: str = Form(""),
                     drugdb: DrugDB = Depends(get_drugdb),
                     db=Depends(get_db)):
    """Scan several images as one batch — a prescription plus the
    medicine strips, or several strips on their own. Each image is
    read the same way /api/scan reads one; the medicines are merged
    (identical ones counted once) and assessed together, so one
    report covers all of them. Same response shape as /api/scan,
    with prescription.image_count = number of images scanned."""
    if list_ not in ("prescription", "dispensed"):
        raise HTTPException(status_code=400,
                            detail="list must be 'prescription' or 'dispensed'.")
    if not images:
        raise HTTPException(status_code=400,
                            detail="Upload at least one image.")
    if len(images) > MAX_BATCH_IMAGES:
        raise HTTPException(
            status_code=400,
            detail=f"At most {MAX_BATCH_IMAGES} images per batch.")
    reader = reader.strip().lower()
    mode = reader if reader in ("auto", "llm") else "llm"
    try:
        UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        prescriptions = []
        for image in images:
            suffix = Path(image.filename or "").suffix or ".jpg"
            saved = UPLOAD_DIR / f"{uuid.uuid4().hex}{suffix}"
            saved.write_bytes(await image.read())
            rx = run_intake(str(saved), mode=mode, drugdb=drugdb,
                            name_corrector=correct_name)
            if not isinstance(rx, dict):
                raise HTTPException(
                    status_code=500,
                    detail="Scan failed: intake returned no prescription.")
            rx["list"] = list_
            prescriptions.append(rx)
    except HTTPException:
        raise
    except (Exception, SystemExit) as exc:
        raise HTTPException(status_code=500,
                            detail=f"Scan failed: {exc}")
    return _finish_scan(_merge_prescriptions(prescriptions), drugdb, db)


@app.get("/api/admin/medicine-requests")
def list_requests(status: str = Query("pending"),
                  db=Depends(get_db),
                  _admin: bool = Depends(_require_admin)):
    if status not in REQUESTS_STATUSES:
        raise HTTPException(status_code=400,
                            detail="status must be pending, approved or rejected.")
    coll = getattr(db, "medicine_requests", None)
    docs = list(coll.find({"status": status})) if coll is not None else []
    docs.sort(key=lambda d: int(d.get("scan_count", 0) or 0), reverse=True)
    return {"requests": [_serialize_request(d) for d in docs]}


@app.post("/api/admin/medicine-requests/{request_id}/approve")
def approve_request(request_id: str,
                    drugdb: DrugDB = Depends(get_drugdb),
                    db=Depends(get_db),
                    _admin: bool = Depends(_require_admin)):
    coll = getattr(db, "medicine_requests", None)
    doc = _find_request(coll, request_id) if coll is not None else None
    if doc is None:
        raise HTTPException(status_code=404,
                            detail=f"No medicine request with id {request_id}.")
    entry = validate_entry({
        "brand": doc.get("brand"),
        "generic_title": doc.get("generic_title"),
        "ingredients": doc.get("ingredients"),
        "strength_parts": doc.get("strength_parts"),
        "dosage_form": doc.get("dosage_form"),
        "company": doc.get("company"),
        "source": doc.get("source"),
    })
    try:
        add_entry(drugdb, entry, apply=True, added_via="admin review queue")
    except (Exception, SystemExit) as exc:
        raise HTTPException(status_code=500,
                            detail=f"Could not add {entry['brand']}: {exc}")
    coll.update_one({"_id": doc["_id"]},
                    {"$set": {"status": "approved",
                              "approved_at": _now_iso()}})
    return {"ok": True, "brand": entry["brand"]}


@app.post("/api/admin/medicine-requests/{request_id}/reject")
def reject_request(request_id: str, body: RejectRequest,
                   db=Depends(get_db),
                   _admin: bool = Depends(_require_admin)):
    coll = getattr(db, "medicine_requests", None)
    doc = _find_request(coll, request_id) if coll is not None else None
    if doc is None:
        raise HTTPException(status_code=404,
                            detail=f"No medicine request with id {request_id}.")
    coll.update_one({"_id": doc["_id"]},
                    {"$set": {"status": "rejected",
                              "reason": body.reason or "",
                              "rejected_at": _now_iso()}})
    return {"ok": True}


@app.post("/api/reconcile")
def reconcile_endpoint(body: ReconcileRequest,
                       drugdb: DrugDB = Depends(get_drugdb)):
    """Phase 5: compare a prescribed list against a dispensed list.

    Body takes the two scan outputs as returned by POST /api/scan
    (the `prescription` objects, medicines[] inside). 422 when the
    prescribed side has no medicines — nothing to reconcile against.
    An empty dispensed list is a valid result (everything missing),
    not an error. The MongoDB DrugDB dependency gives 503 when the
    database is down, same as /api/scan. No auth — same as /api/scan."""
    prescribed = list(body.prescription.get("medicines") or [])
    dispensed = list(body.dispensed.get("medicines") or [])
    if not prescribed:
        raise HTTPException(
            status_code=422,
            detail="Nothing to reconcile: the prescription has no medicines.")
    return reconcile(prescribed, dispensed, drugdb)


@app.post("/api/chat")
def chat(body: ChatRequest, drugdb: DrugDB = Depends(get_drugdb)):
    try:
        return answer_question(body.messages, body.context, drugdb=drugdb)
    except (RuntimeError, SystemExit) as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=503,
                            detail=f"Chat unavailable: {exc}")


@app.post("/api/robot-chat")
def robot_chat(body: ChatRequest, drugdb: DrugDB = Depends(get_drugdb)):
    """Homepage robot assistant: general medicine questions grounded
    in our MongoDB + live web search, answered by the same LLM as
    /api/chat. No scan context — the robot lives on the landing page.
    DB/web grounding failures degrade gracefully (the other source
    still answers); only a missing LLM is a 503."""
    try:
        return answer_robot_question(body.messages, drugdb=drugdb)
    except (RuntimeError, SystemExit) as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=503,
                            detail=f"Robot chat unavailable: {exc}")


# ------------------------------------------------------- medicines directory
# Public browse/search over the brands collection for the /medicines page.
# Read-only, no auth — the same data the scan engine already uses. Prices
# are the dated dataset snapshot, never live: the UI labels them as such
# and links to MedEx for the current price.
MEDICINES_PAGE_DEFAULT = 25
MEDICINES_PAGE_MAX = 100
# Cap per search tier — keeps a one-letter query bounded in memory.
MEDICINES_SEARCH_CAP = 500


def _brand_row(doc: dict) -> dict:
    """One brands document -> the table row the directory shows."""
    return {
        "brand": doc.get("brand_name") or "",
        "generic": doc.get("generic_title") or "",
        "ingredients": [str(i) for i in doc.get("ingredients") or []],
        "strength_parts": [str(p) for p in doc.get("strength_parts") or []],
        "dosage_form": doc.get("dosage_form") or "",
        "company": doc.get("company") or "",
        "medicine_type": doc.get("medicine_type") or "",
        "price_bdt": doc.get("pack_price_bdt") or doc.get("unit_price_bdt"),
        "price_as_of": doc.get("price_as_of") or "",
        "medex_url": doc.get("medex_url") or "",
    }


@app.get("/api/medicines")
def search_medicines(
    q: str = Query(""),
    page: int = Query(1, ge=1),
    page_size: int = Query(MEDICINES_PAGE_DEFAULT, ge=1, le=MEDICINES_PAGE_MAX),
    db=Depends(get_db),
):
    """Search the medicine database for the directory page.

    Matching is case-insensitive and anywhere, in two priority tiers:
      1. brand_name matches ("Napa" finds the Napa brands first),
      2. then generic / ingredient / company matches ("paracetamol"
         finds every brand containing that ingredient).
    Each tier is capped at MEDICINES_SEARCH_CAP rows so a one-letter
    query stays bounded; `total` reflects the combined result count.
    Prices are the dated dataset snapshot, never live."""
    q = (q or "").strip()
    coll = db.brands
    combined: list[dict] = []
    seen: set[tuple[str, str]] = set()

    def add(doc: dict) -> None:
        """Dedupe on brand+strength (the dataset repeats rows for
        different strengths of the same brand)."""
        key = (str(doc.get("brand_name") or "").lower(),
               str(doc.get("strength_raw") or ""))
        if not key[0] or key in seen:
            return
        seen.add(key)
        combined.append(doc)

    try:
        if q:
            pattern = re.escape(q)
            for doc in coll.find(
                {"brand_name": {"$regex": pattern, "$options": "i"}}
            ).limit(MEDICINES_SEARCH_CAP):
                add(doc)
            if len(combined) < MEDICINES_SEARCH_CAP:
                for doc in coll.find({"$or": [
                    {"generic_title": {"$regex": pattern, "$options": "i"}},
                    {"ingredients": {"$regex": pattern, "$options": "i"}},
                    {"company": {"$regex": pattern, "$options": "i"}},
                ]}).sort([("brand_name", 1)]).limit(MEDICINES_SEARCH_CAP):
                    add(doc)
            # Prefix hits first ("Napa" before "Finapark" for q=napa),
            # then contains-hits, alphabetical inside each group.
            needle = q.lower()
            combined.sort(key=lambda d: (
                0 if str(d.get("brand_name") or "").lower()
                .startswith(needle) else 1,
                str(d.get("brand_name") or "").lower(),
            ))
        else:
            for doc in coll.find({}).sort([("brand_name", 1)]) \
                    .limit(MEDICINES_SEARCH_CAP):
                add(doc)
    except Exception as exc:
        raise HTTPException(status_code=503,
                            detail=f"Medicine database unavailable: {exc}")
    total = len(combined)
    start = (page - 1) * page_size
    items = [_brand_row(doc) for doc in combined[start:start + page_size]]
    return {"items": items, "total": total, "page": page,
            "page_size": page_size, "query": q,
            "capped": total >= MEDICINES_SEARCH_CAP}


@app.get("/api/medicines/detail")
def medicine_detail(brand: str = Query(...),
                    db=Depends(get_db)):
    """One brand plus its generic monograph for the directory's detail
    panel. Brand resolution uses the engine's tolerant matcher (case,
    spacing and hyphens ignored) so a search result always resolves.
    `found: false` (not an error) when the brand is simply not on file."""
    drugdb = DrugDB(db)
    doc = None
    try:
        doc = drugdb.resolve_brand(brand)
    except Exception as exc:
        raise HTTPException(status_code=503,
                            detail=f"Medicine database unavailable: {exc}")
    if not doc:
        return {"found": False, "brand": brand}
    row = _brand_row(doc)
    monograph: dict = {}
    generic = None
    gid = doc.get("generic_id")
    try:
        if gid:
            generic = db.generics.find_one({"generic_id": gid}) \
                or db.generics.find_one({"_id": gid})
        if generic is None and doc.get("generic_title"):
            generic = drugdb.resolve_generic(
                str(doc["generic_title"]).split(" + ")[0])
    except Exception:
        generic = None
    if generic:
        for field in ("indications", "dosage_administration", "interaction",
                      "side_effects", "pregnancy_lactation",
                      "precautions_warnings", "storage_conditions",
                      "therapeutic_class"):
            value = generic.get(field)
            if value:
                monograph[field] = str(value)
        if generic.get("title"):
            monograph["title"] = str(generic["title"])
    return {"found": True, "medicine": row, "monograph": monograph,
            "disclaimer": DISCLAIMER}

# ------------------------------------------------- disease appropriateness
@app.post("/api/disease-check")
async def disease_check_endpoint(
    disease: str = Form(...),
    medicines: str = Form(""),
    image: UploadFile | None = File(None),
    drugdb: DrugDB = Depends(get_drugdb),
    db=Depends(get_db),
):
    """Is this medicine (or these medicines) right for this disease?

    Input either as text — `medicines` = names separated by newline /
    comma — or as a photo: the vision reader extracts the names from
    it (same intake as /api/scan). The judgement is grounded in each
    medicine's database monograph `indications`, then summarised by
    the project LLM; without a readable monograph the verdict is
    "unknown", never a guess. A 422 explains what is missing."""
    names = [n.strip() for n in re.split(r"[,\n;]+", medicines or "")
             if n.strip()]
    if image is not None and getattr(image, "filename", None):
        suffix = Path(image.filename or "").suffix or ".jpg"
        UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        saved = UPLOAD_DIR / f"{uuid.uuid4().hex}{suffix}"
        saved.write_bytes(await image.read())
        try:
            parsed = run_intake(str(saved), mode="llm", drugdb=drugdb)
        except SystemExit as exc:
            raise HTTPException(status_code=503, detail=str(exc))
        for med in parsed.get("medicines") or []:
            name = (med.get("brand") or med.get("generic")
                    or med.get("name") or "").strip()
            if name and name not in names:
                names.append(name)
        for item in parsed.get("needs_confirmation") or []:
            name = (item.get("brand") or item.get("generic")
                    or item.get("name") or "").strip()
            if name and name not in names:
                names.append(name)
    if not disease.strip():
        raise HTTPException(status_code=422, detail="রোগের নাম লিখুন।")
    if not names:
        raise HTTPException(
            status_code=422,
            detail="কোনো ওষুধ পাওয়া যায়নি — নাম লিখুন বা ছবি দিন।")
    try:
        return check_disease(drugdb, disease, names)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except (RuntimeError, SystemExit) as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=503,
                            detail=f"Disease check unavailable: {exc}")

