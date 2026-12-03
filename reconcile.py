#!/usr/bin/env python3
"""RxSentinel — Phase 5: Prescription vs Dispensed reconciliation.

Pure engine, no I/O. Compares what was prescribed against what the
pharmacy actually gave, by ingredient set — never by brand name
alone. This is the killer feature: a substitution (same ingredients,
different brand) is caught, a missing drug is caught, a wrong
strength is caught, and an extra drug the prescription never asked
for is caught.

This engine does NOT re-run the safety assessment — each scan
already did that. Reconciliation only.

Matching, one-to-one (each dispensed medicine used at most once):
    matched        — same ingredients, same brand, same strengths.
    substituted    — same ingredients, different brand.
    wrong_strength — same ingredients and brand, different mg.
    missing        — prescribed, no dispensed match.
    extra          — dispensed, no prescribed match.
A dose_difference flag rides on a matched/substituted/wrong-strength
row when doses_per_day differs — a secondary flag, not its own
status. A medicine with no ingredient data at all is "unresolved":
it can only match another medicine by normalised name, and any row
involving it is flagged "could not verify ingredients — check
manually". A match is never claimed without ingredient data, and a
strength is never invented: a missing strength on either side means
the strength comparison is skipped for that pair, with a note.

Usage:
    from reconcile import reconcile
    report = reconcile(prescribed_medicines, dispensed_medicines, drugdb)
"""
from __future__ import annotations

from safety_engine import (
    DrugDB,
    base_drug_name,
    display_name,
    norm_name,
    parse_strength_mg,
)

# Fallback synonyms for when no DrugDB is available (tests, demos):
# DDInter uses US names, the Bangladesh data uses the other one.
_FALLBACK_SYNONYMS = {
    "acetaminophen": "paracetamol",
    "acetylsalicylic acid": "aspirin",
}

UNVERIFIED_NOTE = "Could not verify ingredients — check manually."


def _canonical(name: str, drugdb: DrugDB | None) -> str:
    """Canonical ingredient name: salt-stripped, alias-resolved."""
    if drugdb is not None:
        return drugdb.canonical(name)
    return _FALLBACK_SYNONYMS.get(base_drug_name(name), base_drug_name(name))


def _same_name(a: str, b: str) -> bool:
    """Normalised name equality, ignoring case, spacing and
    punctuation — 'PanD' matches 'Pan D'. Anchored (every
    alphanumeric must match, in order), so 'Napa' never matches
    'Napa Extra'."""
    def squashed(s: str) -> str:
        return "".join(c for c in (s or "").lower() if c.isalnum())

    return bool(a and b) and (
        norm_name(a) == norm_name(b) or squashed(a) == squashed(b))


def _format_strengths(norm: dict) -> str:
    """'500 mg + 65 mg' from the medicine's strength_parts, or from
    the parsed per-ingredient mg when the parts are absent."""
    parts = [str(p) for p in (norm["source"].get("strength_parts") or [])
             if str(p).strip()]
    if parts:
        return " + ".join(parts)
    rendered = [f"{ing['mg_per_dose']:g} mg" for ing in norm["ingredients"]
                if ing.get("mg_per_dose") is not None]
    return " + ".join(rendered) if rendered else "strength not shown"


def _parts_strength_cmp(p: dict, d: dict) -> bool | None:
    """Strength comparison for a name-only match (no ingredients to
    attach mg to): compare the two strength_parts lists directly.
    True when both parse to the same mg list; False when an mg is
    present on both sides and any differs; None when a side shows no
    strength or an mg cannot be parsed — skipped, never guessed."""
    pm = [parse_strength_mg(str(x))
          for x in (p["source"].get("strength_parts") or [])]
    dm = [parse_strength_mg(str(x))
          for x in (d["source"].get("strength_parts") or [])]
    if not pm and not dm:
        return True
    if not pm or not dm or len(pm) != len(dm):
        return None
    if any(m is None for m in pm + dm):
        return None
    return pm == dm


def _normalise(med: dict, drugdb: DrugDB | None) -> dict:
    """Resolve one medicine to: display name, canonical ingredient
    set, per-ingredient mg strengths, doses_per_day.

    Ingredient source, in order:
      (1) an explicit `ingredients` list on the medicine (the
          web-unverified path — source-verified composition);
      (2) its `generic` title, split on "+" and canonicalised;
      (3) a DrugDB lookup by brand/generic when neither is present.
    A medicine with no ingredient data at all is unresolved."""
    label = med.get("brand") or med.get("generic") or med.get("name") or "?"
    out: dict = {
        "label": label,
        "brand": med.get("brand") or "",
        "generic": med.get("generic") or "",
        "doses_per_day": med.get("doses_per_day"),
        "ingredients": [],  # [{ingredient, mg_per_dose}]
        "unresolved": False,
        "source": med,
    }
    explicit = med.get("ingredients")
    if isinstance(explicit, list) and explicit:
        parts = [str(p) for p in (med.get("strength_parts") or [])]
        for i, ing in enumerate(explicit):
            mg = parse_strength_mg(parts[i]) if i < len(parts) else None
            out["ingredients"].append(
                {"ingredient": _canonical(str(ing), drugdb), "mg_per_dose": mg})
        return out
    generic = (med.get("generic") or "").strip()
    if generic:
        # A combination generic ("Paracetamol + Caffeine") splits into
        # its ingredients; a group title with no "+" stays one string,
        # exactly as the import keeps it.
        parts = [str(p) for p in (med.get("strength_parts") or [])]
        names = [g.strip() for g in generic.split("+") if g.strip()]
        for i, name in enumerate(names):
            mg = parse_strength_mg(parts[i]) if i < len(parts) else None
            if mg is None and len(names) == 1 and med.get("strength_mg") is not None:
                mg = float(med["strength_mg"])
            out["ingredients"].append(
                {"ingredient": _canonical(name, drugdb), "mg_per_dose": mg})
        return out
    doc = None
    if drugdb is not None:
        if med.get("brand"):
            doc = drugdb.resolve_brand(med["brand"])
        if doc is None and med.get("name"):
            doc = drugdb.resolve_brand(med["name"]) or drugdb.resolve_generic(med["name"])
    if doc is None:
        out["unresolved"] = True
        return out
    ings = [str(i) for i in doc.get("ingredients") or []]
    parts = [str(p) for p in doc.get("strength_parts") or []]
    if med.get("strength_mg") is not None and len(ings) == 1:
        out["ingredients"] = [
            {"ingredient": _canonical(ings[0], drugdb),
             "mg_per_dose": float(med["strength_mg"])}]
    else:
        for i, ing in enumerate(ings):
            mg = parse_strength_mg(parts[i]) if i < len(parts) else None
            out["ingredients"].append(
                {"ingredient": _canonical(ing, drugdb), "mg_per_dose": mg})
    if not out["ingredients"]:
        out["unresolved"] = True
    return out


def _ingredient_set(norm: dict) -> frozenset:
    return frozenset(i["ingredient"] for i in norm["ingredients"])


def _strength_map(norm: dict) -> dict:
    return {i["ingredient"]: i.get("mg_per_dose") for i in norm["ingredients"]}


def _strengths_equal(p: dict, d: dict) -> bool | None:
    """True when every ingredient has an mg on both sides and they all
    match; False when an mg is present on both sides and any differs;
    None when an mg is missing on either side — the comparison is
    skipped for that pair, never guessed."""
    pm, dm = _strength_map(p), _strength_map(d)
    missing = False
    for ing, mg in pm.items():
        other = dm.get(ing)
        if mg is None or other is None:
            missing = True
        elif mg != other:
            return False
    if missing:
        return None
    return True


def _same_brand(p: dict, d: dict) -> bool:
    """Was the same product given? Both sides naming a brand must
    name the same one; one side naming a brand and the other not is
    a different product (brand vs a generic). When neither side
    names a brand, the generic is the product — and the ingredient
    sets are already equal at this point, so it is the same generic
    (alias names like Acetaminophen / Paracetamol included)."""
    pb, db = p.get("brand") or "", d.get("brand") or ""
    if pb and db:
        return _same_name(pb, db)
    if pb or db:
        return False
    return True


def _dose_note(p: dict, d: dict) -> str:
    """'Dose differs: prescribed 2/day, given 1/day.' or ''."""
    pd, dd = p.get("doses_per_day"), d.get("doses_per_day")
    if pd is None or dd is None or pd == dd:
        return ""
    return f"Dose differs: prescribed {pd}/day, given {dd}/day."


def _dose_differs(p: dict, d: dict) -> bool:
    pd, dd = p.get("doses_per_day"), d.get("doses_per_day")
    return pd is not None and dd is not None and pd != dd


def _match_notes(p: dict, d: dict, status: str,
                 strength_cmp: bool | None) -> str:
    """The human-readable note for a matched pair."""
    bits: list[str] = []
    if status == "substituted":
        bits.append(
            f"Given {d['label']} instead of {p['label']} — same ingredients.")
        if strength_cmp is False:
            bits.append(
                f"Strength also differs: prescribed "
                f"{_format_strengths(p)}, given "
                f"{_format_strengths(d)}.")
    elif status == "wrong_strength":
        bits.append(
            f"Same medicine, different strength: prescribed "
            f"{_format_strengths(p)}, given "
            f"{_format_strengths(d)}.")
    else:  # matched
        bits.append("Same medicine, same strength.")
    if strength_cmp is None:
        bits.append(
            "Strength not shown on one side, so strength could not be compared.")
    dose = _dose_note(p, d)
    if dose:
        bits.append(dose)
    if p["unresolved"] or d["unresolved"]:
        bits.append(UNVERIFIED_NOTE)
    return " ".join(bits)


def reconcile(prescribed: list[dict], dispensed: list[dict],
              drugdb: DrugDB | None = None) -> dict:
    """Compare a prescribed list against a dispensed list.

    Returns {status, summary, rows} — see the module docstring.
    Never claims a match without ingredient data; never invents a
    strength. Does not re-run the safety assessment."""
    p_norm = [_normalise(m, drugdb) for m in (prescribed or [])]
    d_norm = [_normalise(m, drugdb) for m in (dispensed or [])]
    used: set[int] = set()
    rows: list[dict] = []

    for p in p_norm:
        # Candidates, best first: identical ingredient set + same
        # name, then identical set, then name-only (only when at
        # least one side is unresolved — a name match with both
        # sides resolved but different ingredients is a data
        # inconsistency, never a match).
        candidates: list[tuple[int, int, dict]] = []
        for j, d in enumerate(d_norm):
            if j in used:
                continue
            same_set = (not p["unresolved"] and not d["unresolved"]
                        and _ingredient_set(p) == _ingredient_set(d)
                        and bool(_ingredient_set(p)))
            same_name = _same_name(p["label"], d["label"])
            if same_set and same_name:
                candidates.append((0, j, d))
            elif same_set:
                candidates.append((1, j, d))
            elif same_name and (p["unresolved"] or d["unresolved"]):
                candidates.append((2, j, d))
        if not candidates:
            rows.append({
                "prescribed": p["source"], "dispensed": None,
                "status": "missing", "dose_difference": False,
                "unverified": bool(p["unresolved"]),
                "note": ("Prescribed but not dispensed."
                         + (f" {UNVERIFIED_NOTE}" if p["unresolved"] else "")),
            })
            continue
        candidates.sort(key=lambda c: c[0])
        _, j, d = candidates[0]
        used.add(j)
        name_only = candidates[0][0] == 2
        if name_only:
            # Same product name, ingredients unverified on at least
            # one side — matched by identity, flagged as unverified.
            # With no ingredients to attach mg to, the raw
            # strength_parts lists are compared directly.
            strength_cmp = _parts_strength_cmp(p, d)
            if strength_cmp is False:
                status = "wrong_strength"
            else:
                status = "matched"
            rows.append({
                "prescribed": p["source"], "dispensed": d["source"],
                "status": status, "dose_difference": _dose_differs(p, d),
                "unverified": True,
                "note": _match_notes(p, d, status, strength_cmp),
            })
            continue
        strength_cmp = _strengths_equal(p, d)
        same_brand = _same_brand(p, d)
        if strength_cmp is False and same_brand:
            status = "wrong_strength"
        elif same_brand:
            status = "matched"
        else:
            status = "substituted"
        rows.append({
            "prescribed": p["source"], "dispensed": d["source"],
            "status": status, "dose_difference": _dose_differs(p, d),
            "unverified": bool(p["unresolved"] or d["unresolved"]),
            "note": _match_notes(p, d, status, strength_cmp),
        })

    for j, d in enumerate(d_norm):
        if j in used:
            continue
        rows.append({
            "prescribed": None, "dispensed": d["source"],
            "status": "extra", "dose_difference": False,
            "unverified": bool(d["unresolved"]),
            "note": ("Dispensed but not prescribed."
                     + (f" {UNVERIFIED_NOTE}" if d["unresolved"] else "")),
        })

    summary = {
        "matched": sum(1 for r in rows if r["status"] == "matched"),
        "substituted": sum(1 for r in rows if r["status"] == "substituted"),
        "missing": sum(1 for r in rows if r["status"] == "missing"),
        "extra": sum(1 for r in rows if r["status"] == "extra"),
        "wrong_strength": sum(1 for r in rows if r["status"] == "wrong_strength"),
        "dose_differences": sum(1 for r in rows if r["dose_difference"]),
    }
    status = ("all_matched"
              if all(r["status"] == "matched" for r in rows)
              and summary["dose_differences"] == 0
              else "needs_attention")
    return {"status": status, "summary": summary, "rows": rows}
