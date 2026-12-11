#!/usr/bin/env python3
"""RxSentinel — load recall / safety-notice rows into MongoDB.

The `recalls` collection powers authenticity.check_authenticity(): a
pack whose brand (or any of its ingredients) appears in an active
notice gets a High "Safety notice on file" finding at scan time.

There is no machine-readable DGDA recalls export we can depend on, so
the loader takes a simple CSV you maintain from official notices:

    brand_name,ingredients,reason,source,date,status

  brand_name   exact brand the notice names (blank = ingredient-wide)
  ingredients  "Ingredient A + Ingredient B" or ";"-separated; the
               loader splits on + / ; / ,
  reason       the notice's own wording (one line)
  source       URL or citation of the official notice (required —
               a recall without a source is not loaded)
  date         notice date (YYYY-MM-DD recommended)
  status       active | resolved  (active rows are what get matched)

Rows are upserted by (brand_name, reason) so re-running is safe.
Validate a file before loading with --dry-run.

    python load_recalls.py --input data/recalls.csv            # load
    python load_recalls.py --input data/recalls.csv --dry-run  # parse only
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path


def _split_ingredients(value: str) -> list[str]:
    parts: list[str] = []
    for chunk in (value or "").replace(";", ",").replace("+", ",").split(","):
        name = chunk.strip()
        if name and name not in parts:
            parts.append(name)
    return parts


def load_rows(path: Path, require_source: bool = True) -> list[dict]:
    """Parse + validate the CSV. A row without a source is rejected —
    an unsourced recall would be a fabricated safety claim."""
    rows: list[dict] = []
    seen: set[tuple[str, str]] = set()
    with path.open(encoding="utf-8-sig", newline="") as fh:
        # Comment lines (# …) are documentation, not data.
        lines = [ln for ln in fh if not ln.lstrip().startswith("#")]
        reader = csv.DictReader(lines)
        required = {"brand_name", "reason", "source"}
        missing = required - set((reader.fieldnames or []))
        if missing:
            raise SystemExit(
                f"CSV is missing column(s): {', '.join(sorted(missing))}. "
                f"Expected headers: brand_name,ingredients,reason,source,date,status")
        for i, raw in enumerate(reader, start=2):
            brand = (raw.get("brand_name") or "").strip()
            reason = (raw.get("reason") or "").strip()
            source = (raw.get("source") or "").strip()
            ingredients = _split_ingredients(raw.get("ingredients") or "")
            status = (raw.get("status") or "active").strip().lower()
            if not brand and not ingredients:
                print(f"  line {i}: skipped — needs a brand_name or ingredients",
                      file=sys.stderr)
                continue
            if not reason:
                print(f"  line {i}: skipped — reason is required", file=sys.stderr)
                continue
            if require_source and not source:
                print(f"  line {i}: skipped — source is required "
                      f"(no unsourced recalls)", file=sys.stderr)
                continue
            key = (brand.lower(), reason.lower())
            if key in seen:
                continue
            seen.add(key)
            rows.append({
                "brand_name": brand,
                "ingredients": ingredients,
                "reason": reason,
                "source": source,
                "date": (raw.get("date") or "").strip(),
                "status": status if status in ("active", "resolved") else "active",
            })
    return rows


def load(path: Path, mongo_uri: str | None, db_name: str | None,
         dry_run: bool = False) -> int:
    rows = load_rows(path)
    print(f"Parsed {len(rows)} recall row(s) from {path.name}.")
    for row in rows[:5]:
        who = row["brand_name"] or ", ".join(row["ingredients"]) or "?"
        print(f"  - {who}: {row['reason'][:60]} ({row['status']})")
    if len(rows) > 5:
        print(f"  ... and {len(rows) - 5} more")
    if dry_run:
        print("Dry run: nothing written.")
        return len(rows)
    from web_verify import _connect_db
    db = _connect_db(mongo_uri, db_name)
    coll = db.recalls
    written = 0
    for row in rows:
        coll.update_one(
            {"brand_name": row["brand_name"], "reason": row["reason"]},
            {"$set": row}, upsert=True)
        written += 1
    print(f"Upserted {written} row(s) into 'recalls'.")
    # The engine's tokenizer expects this collection to exist even when
    # empty (it is created at import time as well) — harmless here.
    return written


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Load recall notices into MongoDB")
    ap.add_argument("--input", required=True, type=Path)
    ap.add_argument("--mongo-uri", default=None)
    ap.add_argument("--db", dest="db_name", default=None)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    load(args.input, args.mongo_uri, args.db_name, args.dry_run)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
