"""Score stock vs TitanOCR on labelled crops.

Usage (from inside backend/ocr_benchmark/, activated .venv):

    python score.py --download        # fetch the TitanOCR model first
    python score.py                   # labels.csv + crops/ -> report.csv
    python score.py --labels labels.csv --crops crops --report report.csv

Reads labels.csv, skips rows with an empty ``expected`` (reported, never
guessed), and reads every labelled crop with BOTH recognisers:

* ``stock`` — the stock recogniser from the PaddleOCR install already on
  the machine, via the same pipeline construction intake.py uses
  (recognisers.StockPaddleOCRRecognizer).
* ``titan`` — the fine-tuned TitanOCR PP-OCRv5-CTC model
  (recognisers.TitanOCRRecognizer, onnxruntime).

Both read the same crop file. Scores are case-insensitive (see
recognisers.normalize_text). Per crop: exact match (yes/no) and CER
(Levenshtein / len(expected), stdlib only). Aggregates are reported
SEPARATELY for word crops and line crops — the fine-tuned model was
trained on words, and on whole lines it is known to be worse than
stock, so the two must never be mixed into one number.

A recogniser failure on one crop records an empty reading plus a note
and the run continues; a missing crop file does the same.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

from recognisers import (
    MODEL_FILENAME,
    MODEL_SHA256,
    MODEL_URL,
    StockPaddleOCRRecognizer,
    TitanOCRRecognizer,
    cer,
    default_model_path,
    exact_match,
)

REPORT_COLUMNS = ["crop", "kind", "expected", "stock", "stock_exact",
                  "stock_cer", "titan", "titan_exact", "titan_cer", "note"]


def _script_dir() -> Path:
    return Path(__file__).resolve().parent


# --- Labels ---------------------------------------------------------------

def load_labels(path: str | Path) -> tuple[list[dict], int]:
    """Read labels.csv. Returns (labelled rows, skipped count).

    Rows with an empty ``expected`` are skipped — Asif labels only what
    he is sure of. A missing file or missing columns is a clear error
    (SystemExit with instructions), not a traceback."""
    path = Path(path)
    if not path.is_file():
        raise SystemExit(
            f"Labels file not found: {path}\n"
            f"Run prepare.py first to make crops + labels.csv, "
            f"then fill in the 'expected' column.")
    with open(path, newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or not {"crop", "kind", "expected"}.issubset(
                {f.strip() for f in reader.fieldnames}):
            raise SystemExit(
                f"{path} must have columns: crop, kind, expected "
                f"(found: {reader.fieldnames}).")
        rows: list[dict] = []
        skipped = 0
        for raw in reader:
            crop = (raw.get("crop") or "").strip()
            kind = (raw.get("kind") or "").strip()
            expected = (raw.get("expected") or "").strip()
            if not crop or not expected:
                skipped += 1
                continue
            rows.append({"crop": crop, "kind": kind, "expected": expected})
    return rows, skipped


# --- Scoring --------------------------------------------------------------


def _read_one(recogniser, path: Path) -> tuple[str, str]:
    """One recogniser on one crop. Returns (reading, note) — on failure
    the reading is empty and the note says why; never raises."""
    try:
        return recogniser.read(path), ""
    except Exception as exc:  # noqa: BLE001 - one bad crop must not kill the run
        return "", f"read failed: {str(exc)[:120]}"


def score_labels(rows: list[dict], crops_dir: str | Path,
                 stock, titan) -> list[dict]:
    """Score every labelled row with both recognisers. ``stock`` and
    ``titan`` are any objects with ``read(path) -> str`` (real
    recognisers, or stubs in the tests)."""
    crops_dir = Path(crops_dir)
    report: list[dict] = []
    for row in rows:
        crop_path = crops_dir / row["crop"]
        notes: list[str] = []
        if not crop_path.is_file():
            notes.append("crop file not found")
            stock_text, titan_text = "", ""
        else:
            stock_text, note = _read_one(stock, crop_path)
            if note:
                notes.append(f"stock: {note}")
            titan_text, note = _read_one(titan, crop_path)
            if note:
                notes.append(f"titan: {note}")
        expected = row["expected"]
        report.append({
            "crop": row["crop"], "kind": row["kind"], "expected": expected,
            "stock": stock_text,
            "stock_exact": 1 if exact_match(expected, stock_text) else 0,
            "stock_cer": cer(expected, stock_text),
            "titan": titan_text,
            "titan_exact": 1 if exact_match(expected, titan_text) else 0,
            "titan_cer": cer(expected, titan_text),
            "note": "; ".join(notes),
        })
    return report


def aggregate(report_rows: list[dict]) -> dict[str, dict]:
    """Per-kind aggregates: n, exact-match % and mean CER per recogniser.
    Words and lines are kept separate by construction (keyed on kind)."""
    by_kind: dict[str, dict] = {}
    for row in report_rows:
        agg = by_kind.setdefault(row["kind"], {
            "n": 0, "stock_exact": 0, "titan_exact": 0,
            "stock_cer_sum": 0.0, "titan_cer_sum": 0.0})
        agg["n"] += 1
        agg["stock_exact"] += row["stock_exact"]
        agg["titan_exact"] += row["titan_exact"]
        agg["stock_cer_sum"] += row["stock_cer"] or 0.0
        agg["titan_cer_sum"] += row["titan_cer"] or 0.0
    for agg in by_kind.values():
        n = agg["n"]
        agg["stock_exact_pct"] = 100.0 * agg["stock_exact"] / n
        agg["titan_exact_pct"] = 100.0 * agg["titan_exact"] / n
        agg["stock_mean_cer"] = agg["stock_cer_sum"] / n
        agg["titan_mean_cer"] = agg["titan_cer_sum"] / n
    return by_kind


def write_report(report_rows: list[dict], path: str | Path) -> Path:
    """report.csv, one row per crop. CER is written to 3 decimals."""
    path = Path(path)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=REPORT_COLUMNS)
        writer.writeheader()
        for row in report_rows:
            writer.writerow({
                **row,
                "stock_cer": f"{row['stock_cer']:.3f}"
                             if row["stock_cer"] is not None else "",
                "titan_cer": f"{row['titan_cer']:.3f}"
                             if row["titan_cer"] is not None else "",
            })
    return path


def worst_misses(report_rows: list[dict], limit: int = 10) -> list[dict]:
    """The worst TitanOCR misses: wrong readings, highest CER first."""
    misses = [r for r in report_rows if not r["titan_exact"]]
    misses.sort(key=lambda r: (r["titan_cer"] or 0.0), reverse=True)
    return misses[:limit]


def print_summary(report_rows: list[dict], aggregates: dict[str, dict],
                  skipped: int) -> None:
    print(f"\nScored {len(report_rows)} labelled crop(s)"
          + (f" ({skipped} unlabelled row(s) skipped)" if skipped else ""))
    for kind in ("word", "line"):
        agg = aggregates.get(kind)
        if not agg:
            continue
        print(f"\n{kind} crops (n={agg['n']}):")
        print(f"  stock: {agg['stock_exact_pct']:.1f}% exact, "
              f"mean CER {agg['stock_mean_cer']:.3f}")
        print(f"  titan: {agg['titan_exact_pct']:.1f}% exact, "
              f"mean CER {agg['titan_mean_cer']:.3f}")
    for kind, agg in aggregates.items():
        if kind not in ("word", "line"):
            print(f"\n{kind} crops (n={agg['n']}): stock "
                  f"{agg['stock_exact_pct']:.1f}% exact / CER "
                  f"{agg['stock_mean_cer']:.3f}; titan "
                  f"{agg['titan_exact_pct']:.1f}% exact / CER "
                  f"{agg['titan_mean_cer']:.3f}")
    word = aggregates.get("word")
    if word:
        print(f"\nVerdict: TitanOCR reads {word['titan_exact_pct']:.0f}% of "
              f"word crops exactly vs {word['stock_exact_pct']:.0f}% for "
              f"stock.")
        if word["titan_exact_pct"] <= word["stock_exact_pct"]:
            print("It does not beat stock on YOUR word crops — "
                  "do not wire it in on this evidence.")
    misses = worst_misses(report_rows)
    if misses:
        print("\nWorst TitanOCR misses (expected -> titan read):")
        for row in misses:
            print(f"  {row['crop']}: {row['expected']!r} -> "
                  f"{row['titan']!r} (CER {row['titan_cer']:.2f})")


# --- Download -------------------------------------------------------------


# How long to wait between download retries (seconds). Tests patch
# _sleep so retries cost no time there.
RETRY_DELAY_SECONDS = 2


def _sleep(seconds: float) -> None:
    time.sleep(seconds)


def _hash_file(path: Path, hasher=None):
    """sha256 of a file, updating (and returning) the given hasher."""
    hasher = hasher or hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher


def _total_from_headers(headers, range_offset: int = 0) -> int | None:
    """Total file size from response headers: Content-Range
    ("bytes 5-9/10" -> 10) first, else Content-Length (+ the Range
    offset for a 206 response). None when neither is usable."""
    content_range = headers.get("Content-Range") if headers else None
    if content_range and "/" in content_range:
        try:
            return int(content_range.rsplit("/", 1)[1])
        except ValueError:
            pass
    length = headers.get("Content-Length") if headers else None
    if length:
        try:
            return int(length) + range_offset
        except ValueError:
            pass
    return None


def _manual_download_note(dest: Path, reason: str) -> str:
    return (f"Download failed: {reason}\n\n"
            f"Download it by hand instead:\n"
            f"  URL: {MODEL_URL}\n"
            f"  Save as: {dest}\n"
            f"  Expected sha256: {MODEL_SHA256}")


def download_model(dest_dir: str | Path | None = None,
                   max_attempts: int = 3) -> Path:
    """Fetch the TitanOCR model into models/titanocr/ and verify its
    sha256 against the model card. Resumable: if a previous run was
    interrupted (Ctrl+C, dropped connection), the partial file is kept
    and the next run continues from where it stopped instead of
    starting over — the Hugging Face CDN supports Range requests.
    Transient failures are retried (default 3 attempts). On a final
    failure, print the exact manual-download URL + destination instead
    of a traceback. Ctrl+C stops cleanly with a note that re-running
    resumes."""
    dest_dir = Path(dest_dir) if dest_dir else default_model_path().parent
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / MODEL_FILENAME
    print(f"Downloading {MODEL_URL}")
    print(f"  -> {dest} ({MODEL_SHA256[:12]}…, "
          f"{MODEL_FILENAME}, ~80 MB)")
    last_error: str | None = None
    for attempt in range(1, max_attempts + 1):
        existing = dest.stat().st_size if dest.is_file() else 0
        if existing:
            print(f"  Resuming from {existing / 1024 / 1024:.0f} MB "
                  f"already downloaded.")
        headers = {}
        if existing:
            headers["Range"] = f"bytes={existing}-"
        try:
            request = urllib.request.Request(MODEL_URL, headers=headers)
            with urllib.request.urlopen(request, timeout=120) as response:
                status = getattr(response, "status", None)
                response_headers = getattr(response, "headers", None) or {}
                total = _total_from_headers(
                    response_headers, existing if status == 206 else 0)
                if status == 200 and existing:
                    # Server ignored the Range request: start over.
                    print("  Server ignored the resume request — "
                          "starting over.")
                    existing = 0
                    mode = "wb"
                elif status == 206:
                    mode = "ab"
                else:
                    mode = "wb"
                    existing = 0
                hasher = hashlib.sha256()
                if existing:
                    _hash_file(dest, hasher)
                downloaded = existing
                with open(dest, mode) as handle:
                    while True:
                        chunk = response.read(1024 * 1024)
                        if not chunk:
                            break
                        handle.write(chunk)
                        hasher.update(chunk)
                        downloaded += len(chunk)
                        if total:
                            print(f"\r  {downloaded / 1024 / 1024:.0f} / "
                                  f"{total / 1024 / 1024:.0f} MB", end="",
                                  flush=True)
                print()
                if total is not None and downloaded != total:
                    raise OSError(
                        f"connection closed at {downloaded} of {total} "
                        f"bytes")
                if hasher.hexdigest() != MODEL_SHA256:
                    dest.unlink(missing_ok=True)
                    raise SystemExit(
                        f"Downloaded file failed its sha256 check (got "
                        f"{hasher.hexdigest()[:12]}…, expected "
                        f"{MODEL_SHA256[:12]}…). The file was deleted — "
                        f"try again, or download by hand from {MODEL_URL}")
                print(f"OK: {dest} ({dest.stat().st_size:,} bytes, "
                      f"sha256 verified)")
                return dest
        except KeyboardInterrupt:
            have = dest.stat().st_size if dest.is_file() else 0
            print(f"\nStopped at {have / 1024 / 1024:.0f} MB — run the "
                  f"same command again and it resumes from there.")
            raise SystemExit(130)
        except urllib.error.HTTPError as exc:
            if exc.code == 416:
                # Range not satisfiable: the file we have is already
                # complete (or bigger than the server's copy).
                total = _total_from_headers(
                    getattr(exc, "headers", None) or {}, 0)
                if (existing and total and existing >= total
                        and _hash_file(dest).hexdigest() == MODEL_SHA256):
                    print(f"OK: {dest} ({existing:,} bytes, sha256 "
                          f"verified)")
                    return dest
                dest.unlink(missing_ok=True)
                last_error = "server refused the resume (HTTP 416)"
                continue
            last_error = f"HTTP {exc.code}: {exc.reason}"
        except (urllib.error.URLError, OSError, TimeoutError) as exc:
            last_error = str(exc)
        if attempt < max_attempts:
            print(f"  Attempt {attempt} failed ({last_error}) — retrying, "
                  f"resuming from what is already downloaded.")
            _sleep(RETRY_DELAY_SECONDS * attempt)
    raise SystemExit(_manual_download_note(dest, last_error or "unknown error"))


# --- CLI ------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Score stock vs TitanOCR recognisers on labelled crops.")
    parser.add_argument("--labels", default=str(_script_dir() / "labels.csv"),
                        help="labels.csv to score; default: labels.csv "
                             "under this folder")
    parser.add_argument("--crops", default=str(_script_dir() / "crops"),
                        help="folder holding the crops (words/ + lines/); "
                             "default: crops/ under this folder")
    parser.add_argument("--report", default=str(_script_dir() / "report.csv"),
                        help="where to write report.csv; default: "
                             "report.csv under this folder")
    parser.add_argument("--model", default=str(default_model_path()),
                        help="TitanOCR .onnx file; default: "
                             "models/titanocr/" + MODEL_FILENAME)
    parser.add_argument("--download", action="store_true",
                        help="download the TitanOCR model and exit")
    args = parser.parse_args(argv)

    if args.download:
        dest = download_model()
        try:
            TitanOCRRecognizer(dest)
            print("The model loads — ready to score.")
        except SystemExit as exc:
            print(f"Downloaded and hash-checked, but the model did not "
                  f"load: {exc}\nInstall onnxruntime first: "
                  f"pip install onnxruntime")
        return 0

    rows, skipped = load_labels(args.labels)
    if not rows:
        print(f"No labelled rows in {args.labels} — fill in the "
              f"'expected' column first (see README.md).")
        return 0
    stock = StockPaddleOCRRecognizer()
    titan = TitanOCRRecognizer(args.model)
    report_rows = score_labels(rows, args.crops, stock, titan)
    report_path = write_report(report_rows, args.report)
    print(f"Report written: {report_path}")
    print_summary(report_rows, aggregate(report_rows), skipped)
    return 0


if __name__ == "__main__":
    sys.exit(main())
