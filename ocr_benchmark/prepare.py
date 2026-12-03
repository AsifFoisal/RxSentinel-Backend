"""Photo folder -> word crops + line crops + labels.csv template.

Usage (from inside backend/ocr_benchmark/, activated .venv):
    python prepare.py                 # photos/ -> labelled/
    python prepare.py --photos <folder-or-photo> --out <folder>

For each photo, PaddleOCR detection (DBNet) finds the text regions.
Two crop sets are saved, clearly separated:

* ``crops/lines/`` — one image per detected line box (the detector's own
  line boxes; handwriting lines are what DBNet detects).
* ``crops/words/`` — one image per word, by splitting each line crop at
  wide blank column gaps (vertical-projection word splitting; see
  ``split_line_to_words``). It is a heuristic: cursive handwriting can
  merge or split a word wrongly. If a word crop is wrong, delete its row
  from labels.csv — or drop hand-made crops into crops/words/ and add
  rows by hand; score.py scores whatever labels.csv lists.

``labels.csv`` has columns ``crop, kind, expected`` — one row per crop,
``expected`` left EMPTY for Asif to fill in with the true text. Label
ONLY what he is sure of from the strip/photo; leave ``expected`` empty
for crops he cannot read. Those rows are skipped by scoring, never
guessed.

No network calls here. PaddleOCR is imported lazily, so the module
imports cleanly without it (the unit tests rely on that).
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}


def _script_dir() -> Path:
    return Path(__file__).resolve().parent


def iter_photo_files(photos: Path) -> list[Path]:
    """A single photo file, or every image in a folder (sorted)."""
    if photos.is_file():
        return [photos] if photos.suffix.lower() in IMAGE_SUFFIXES else []
    if photos.is_dir():
        return sorted(p for p in photos.iterdir()
                      if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)
    raise SystemExit(f"No such photo or folder: {photos}")


def _extract_boxes(result) -> list[list[list[float]]]:
    """Pull detection polygons out of a PaddleOCR result, in either API
    shape: 3.x predict() list-of-dicts (``dt_polys`` / ``det_polys`` /
    ``rec_polys``) or 2.x ocr() list-of-pages (``[box, (text, score)]``).
    Each box is a list of [x, y] points."""
    boxes: list[list[list[float]]] = []
    pages = result if isinstance(result, list) else [result]
    for page in pages:
        if isinstance(page, dict):
            res = page.get("res")
            if isinstance(res, dict):
                page = res
            for key in ("dt_polys", "det_polys", "rec_polys", "polys",
                        "boxes"):
                polys = page.get(key)
                if polys:
                    for poly in polys:
                        boxes.append([[float(x), float(y)] for x, y in poly])
                    break
        elif isinstance(page, list):
            for item in page or []:
                try:
                    box = item[0]
                except (TypeError, IndexError):
                    continue
                boxes.append([[float(x), float(y)] for x, y in box])
    return boxes


def _sort_boxes(boxes: list[list[list[float]]]) -> list[list[list[float]]]:
    """Reading order: top to bottom, then left to right."""
    return sorted(boxes, key=lambda b: (min(p[1] for p in b),
                                        min(p[0] for p in b)))


class PaddleOCRDetector:
    """Detection only, via the PaddleOCR install already on the machine.

    Uses the full PaddleOCR pipeline — the exact construction intake.py
    uses (FLAGS_use_mkldnn=0 + enable_mkldnn=False) — and takes its
    boxes, ignoring its readings. The 3.x TextDetection module is NOT
    used: on Asif's Windows machine its paddlex static runner runs
    oneDNN anyway and crashes (NotImplementedError:
    ConvertPirAttribute2RuntimeAttribute … DoubleAttribute), so the
    module path is unusable there even though the pipeline works."""

    def __init__(self, lang: str = "en"):
        import os
        # Paddle 3.x on Windows CPU crashes inside its oneDNN (MKLDNN)
        # kernels before OCR runs — force the plain CPU kernels. The flag
        # must be set before the first paddle import in the process.
        # (Same fix as intake.py's PaddleOCRReader.)
        os.environ.setdefault("FLAGS_use_mkldnn", "0")
        try:
            from paddleocr import PaddleOCR
        except ImportError as exc:
            raise SystemExit(
                "PaddleOCR is not installed. Install it on the demo machine:\n"
                "  pip install paddlepaddle paddleocr") from exc
        try:
            self._ocr = PaddleOCR(use_textline_orientation=True,
                                  lang=lang, enable_mkldnn=False)
        except TypeError:  # older paddleocr without the kwarg
            self._ocr = PaddleOCR(use_textline_orientation=True,
                                  lang=lang)

    def detect(self, image_path: str | Path) -> list[list[list[float]]]:
        """Detected text regions as polygons, in reading order."""
        path = str(image_path)
        if hasattr(self._ocr, "predict"):
            result = self._ocr.predict(path)
        else:
            result = self._ocr.ocr(path)
        return _sort_boxes(_extract_boxes(result))


def crop_polygon(image, polygon, pad: int = 2):
    """Axis-aligned crop of a detection polygon, with a small pad,
    clamped to the image. Returns None for a degenerate box."""
    xs = [p[0] for p in polygon]
    ys = [p[1] for p in polygon]
    x0 = max(0, int(min(xs)) - pad)
    y0 = max(0, int(min(ys)) - pad)
    x1 = min(image.width, int(max(xs)) + pad)
    y1 = min(image.height, int(max(ys)) + pad)
    if x1 - x0 < 2 or y1 - y0 < 2:
        return None
    return image.crop((x0, y0, x1, y1))


def split_line_to_words(line_image, min_gap: int | None = None
                        ) -> list[tuple[int, int]]:
    """Split one line crop into word spans (x0, x1) by vertical
    projection: columns with no dark pixels are gaps, and a gap at least
    ``min_gap`` wide starts a new word. Default min_gap is ~35% of the
    ink height (at least 5 px) — scaled to the text, not the image, so
    a loose crop does not change the split. The ratio is deliberately
    above the widest gap between two letters of one word, and below a
    real gap between words; cramped handwriting can still merge two
    words, and a wrong word crop is fixed by deleting its labels.csv
    row. Spans narrower than 3 px are dropped as specks. Returns []
    for a blank crop."""
    import numpy as np

    grey = np.asarray(line_image.convert("L"))
    ink = grey < 180  # dark pixels
    rows_with_ink = np.where(ink.any(axis=1))[0]
    if len(rows_with_ink) == 0:
        return []
    ink_height = int(rows_with_ink[-1] - rows_with_ink[0] + 1)
    if min_gap is None:
        min_gap = max(5, int(round(0.35 * ink_height)))
    col_ink = ink.any(axis=0)  # per-column: any dark pixel?
    spans: list[tuple[int, int]] = []
    start = None
    gap = 0
    for x, has_ink in enumerate(col_ink):
        if has_ink:
            if start is None:
                start = x
            gap = 0
        elif start is not None:
            gap += 1
            if gap >= min_gap:
                spans.append((start, x - gap))
                start = None
                gap = 0
    if start is not None:
        spans.append((start, len(col_ink)))
    return [(a, b) for a, b in spans if b - a >= 3]


def prepare_photos(photos: list[Path], out_dir: Path, detector,
                   min_gap: int | None = None) -> dict:
    """Run detection on every photo, save line + word crops, write
    labels.csv. Returns counts: photos, lines, words."""
    from PIL import Image

    crops_dir = out_dir / "crops"
    lines_dir = crops_dir / "lines"
    words_dir = crops_dir / "words"
    lines_dir.mkdir(parents=True, exist_ok=True)
    words_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    n_lines = n_words = 0
    for photo in photos:
        image = Image.open(photo).convert("RGB")
        boxes = detector.detect(photo)
        if not boxes:
            print(f"  {photo.name}: no text regions found — skipped")
            continue
        line_no = word_no = 0
        for polygon in boxes:
            line_crop = crop_polygon(image, polygon)
            if line_crop is None:
                continue
            line_no += 1
            n_lines += 1
            line_name = f"{photo.stem}_line_{line_no:02d}.png"
            line_crop.save(lines_dir / line_name)
            rows.append({"crop": f"lines/{line_name}", "kind": "line",
                         "expected": ""})
            for x0, x1 in split_line_to_words(line_crop, min_gap):
                word_no += 1
                n_words += 1
                word_name = f"{photo.stem}_word_{word_no:02d}.png"
                line_crop.crop((x0, 0, x1, line_crop.height)).save(
                    words_dir / word_name)
                rows.append({"crop": f"words/{word_name}", "kind": "word",
                             "expected": ""})
        print(f"  {photo.name}: {line_no} lines, {word_no} words")
    labels_path = out_dir / "labels.csv"
    with open(labels_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle,
                                fieldnames=["crop", "kind", "expected"])
        writer.writeheader()
        writer.writerows(rows)
    return {"photos": len(photos), "lines": n_lines, "words": n_words,
            "labels": labels_path}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Make word + line crops and a labels.csv template "
                    "from prescription photos.")
    parser.add_argument("--photos", default=str(_script_dir() / "photos"),
                        help="photo folder (or a single photo file); "
                             "default: photos/ under this folder")
    parser.add_argument("--out", default=str(_script_dir() / "labelled"),
                        help="output folder for crops/ + labels.csv; "
                             "default: labelled/ under this folder")
    parser.add_argument("--min-gap", type=int, default=None,
                        help="word-split gap in px (default: ~35%% of the "
                             "ink height, min 5)")
    args = parser.parse_args(argv)
    photos = iter_photo_files(Path(args.photos))
    if not photos:
        print(f"No photos found in {args.photos} "
              f"(jpg/jpeg/png/webp). Nothing to do.")
        return 0
    out_dir = Path(args.out)
    print(f"{len(photos)} photo(s) -> {out_dir}")
    detector = PaddleOCRDetector()
    counts = prepare_photos(photos, out_dir, detector, args.min_gap)
    print(f"\nDone: {counts['lines']} line crops, {counts['words']} word "
          f"crops, labels template at {counts['labels']}")
    print("Next step: fill in the 'expected' column in labels.csv — only "
          "what you are sure of — then run:\n  python score.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
