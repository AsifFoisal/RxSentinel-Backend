"""Fill in labels.csv automatically with the vision LLM.

prepare.py makes the crops and an empty labels.csv template; filling
the ``expected`` column by hand is the slow part (282 rows for two
photos). This script does it instead: it batches crops into numbered
contact sheets, sends each sheet to the vision provider the app
already uses (River AI, from backend/.env), asks it to transcribe
each numbered cell exactly as written, and writes the answers into
labels.csv.

    python auto_label.py                              # labels.csv + crops/
    python auto_label.py --labels labelled/labels.csv --crops labelled/crops
    python auto_label.py --kinds words               # word crops only
    python auto_label.py --force                     # refill already-labelled rows

Rules:
* Only blank ``expected`` cells are filled, unless --force is given —
  your own labels are never overwritten by accident.
* A cell the model cannot read stays blank (never guessed) and is
  listed at the end, so you only hand-check those.
* The sheets are saved under <labels-dir>/sheets/ and every auto
  label is recorded in <labels-dir>/auto_labels.json, so you can see
  exactly what the model was shown and what it said.

Honest caveat: auto labels are the vision model's reading, not
verified truth — the model can misread a word, just like TitanOCR or
stock can. Spot-check the medicine words before trusting the verdict.
The TitanOCR-vs-stock COMPARISON stays valid either way, because both
recognisers are scored against the same labels; only the absolute
accuracy numbers move with label errors. That comparison is what the
wire-it-in decision rests on.
"""

from __future__ import annotations

import argparse
import base64
import csv
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

SHEET_PROMPT = (
    "These are numbered crops of handwritten text from a prescription. "
    "For each numbered cell, transcribe EXACTLY what is written, letter "
    "by letter. Do not correct spelling, do not expand abbreviations, "
    "do not guess a medicine name. If a cell is unreadable or contains "
    "no text, return an empty string for it. Reply with ONLY a JSON "
    "object mapping the cell number to its transcription, for example "
    '{"1": "Napa", "2": ""}.'
)

# Cells per sheet, by kind: word crops are small, line crops are wide.
SHEET_LAYOUT = {
    "word": {"cols": 4, "rows": 5, "cell_w": 260, "cell_h": 110},
    "line": {"cols": 2, "rows": 5, "cell_w": 520, "cell_h": 110},
}
NUMBER_BAR_H = 20


def _script_dir() -> Path:
    return Path(__file__).resolve().parent


def _load_dotenv(path: Path | None = None) -> None:
    """Read backend/.env (the same file the app uses) into os.environ.
    KEY=VALUE lines only, # comments skipped, existing environment
    variables win."""
    env_path = path or _script_dir().parent / ".env"
    if not env_path.is_file():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key, value = key.strip(), value.strip().strip("\"'")
        if key and key not in os.environ:
            os.environ[key] = value


def parse_sheet_reply(content: str) -> dict[str, str]:
    """Pull the {number: transcription} object out of a model reply.
    Tolerates fences and surrounding prose; anything unparseable
    returns {} (rows stay blank, never guessed)."""
    if not isinstance(content, str):
        return {}
    start = content.find("{")
    end = content.rfind("}")
    if start < 0 or end <= start:
        return {}
    try:
        parsed = json.loads(content[start:end + 1])
    except json.JSONDecodeError:
        return {}
    if not isinstance(parsed, dict):
        return {}
    out: dict[str, str] = {}
    for key, value in parsed.items():
        if isinstance(value, str):
            out[str(key).strip()] = value.strip()
    return out


class VisionLabeller:
    """The vision provider the app already uses, asked to transcribe
    contact sheets. ``post`` is injectable for tests: a callable
    taking the request payload dict and returning the reply content
    string."""

    def __init__(self, base_url: str | None = None,
                 api_key: str | None = None,
                 model: str | None = None, post=None):
        _load_dotenv()
        self.base_url = (base_url or os.environ.get("LLM_BASE_URL", "")).rstrip("/")
        self.model = model or os.environ.get("LLM_MODEL", "")
        self.api_key = api_key or os.environ.get("LLM_API_KEY", "")
        self._post = post
        missing = [n for n, v in (("LLM_BASE_URL", self.base_url),
                                  ("LLM_MODEL", self.model),
                                  ("LLM_API_KEY", self.api_key)) if not v]
        if missing:
            raise SystemExit(
                "Vision provider half-configured, missing: "
                + ", ".join(missing) + ".\n"
                "Put LLM_BASE_URL, LLM_MODEL and LLM_API_KEY in backend/.env "
                "(the same values the app uses) or pass "
                "--base-url / --model / --api-key.")
        if not self.base_url.endswith("/chat/completions"):
            self.base_url += "/chat/completions"

    def _real_post(self, payload: dict) -> str:
        data = json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(
            self.base_url, data=data,
            headers={"Content-Type": "application/json",
                     "Authorization": f"Bearer {self.api_key}"},
            method="POST")
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                body = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", "replace").strip()[:300]
            raise RuntimeError(
                f"HTTP {exc.code} from {self.base_url}: {detail}") from exc
        except OSError as exc:
            raise RuntimeError(f"Could not reach {self.base_url}: {exc}") from exc
        try:
            content = body["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise ValueError(
                f"Unusable reply from {self.base_url}: "
                f"{json.dumps(body)[:300]}") from exc
        if not isinstance(content, str) or not content.strip():
            raise ValueError(f"Empty reply from {self.base_url}")
        return content

    def transcribe_sheet(self, sheet_path: str | Path) -> dict[str, str]:
        """Send one contact sheet; returns {cell number: transcription}.
        A failed call or unusable reply returns {} — the caller leaves
        those rows blank and continues with the next sheet."""
        b64 = base64.b64encode(Path(sheet_path).read_bytes()).decode()
        payload = {"model": self.model,
                   "messages": [{"role": "user", "content": [
                       {"type": "text", "text": SHEET_PROMPT},
                       {"type": "image_url", "image_url": {
                           "url": f"data:image/png;base64,{b64}"}}]}],
                   "temperature": 0}
        try:
            content = (self._post(payload) if self._post is not None
                       else self._real_post(payload))
        except Exception as exc:  # noqa: BLE001 - one bad sheet must not kill the run
            print(f"  sheet {Path(sheet_path).name}: vision call failed "
                  f"({exc}) — rows left blank", file=sys.stderr)
            return {}
        return parse_sheet_reply(content)


def build_sheet(crop_paths: list[Path], layout: dict):
    """Numbered contact sheet: one cell per crop, the cell number in a
    dark bar at the top of the cell. Crops are scaled to fit their
    cell, keeping aspect ratio (small crops are enlarged up to 4x so
    the handwriting stays legible). A crop that cannot be opened
    leaves its cell empty — the model returns "" for it."""
    from PIL import Image, ImageDraw

    cols, rows = layout["cols"], layout["rows"]
    cell_w, cell_h = layout["cell_w"], layout["cell_h"]
    sheet = Image.new("RGB", (cols * cell_w, rows * cell_h), "white")
    draw = ImageDraw.Draw(sheet)
    for idx, crop_path in enumerate(crop_paths):
        col, row = idx % cols, idx // cols
        x0, y0 = col * cell_w, row * cell_h
        draw.rectangle([x0, y0, x0 + cell_w - 1, y0 + NUMBER_BAR_H - 1],
                       fill=(30, 30, 30))
        draw.text((x0 + 6, y0 + 4), str(idx + 1), fill="white")
        try:
            crop = Image.open(crop_path).convert("RGB")
        except Exception:  # noqa: BLE001 - an unreadable crop is an empty cell
            continue
        max_w, max_h = cell_w - 8, cell_h - NUMBER_BAR_H - 8
        scale = min(max_w / max(crop.width, 1), max_h / max(crop.height, 1))
        scale = min(max(scale, 0.1), 4.0)
        new_size = (max(1, round(crop.width * scale)),
                    max(1, round(crop.height * scale)))
        crop = crop.resize(new_size, Image.LANCZOS)
        px = x0 + (cell_w - crop.width) // 2
        py = y0 + NUMBER_BAR_H + (cell_h - NUMBER_BAR_H - crop.height) // 2
        sheet.paste(crop, (px, py))
    return sheet


def read_labels(path: str | Path) -> list[dict]:
    """All rows of labels.csv in order, with their original values.
    A missing file or missing columns is a clear error (SystemExit
    with instructions), not a traceback."""
    path = Path(path)
    if not path.is_file():
        raise SystemExit(
            f"Labels file not found: {path}\n"
            f"Run prepare.py first to make crops + labels.csv.")
    with open(path, newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or not {"crop", "kind", "expected"}.issubset(
                {f.strip() for f in reader.fieldnames}):
            raise SystemExit(
                f"{path} must have columns: crop, kind, expected "
                f"(found: {reader.fieldnames}).")
        rows: list[dict] = []
        for raw in reader:
            rows.append({"crop": (raw.get("crop") or "").strip(),
                         "kind": (raw.get("kind") or "").strip(),
                         "expected": (raw.get("expected") or "").strip()})
    return rows


def write_labels(path: str | Path, rows: list[dict]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle,
                                fieldnames=["crop", "kind", "expected"])
        writer.writeheader()
        for row in rows:
            writer.writerow({"crop": row["crop"], "kind": row["kind"],
                             "expected": row["expected"]})


def auto_label(rows: list[dict], crops_dir: str | Path, labeller,
               kinds: tuple[str, ...] = ("word", "line"),
               force: bool = False,
               sheets_dir: str | Path | None = None
               ) -> tuple[int, list[str], list[dict]]:
    """Fill blank ``expected`` cells from the vision labeller. Mutates
    ``rows`` in place. Returns (filled count, crops left blank,
    audit entries). Sheets are saved under ``sheets_dir`` when given
    (one PNG per batch, named <kind>_sheet_<n>.png)."""
    crops_dir = Path(crops_dir)
    todo = [r for r in rows if r["kind"] in kinds
            and (force or not r["expected"]) and r["crop"]]
    filled = 0
    left_blank: list[str] = []
    audit: list[dict] = []
    if sheets_dir is not None:
        sheets_dir = Path(sheets_dir)
        sheets_dir.mkdir(parents=True, exist_ok=True)
    for kind in kinds:
        kind_rows = [r for r in todo if r["kind"] == kind]
        layout = SHEET_LAYOUT.get(kind)
        if not kind_rows or layout is None:
            continue
        per_sheet = layout["cols"] * layout["rows"]
        for start in range(0, len(kind_rows), per_sheet):
            batch = kind_rows[start:start + per_sheet]
            sheet_name = f"{kind}_sheet_{start // per_sheet + 1:02d}.png"
            sheet_path = (sheets_dir / sheet_name) if sheets_dir is not None \
                else Path(sheet_name)
            build_sheet([crops_dir / r["crop"] for r in batch],
                        layout).save(sheet_path)
            results = labeller.transcribe_sheet(sheet_path)
            for idx, row in enumerate(batch):
                text = results.get(str(idx + 1), "")
                if text:
                    row["expected"] = text
                    filled += 1
                    audit.append({"crop": row["crop"], "kind": kind,
                                  "expected": text, "sheet": sheet_name})
                else:
                    left_blank.append(row["crop"])
    return filled, left_blank, audit


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Fill labels.csv automatically with the vision LLM.")
    parser.add_argument("--labels", default="labels.csv",
                        help="labels.csv to fill (default: labels.csv)")
    parser.add_argument("--crops", default="crops",
                        help="crops folder (default: crops)")
    parser.add_argument("--kinds", default="word,line",
                        help="comma-separated kinds to label: word, line "
                             "(default: word,line)")
    parser.add_argument("--force", action="store_true",
                        help="refill rows that already have an expected value")
    parser.add_argument("--base-url", default=None,
                        help="vision provider base URL (default: LLM_BASE_URL from backend/.env)")
    parser.add_argument("--api-key", default=None,
                        help="vision provider API key (default: LLM_API_KEY from backend/.env)")
    parser.add_argument("--model", default=None,
                        help="vision model (default: LLM_MODEL from backend/.env)")
    args = parser.parse_args(argv)

    labels_path = Path(args.labels)
    kinds = tuple(k.strip() for k in args.kinds.split(",") if k.strip())
    rows = read_labels(labels_path)
    kept = sum(1 for r in rows if r["expected"])
    labeller = VisionLabeller(base_url=args.base_url,
                              api_key=args.api_key, model=args.model)
    sheets_dir = labels_path.parent / "sheets"
    filled, left_blank, audit = auto_label(
        rows, args.crops, labeller, kinds=kinds, force=args.force,
        sheets_dir=sheets_dir)
    write_labels(labels_path, rows)
    audit_path = labels_path.parent / "auto_labels.json"
    audit_path.write_text(json.dumps(audit, indent=2, ensure_ascii=False),
                          encoding="utf-8")

    print(f"Auto-labelled {filled} rows into {labels_path}.")
    if kept:
        print(f"Kept {kept} of your own labels untouched.")
    if left_blank:
        print(f"{len(left_blank)} rows left blank (unreadable) — "
              f"fill those by hand if you want them scored:")
        for crop in left_blank[:20]:
            print(f"  {crop}")
        if len(left_blank) > 20:
            print(f"  ... and {len(left_blank) - 20} more")
    print(f"Sheets saved in {sheets_dir}/; every auto label in {audit_path}.")
    print("These are the vision model's readings, not verified truth — "
          "spot-check the medicine words, then run:")
    print(f"  python score.py --labels {labels_path} "
          f"--crops {args.crops} --report {labels_path.parent / 'report.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
