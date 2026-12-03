# TitanOCR benchmark — does the fine-tuned recogniser read YOUR photos better?

A small standalone test harness. It answers one question with Asif's own
prescription photos: **does the TitanOCR PP-OCRv5-CTC recogniser
(fine-tuned on Bangladeshi prescriptions) read his photos better than
the stock PP-OCRv5 recogniser he already has?**

It is a test, NOT a change to the app. It does not touch `api.py`,
`intake.py`, `safety_engine.py`, or the database. The whole folder can
be deleted without affecting RxSentinel.

## What it proves — and what it does NOT prove

* It proves (or disproves) that TitanOCR beats stock **on the photos
  Asif labels**. That is the only number that matters for wiring it in.
* It does NOT prove the card's numbers: the card's 61.7% vs 11.7% exact
  match is on **60 word crops** — a tiny dev set, wide error bars, and
  the author calls it "development evidence — not an accuracy claim".
* Word crops and line crops are scored **separately and never mixed**.
  The model was trained on single-word crops; on whole lines it drops
  spaces and invents characters, and the card says it is worse than
  stock on real prescription lines. A good word score says nothing
  about lines.
* Three photos is a start, not a verdict. Labelling is the slow part.
  Add more photos over time before trusting the numbers.

## Model-card facts (read live 2026-11-30)

Model: `aravsaxena884/titanocr-handwriting-ppocrv5-ctc` (Hugging Face),
Apache-2.0, free. PP-OCRv5 server recogniser fine-tuned on RxHandBD
Train_Set (3,675 word crops from real Bangladeshi doctors), 60 epochs,
batch 64, lr 0.0002, Tesla T4. In-run validation 8.3% → 44.6%.

Files in the repo:

| File | What | Size | sha256 |
| --- | --- | --- | --- |
| `titanocr-hw-ctc-c1.onnx` | CTC recogniser (raw export) | 214,722,913 | `cf4390c4…` |
| `titanocr-hw-ctc-c1-clean.onnx` | same, cleaned — **use this** | 84,533,007 | `871cea67c01ef1b8da079794746b1b2de7de7a8f5b599a8b0c7aeca7a5f31cf7` |

(The raw export is slow and keeps a dead training head; the `-clean`
file reads identically and is 84.5 MB instead of 215 MB.)

**Loading path — verified live, not guessed.** PaddleOCR's `rec_model_dir`
does NOT load this: it takes Paddle `.pdmodel` files, not ONNX. The card
says the dictionary is embedded as the `character` metadata "so RapidOCR
loads it like PP-OCR's own exports". This harness uses **raw onnxruntime**
instead of RapidOCR (one small standard package, full control, no hidden
detection pass), with exactly the preprocessing the card states:

* input `x`, shape `[N, 3, 48, W]`, BGR, `(x/255 - 0.5) / 0.5`;
* output `fetch_name_0`, shape `[N, T, 18385]`;
* class 0 = CTC blank, classes 1..18383 = the dictionary from the ONNX
  `character` metadata (the full PP-OCRv5 multilingual set, 18,383
  entries — digits at 16162–16171, Latin letters at 16178–16233),
  class 18384 = ASCII space.

Verified by a real run of the shipped file: it read a rendered
"Tridosil" as "tridosil" and "Pan D" as "pan D" (space in the right
place), and a three-word line as "napaextra50o" — lines degrade exactly
as the card warns. The download step checks the sha256 above.

**Stock baseline.** The stock reader is the full `PaddleOCR` pipeline —
the same construction `intake.py` uses — so the baseline is "what the
app uses today". On Asif's install the pipeline defaults to PP-OCRv6
models (per his Nov 29 log), not the card's v5 baseline. The 3.x
`TextDetection` / `TextRecognition` modules are deliberately NOT used:
on his Windows machine their paddlex static runner runs oneDNN anyway
and crashes at inference (Nov 30: `NotImplementedError:
ConvertPirAttribute2RuntimeAttribute … DoubleAttribute`), while the
pipeline works.

## The 3 commands (Windows, from inside `backend/`)

```bat
cd C:\Users\Asif\OneDrive\Desktop\Porasona\4.1\AI\Lab\MED\Sentinel\backend
.\.venv\Scripts\activate
pip install onnxruntime
cd ocr_benchmark

python score.py --download
```

This fetches `titanocr-hw-ctc-c1-clean.onnx` into
`ocr_benchmark\models\titanocr\` and checks its sha256. If the download
is interrupted (Ctrl+C, dropped connection), just run the same command
again — it resumes from where it stopped instead of starting over, and
a dropped connection is retried automatically (3 attempts). If the
download fails outright it prints the manual-download URL and
destination instead of a traceback. The model is NOT in the delivery
— 84 MB, fetched here.

```bat
REM put the photos in ocr_benchmark\photos\ first
python prepare.py
```

Detection (PaddleOCR DBNet) finds the text regions and saves two crop
sets under `labelled\crops\` — `lines\` (one per detected line box) and
`words\` (each line split into words at wide blank gaps) — plus
`labelled\labels.csv` with columns `crop, kind, expected` and `expected`
left empty.

```bat
REM fill in labels.csv, then:
python score.py --labels labelled\labels.csv --crops labelled\crops --report labelled\report.csv
```

## How to label

* Start with the 3 photos already on hand: the Indian prescription
  (Dr Moumita Debnath), the Pranto prescription, and the Khulna Eye
  Hospital prescription. The harness works with just a few photos.
* One row per crop. Fill in `expected` with the true text — **only what
  you are sure of from the strip or photo**. Leave `expected` empty for
  crops you cannot read; those rows are skipped by scoring, never
  guessed.
* Word splitting is a heuristic (gap-based). If a word crop is wrong —
  two words merged, one word split in two — delete its row from
  `labels.csv`. You can also drop hand-made crops into `crops\words\`
  and add rows by hand; scoring only cares about what `labels.csv`
  lists. `--min-gap` on prepare.py tunes the split (px; default ~35%
  of the ink height).

## Auto-labelling (no hand work)

`auto_label.py` fills `expected` for you: it batches crops into
numbered contact sheets (20 word crops or 10 line crops per sheet),
sends each sheet to the vision provider the app already uses (River
AI, from `backend/.env`), and writes the model's transcriptions
into `labels.csv`.

```
python auto_label.py --labels labelled\labels.csv --crops labelled\crops
python auto_label.py --labels labelled\labels.csv --crops labelled\crops --kinds words
```

Only blank rows are filled — your own labels are never overwritten
(`--force` refills them). A cell the model cannot read stays blank
and is listed at the end, so you only hand-check those. The sheets
are saved under `labelled\sheets\` and every auto label is recorded
in `labelled\auto_labels.json`.

Caveat: auto labels are the vision model's reading, not verified
truth — spot-check the medicine words before trusting the verdict.
The TitanOCR-vs-stock comparison stays valid either way, because both
recognisers are scored against the same labels; only the absolute
accuracy numbers move with label errors.

## How to read the report

`report.csv` has one row per crop: `crop, kind, expected, stock,
stock_exact, stock_cer, titan, titan_exact, titan_cer, note`. The
console prints the aggregates and the 10 worst TitanOCR misses
(expected vs read) so the failure shape is visible at a glance.

* Look at **word crops first** — that is what the model was trained on.
  Line crops are a separate, harder question.
* Compare **exact %** (higher is better) and **mean CER** (lower is
  better) for stock vs titan, per kind.
* **Rule of thumb: if TitanOCR does not clearly beat stock on YOUR word
  crops — clearly higher exact % and clearly lower mean CER — do not
  wire it in.** With only a few dozen crops, a small difference is
  noise; add more photos before deciding.

## If it wins — the next step (NOT part of this build)

Swap the recogniser in `intake.py`'s PaddleOCR path to the TitanOCR
model, behind a flag, so the old path stays one switch away. That is a
separate job, only if this benchmark says the model earns it.

## Files

| File | What |
| --- | --- |
| `recognisers.py` | Both readers (`read(path) -> str`), normalisation, CER, CTC decode, model identity |
| `prepare.py` | Photos -> word/line crops + `labels.csv` template |
| `score.py` | Labels -> stock vs TitanOCR comparison + `report.csv`; `--download` fetches the model |
| `test_benchmark.py` | Offline unit tests (stubs/fakes only): `python test_benchmark.py` |
| `README.md` | This file |
