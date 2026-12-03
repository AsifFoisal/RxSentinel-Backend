"""Recognisers for the TitanOCR benchmark.

Two readers with the same interface — ``read(image_path) -> str``:

* ``TitanOCRRecognizer`` — the fine-tuned PP-OCRv5-CTC recogniser from
  Hugging Face (aravsaxena884/titanocr-handwriting-ppocrv5-ctc), run with
  raw onnxruntime. The loading path was verified live 2026-11-30 against
  the shipped file (see README.md, "Model-card facts"): input ``x`` of
  shape [N, 3, 48, W], BGR, (x/255 - 0.5) / 0.5; output ``fetch_name_0``
  [N, T, 18385]; class 0 is the CTC blank, classes 1..18383 are the
  dictionary read from the ONNX ``character`` metadata, class 18384 is
  an ASCII space. A live run read "Tridosil" as "tridosil" and "Pan D"
  as "pan D" (space in the right place) — the mapping is confirmed.
* ``StockPaddleOCRRecognizer`` — the stock recogniser from the PaddleOCR
  install already on the machine: the full PaddleOCR pipeline (the same
  construction intake.py uses). The 3.x TextRecognition module is NOT
  used — its paddlex static runner crashes on Windows oneDNN (Nov 30).

Heavy imports (onnxruntime, paddleocr) are lazy — inside the
constructors — so importing this module never fails on a machine
without them. The unit tests import this module with neither installed.
"""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path

# --- Model identity (from the model card, verified 2026-11-30) -----------
MODEL_REPO = "aravsaxena884/titanocr-handwriting-ppocrv5-ctc"
MODEL_FILENAME = "titanocr-hw-ctc-c1-clean.onnx"
MODEL_SHA256 = "871cea67c01ef1b8da079794746b1b2de7de7a8f5b599a8b0c7aeca7a5f31cf7"
MODEL_SIZE_BYTES = 84_533_007
MODEL_URL = (
    f"https://huggingface.co/{MODEL_REPO}/resolve/main/{MODEL_FILENAME}"
)

# PaddleOCR's CTC recogniser reads a crop at a fixed height of 48 px.
# (From the card: input x is [N, 3, 48, W].)
REC_HEIGHT = 48

# Input normalisation from the card: BGR, (x/255 - 0.5) / 0.5.
_NORM_MEAN = 0.5
_NORM_STD = 0.5


def default_model_path() -> Path:
    """Where the TitanOCR model lives: models/titanocr/ under this folder."""
    return Path(__file__).resolve().parent / "models" / "titanocr" / MODEL_FILENAME


# --- Scoring helpers (pure stdlib, used by score.py and the tests) --------

_WHITESPACE_RE = re.compile(r"\s+")


def normalize_text(text: str) -> str:
    """One normalisation for both recognisers before scoring: strip,
    collapse runs of whitespace to a single space, lowercase.

    Drug names differ only by case in practice, and the fine-tuned model
    reads lowercased ("Tridosil" -> "tridosil"), so scoring is
    case-insensitive. Whitespace is collapsed so a double space in a
    reading does not count as an error.
    """
    return _WHITESPACE_RE.sub(" ", (text or "").strip()).lower()


def levenshtein(a: str, b: str) -> int:
    """Plain edit distance (insert/delete/substitute cost 1)."""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        cur = [i]
        for j, cb in enumerate(b, start=1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1,
                           prev[j - 1] + (0 if ca == cb else 1)))
        prev = cur
    return prev[len(b)]


def cer(expected: str, reading: str) -> float | None:
    """Character error rate = Levenshtein / len(expected), on normalised
    text. 0.0 is an exact match; 1.0+ is possible for garbage (an empty
    reading scores 1.0). Returns None when expected is empty — such rows
    are skipped by scoring, never divided by zero."""
    expected = normalize_text(expected)
    if not expected:
        return None
    return levenshtein(expected, normalize_text(reading)) / len(expected)


def exact_match(expected: str, reading: str) -> bool:
    """True when the two readings agree after normalisation."""
    return normalize_text(expected) == normalize_text(reading)


def ctc_greedy_decode(logits, characters: list[str]) -> str:
    """Greedy CTC decode of one crop's per-frame logits.

    ``logits`` is a 2-D array [T, C] (one row per frame). Class layout,
    verified against the shipped model: 0 is the CTC blank, 1..N are the
    dictionary characters in order, N+1 is an ASCII space (C == N + 2).
    Consecutive repeats collapse, blanks are dropped.
    """
    import numpy as np

    n_classes = len(characters) + 2
    if logits.shape[1] != n_classes:
        raise ValueError(
            f"Logits have {logits.shape[1]} classes but the dictionary "
            f"has {len(characters)} entries (expected {n_classes} = "
            f"blank + dictionary + space). The model file does not match "
            f"the layout this benchmark was verified against.")
    best = np.argmax(logits, axis=1)
    out: list[str] = []
    prev = None
    for idx in best:
        idx = int(idx)
        if idx != prev and idx != 0:
            out.append(" " if idx == len(characters) + 1
                       else characters[idx - 1])
        prev = idx
    return "".join(out)


# --- TitanOCR (onnxruntime, verified live 2026-11-30) ---------------------


class TitanOCRRecognizer:
    """The fine-tuned PP-OCRv5-CTC recogniser, run with onnxruntime.

    Preprocessing is exactly what the card states: resize the crop to
    height 48 keeping the aspect ratio, BGR order, (x/255 - 0.5) / 0.5.
    The character dictionary is read from the ONNX ``character`` metadata
    at load time — it is the full PP-OCRv5 multilingual set (18,383
    entries), not a small Latin list.
    """

    def __init__(self, model_path: str | Path | None = None):
        self.model_path = Path(model_path) if model_path else default_model_path()
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise SystemExit(
                "onnxruntime is not installed. Install it in the "
                "activated .venv:\n  pip install onnxruntime") from exc
        if not self.model_path.is_file():
            raise SystemExit(
                f"TitanOCR model not found: {self.model_path}\n"
                f"Download it first:\n  python score.py --download")
        self._session = ort.InferenceSession(
            str(self.model_path), providers=["CPUExecutionProvider"])
        self._input_name = self._session.get_inputs()[0].name
        self._output_name = self._session.get_outputs()[0].name
        meta = self._session.get_modelmeta().custom_metadata_map
        if "character" not in meta:
            raise SystemExit(
                f"The model file {self.model_path} has no 'character' "
                f"metadata — it is not the TitanOCR export this benchmark "
                f"was verified against.")
        self.characters = meta["character"].split("\n")
        out_classes = self._session.get_outputs()[0].shape[2]
        if out_classes != len(self.characters) + 2:
            raise SystemExit(
                f"Model output has {out_classes} classes but the "
                f"dictionary has {len(self.characters)} entries "
                f"(expected blank + dictionary + space).")

    def read(self, image_path: str | Path) -> str:
        """Read one crop image. Returns the recognised text (possibly
        empty on a blank crop). Raises on a bad image file."""
        import numpy as np
        from PIL import Image

        image = Image.open(image_path).convert("RGB")
        width, height = image.size
        new_width = max(1, int(round(width * REC_HEIGHT / height)))
        image = image.resize((new_width, REC_HEIGHT), Image.BILINEAR)
        arr = np.asarray(image).astype(np.float32)  # H, W, 3 (RGB)
        arr = arr[:, :, ::-1]  # -> BGR, as the card states
        arr = (arr / 255.0 - _NORM_MEAN) / _NORM_STD
        arr = arr.transpose(2, 0, 1)[None, :, :, :]  # N, 3, 48, W
        logits = self._session.run(
            [self._output_name], {self._input_name: arr})[0][0]
        return ctc_greedy_decode(logits, self.characters)


# --- Stock PaddleOCR -------------------------------------------------------


def _extract_texts(result) -> list[str]:
    """Pull recognised texts out of a PaddleOCR result, in either API
    shape: 3.x predict() list-of-dicts (``res`` -> ``rec_text`` or
    ``rec_texts``) or 2.x ocr() list-of-pages (``[box, (text, score)]``).
    Mirrors the defensive parsing in intake.py's PaddleOCRReader."""
    texts: list[str] = []
    pages = result if isinstance(result, list) else [result]
    for page in pages:
        if isinstance(page, dict):
            res = page.get("res")
            if isinstance(res, dict) and res.get("rec_text"):
                texts.append(str(res["rec_text"]))
                continue
            for text in page.get("rec_texts") or []:
                if text and str(text).strip():
                    texts.append(str(text))
            if page.get("rec_text") and str(page["rec_text"]).strip():
                texts.append(str(page["rec_text"]))
        elif isinstance(page, list):
            for item in page or []:
                try:
                    text = item[1][0]
                except (TypeError, IndexError):
                    continue
                if text and str(text).strip():
                    texts.append(str(text))
    return texts


class StockPaddleOCRRecognizer:
    """The stock recogniser from the PaddleOCR install already on the
    machine — the full PaddleOCR pipeline, the same construction
    intake.py uses (FLAGS_use_mkldnn=0 + enable_mkldnn=False). This is
    the baseline "what the app uses today": on Asif's install the
    pipeline defaults to PP-OCRv6 models (per his Nov 29 log), not the
    card's v5 baseline — but the honest comparison for wiring it in.
    The 3.x TextRecognition module is NOT used: like TextDetection, its
    paddlex static runner runs oneDNN anyway and crashes on this
    Windows machine (see prepare.py's PaddleOCRDetector)."""

    def __init__(self, lang: str = "en"):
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

    def read(self, image_path: str | Path) -> str:
        """Read one crop. Several texts detected in one crop are joined
        with a single space (a line crop can split into two boxes)."""
        path = str(image_path)
        if hasattr(self._ocr, "predict"):
            result = self._ocr.predict(path)
        else:
            result = self._ocr.ocr(path)
        texts = [t.strip() for t in _extract_texts(result) if t.strip()]
        return " ".join(texts)
