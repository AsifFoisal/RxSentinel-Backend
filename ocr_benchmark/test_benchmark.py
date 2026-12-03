"""Offline unit tests for the TitanOCR benchmark harness.

No PaddleOCR, no model download, no network in these tests — recognisers
are stubs/fakes and crops are tiny images rendered with Pillow.

Run from inside backend/ocr_benchmark/:
    python test_benchmark.py

Run each test file individually — passing several filenames to one
python invocation makes unittest treat the extras as test names and
error (known gotcha in this project).
"""

from __future__ import annotations

import csv
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import auto_label  # noqa: E402
import prepare  # noqa: E402
import recognisers  # noqa: E402
import score  # noqa: E402


# --- CER / normalisation --------------------------------------------------


class TestCer(unittest.TestCase):
    def test_exact_match_is_zero(self):
        self.assertEqual(recognisers.cer("Tridosil", "Tridosil"), 0.0)

    def test_one_substitution_in_five_chars_is_0_2(self):
        # "Seclo" vs "Seclx": one substitution, len 5 -> 1/5 = 0.2.
        self.assertAlmostEqual(recognisers.cer("Seclo", "Seclx"), 0.2)

    def test_empty_reading_is_1(self):
        self.assertEqual(recognisers.cer("Napa", ""), 1.0)

    def test_empty_expected_is_none_not_division_by_zero(self):
        self.assertIsNone(recognisers.cer("", "Napa"))

    def test_insertion_and_deletion(self):
        # "Pan D" vs "PanD": one deletion, len 5 -> 0.2 (after
        # normalisation both are compared lowercased, space kept).
        self.assertAlmostEqual(recognisers.cer("Pan D", "PanD"), 0.2)
        # "Napa" vs "Napa Extra": 6 insertions, len 10 -> 0.6.
        self.assertAlmostEqual(recognisers.cer("Napa Extra", "Napa"), 0.6)


class TestNormalise(unittest.TestCase):
    def test_case_and_surrounding_space_do_not_matter(self):
        self.assertTrue(recognisers.exact_match("  Tridosil ", "tridosil"))

    def test_internal_whitespace_runs_collapse(self):
        self.assertTrue(recognisers.exact_match("Pan  D", "pan d"))

    def test_real_difference_still_fails(self):
        self.assertFalse(recognisers.exact_match("Tredosil", "Tridosil"))


class TestCtcGreedyDecode(unittest.TestCase):
    def test_collapse_repeats_drop_blank_keep_space(self):
        # Fake dictionary ["a", "b"]: classes 0=blank, 1=a, 2=b, 3=space.
        chars = ["a", "b"]
        frames = [1, 1, 0, 2, 3, 3, 2]  # -> a, b, space, b
        logits = np.zeros((len(frames), 4), dtype=np.float32)
        for i, cls in enumerate(frames):
            logits[i, cls] = 1.0
        self.assertEqual(
            recognisers.ctc_greedy_decode(logits, chars), "ab b")

    def test_wrong_class_count_is_an_error(self):
        logits = np.zeros((3, 5), dtype=np.float32)
        with self.assertRaises(ValueError):
            recognisers.ctc_greedy_decode(logits, ["a", "b"])


class TestModelConstants(unittest.TestCase):
    def test_download_identity_matches_the_card(self):
        self.assertEqual(recognisers.MODEL_FILENAME,
                         "titanocr-hw-ctc-c1-clean.onnx")
        self.assertEqual(
            recognisers.MODEL_SHA256,
            "871cea67c01ef1b8da079794746b1b2de7de7a8f5b599a8b0c7aeca7a5f31cf7")
        self.assertIn(recognisers.MODEL_FILENAME, recognisers.MODEL_URL)
        self.assertIn("aravsaxena884/titanocr-handwriting-ppocrv5-ctc",
                      recognisers.MODEL_URL)


# --- Labels parsing -------------------------------------------------------


class TestLoadLabels(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def _write(self, name, text):
        path = self.dir / name
        path.write_text(text, encoding="utf-8")
        return path

    def test_empty_expected_rows_are_skipped_and_counted(self):
        path = self._write("labels.csv",
                           "crop,kind,expected\n"
                           "words/a.png,word,Tridosil\n"
                           "words/b.png,word,\n"
                           "lines/c.png,line,Pan D\n")
        rows, skipped = score.load_labels(path)
        self.assertEqual(len(rows), 2)
        self.assertEqual(skipped, 1)
        self.assertEqual(rows[0]["expected"], "Tridosil")

    def test_missing_file_is_a_clear_error_not_a_traceback(self):
        with self.assertRaises(SystemExit) as ctx:
            score.load_labels(self.dir / "nope.csv")
        self.assertIn("not found", str(ctx.exception))

    def test_missing_columns_are_a_clear_error(self):
        path = self._write("labels.csv", "crop,expected\nwords/a.png,X\n")
        with self.assertRaises(SystemExit) as ctx:
            score.load_labels(path)
        self.assertIn("crop, kind, expected", str(ctx.exception))


# --- Scoring aggregation --------------------------------------------------


class StubRecognizer:
    """Fake recogniser: returns a fixed reading per crop filename,
    or raises for names in ``fail_on``."""

    def __init__(self, readings, fail_on=()):
        self.readings = readings
        self.fail_on = set(fail_on)

    def read(self, path):
        name = Path(path).name
        if name in self.fail_on:
            raise RuntimeError("fake read failure")
        return self.readings.get(name, "")


def _fake_rows():
    return [
        {"crop": "words/w1.png", "kind": "word", "expected": "Tridosil"},
        {"crop": "words/w2.png", "kind": "word", "expected": "Napa"},
        {"crop": "words/w3.png", "kind": "word", "expected": "Seclo"},
        {"crop": "words/w4.png", "kind": "word", "expected": "Pan D"},
        {"crop": "lines/l1.png", "kind": "line", "expected": "Pan D"},
        {"crop": "lines/l2.png", "kind": "line", "expected": "Napa Extra"},
    ]


class TestScoreLabels(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        for sub in ("words", "lines"):
            (self.dir / sub).mkdir()
            for name in ("w1.png", "w2.png", "w3.png", "w4.png",
                         "l1.png", "l2.png"):
                (self.dir / sub / name).write_bytes(b"fake-image")

    def tearDown(self):
        self.tmp.cleanup()

    def test_words_and_lines_are_scored_separately(self):
        # Stock: right on 2/4 words and 1/2 lines.
        # Titan: right on 3/4 words and 2/2 lines.
        stock = StubRecognizer({
            "w1.png": "Tridosil", "w2.png": "Napa", "w3.png": "Seclx",
            "w4.png": "Pan", "l1.png": "Pan D", "l2.png": "Napa"})
        titan = StubRecognizer({
            "w1.png": "Tridosil", "w2.png": "Napa", "w3.png": "Seclo",
            "w4.png": "Pan", "l1.png": "Pan D", "l2.png": "Napa Extra"})
        rows = score.score_labels(_fake_rows(), self.dir, stock, titan)
        self.assertEqual(len(rows), 6)
        agg = score.aggregate(rows)
        # Words and lines are NOT mixed: word exact 50% stock / 75%
        # titan; line exact 50% stock / 100% titan.
        self.assertAlmostEqual(agg["word"]["stock_exact_pct"], 50.0)
        self.assertAlmostEqual(agg["word"]["titan_exact_pct"], 75.0)
        self.assertAlmostEqual(agg["line"]["stock_exact_pct"], 50.0)
        self.assertAlmostEqual(agg["line"]["titan_exact_pct"], 100.0)
        # Mean CER per kind: word stock misses are w3 (0.2) and w4 (0.4:
        # "Pan D" vs "Pan" is 2 edits in 5 chars); word titan misses
        # only w4 (0.4). Line stock misses only l2 (0.6).
        self.assertAlmostEqual(agg["word"]["stock_mean_cer"], 0.15)
        self.assertAlmostEqual(agg["word"]["titan_mean_cer"], 0.1)
        self.assertAlmostEqual(agg["line"]["stock_mean_cer"], 0.3)
        self.assertAlmostEqual(agg["line"]["titan_mean_cer"], 0.0)

    def test_crop_failure_records_empty_reading_and_continues(self):
        stock = StubRecognizer({"w1.png": "Tridosil"}, fail_on={"w2.png"})
        titan = StubRecognizer({"w1.png": "Tridosil", "w2.png": "Napa"})
        rows = score.score_labels(_fake_rows()[:2], self.dir, stock, titan)
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[1]["stock"], "")
        self.assertIn("read failed", rows[1]["note"])
        self.assertEqual(rows[1]["titan"], "Napa")

    def test_missing_crop_file_is_recorded_not_fatal(self):
        stock = StubRecognizer({})
        titan = StubRecognizer({})
        rows = score.score_labels(
            [{"crop": "words/gone.png", "kind": "word",
              "expected": "Tridosil"}], self.dir, stock, titan)
        self.assertEqual(rows[0]["stock"], "")
        self.assertIn("crop file not found", rows[0]["note"])

    def test_worst_misses_are_titan_errors_highest_cer_first(self):
        stock = StubRecognizer({})
        titan = StubRecognizer({"w1.png": "X", "w2.png": "Nap",
                                "w3.png": "Seclo"})
        rows = score.score_labels(_fake_rows()[:3], self.dir, stock, titan)
        misses = score.worst_misses(rows)
        self.assertEqual(misses[0]["crop"], "words/w1.png")  # CER 1.0
        self.assertEqual(misses[1]["crop"], "words/w2.png")  # CER 0.25

    def test_report_csv_has_the_spec_columns(self):
        stock = StubRecognizer({"w1.png": "Tridosil"})
        titan = StubRecognizer({"w1.png": "Tridosil"})
        rows = score.score_labels(_fake_rows()[:1], self.dir, stock, titan)
        out = self.dir / "report.csv"
        score.write_report(rows, out)
        with open(out, newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            self.assertEqual(reader.fieldnames, score.REPORT_COLUMNS)
            saved = list(reader)[0]
        self.assertEqual(saved["crop"], "words/w1.png")
        self.assertEqual(saved["stock_exact"], "1")
        self.assertEqual(saved["titan_cer"], "0.000")


# --- Word splitting -------------------------------------------------------


def _render_line(text, path, font_size=36):
    from PIL import Image, ImageDraw, ImageFont
    font = ImageFont.truetype(
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", font_size) \
        if Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf").exists() \
        else ImageFont.load_default()
    img = Image.new("L", (500, 70), 255)
    ImageDraw.Draw(img).text((10, 10), text, fill=0, font=font)
    img.save(path)
    return img


class TestWordSplitting(unittest.TestCase):
    def test_two_words_split_into_two_spans(self):
        with tempfile.TemporaryDirectory() as tmp:
            img = _render_line("Pan D", Path(tmp) / "line.png")
            spans = prepare.split_line_to_words(img)
            self.assertEqual(len(spans), 2)
            # Spans are in x order and cover the ink, not the margins.
            self.assertLess(spans[0][0], spans[1][0])
            self.assertLess(spans[0][1], spans[1][0])

    def test_single_word_is_one_span(self):
        with tempfile.TemporaryDirectory() as tmp:
            img = _render_line("Tridosil", Path(tmp) / "line.png")
            self.assertEqual(len(prepare.split_line_to_words(img)), 1)

    def test_blank_crop_has_no_spans(self):
        from PIL import Image
        blank = Image.new("L", (200, 50), 255)
        self.assertEqual(prepare.split_line_to_words(blank), [])


# --- prepare.py end to end (stub detector, no PaddleOCR) ------------------


class StubDetector:
    def __init__(self, boxes):
        self.boxes = boxes

    def detect(self, image_path):
        return self.boxes


class TestPreparePhotos(unittest.TestCase):
    def test_crops_and_labels_are_written(self):
        from PIL import Image
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            photo = tmp / "pranto.jpg"
            Image.new("RGB", (400, 200), "white").save(photo)
            # One box: a 200x40 line region.
            detector = StubDetector([[[10, 10], [210, 10],
                                      [210, 50], [10, 50]]])
            counts = prepare.prepare_photos(
                [photo], tmp / "labelled", detector)
            self.assertEqual(counts["lines"], 1)
            self.assertEqual(counts["photos"], 1)
            out = tmp / "labelled"
            self.assertTrue((out / "crops" / "lines"
                             / "pranto_line_01.png").is_file())
            with open(out / "labels.csv", newline="",
                      encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(rows[0]["crop"], "lines/pranto_line_01.png")
            self.assertEqual(rows[0]["kind"], "line")
            self.assertEqual(rows[0]["expected"], "")

    def test_no_text_regions_means_no_crops(self):
        from PIL import Image
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            photo = tmp / "blank.jpg"
            Image.new("RGB", (200, 100), "white").save(photo)
            counts = prepare.prepare_photos(
                [photo], tmp / "labelled", StubDetector([]))
            self.assertEqual(counts["lines"], 0)
            self.assertEqual(counts["words"], 0)

    def test_iter_photo_files_accepts_a_single_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            photo = Path(tmp) / "one.png"
            photo.write_bytes(b"x")
            self.assertEqual(prepare.iter_photo_files(photo), [photo])
            self.assertEqual(prepare.iter_photo_files(Path(tmp)), [photo])


# --- Download (offline: file:// URLs, no network) ------------------------


class _FakeHTTPResponse:
    """Minimal urlopen response: status, headers dict, read(n)."""

    def __init__(self, status, headers, data):
        self.status = status
        self.headers = headers
        self._data = data
        self._pos = 0

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def read(self, n=-1):
        if n is None or n < 0:
            chunk, self._pos = self._data[self._pos:], len(self._data)
            return chunk
        chunk = self._data[self._pos:self._pos + n]
        self._pos += len(chunk)
        return chunk


def _range_aware_opener(data):
    """urlopen stub honouring Range: bytes=N- (206 + Content-Range),
    or the whole file (200) when no Range header is sent."""
    def opener(request, timeout=None):
        range_header = request.get_header("Range")
        if range_header and range_header.startswith("bytes="):
            start = int(range_header[len("bytes="):].rstrip("-"))
            body = data[start:]
            headers = {"Content-Range":
                       f"bytes {start}-{len(data) - 1}/{len(data)}",
                       "Content-Length": str(len(body))}
            return _FakeHTTPResponse(206, headers, body)
        return _FakeHTTPResponse(
            200, {"Content-Length": str(len(data))}, data)
    return opener


class TestDownloadModel(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self._orig_url = score.MODEL_URL
        self._orig_sha = score.MODEL_SHA256
        # Retries must cost no time in tests.
        self._sleep_patch = mock.patch.object(score, "_sleep", lambda s: None)
        self._sleep_patch.start()

    def tearDown(self):
        self._sleep_patch.stop()
        score.MODEL_URL = self._orig_url
        score.MODEL_SHA256 = self._orig_sha
        self.tmp.cleanup()

    def test_download_copies_and_verifies_sha256(self):
        import hashlib
        fake = self.dir / "fake.onnx"
        fake.write_bytes(b"fake-model-bytes")
        score.MODEL_URL = fake.as_uri()
        score.MODEL_SHA256 = hashlib.sha256(b"fake-model-bytes").hexdigest()
        dest = score.download_model(self.dir / "models")
        self.assertEqual(dest.read_bytes(), b"fake-model-bytes")

    def test_failed_download_is_a_clear_error_not_a_traceback(self):
        score.MODEL_URL = (self.dir / "missing.onnx").as_uri()
        with self.assertRaises(SystemExit) as ctx:
            score.download_model(self.dir / "models")
        self.assertIn("Download it by hand", str(ctx.exception))
        self.assertIn(score.MODEL_URL, str(ctx.exception))

    def test_hash_mismatch_deletes_the_file(self):
        import hashlib
        fake = self.dir / "fake.onnx"
        fake.write_bytes(b"fake-model-bytes")
        score.MODEL_URL = fake.as_uri()
        score.MODEL_SHA256 = hashlib.sha256(b"other-bytes").hexdigest()
        with self.assertRaises(SystemExit):
            score.download_model(self.dir / "models")
        self.assertFalse((self.dir / "models"
                          / score.MODEL_FILENAME).exists())

    # -- Resume / retry (urlopen stubbed, no network) ---------------------

    def _set_fake_model(self, data):
        import hashlib
        score.MODEL_URL = "https://example.invalid/fake.onnx"
        score.MODEL_SHA256 = hashlib.sha256(data).hexdigest()
        # download_model(dest_dir) puts the file directly under dest_dir.
        models_dir = self.dir / "models"
        models_dir.mkdir(parents=True, exist_ok=True)
        return models_dir / score.MODEL_FILENAME

    def test_resume_continues_from_partial_file(self):
        data = b"fake-model-bytes-0123456789"
        dest = self._set_fake_model(data)
        dest.write_bytes(data[:10])
        seen = {}

        def opener(request, timeout=None):
            seen["range"] = request.get_header("Range")
            return _range_aware_opener(data)(request, timeout)

        with mock.patch("urllib.request.urlopen", opener):
            result = score.download_model(self.dir / "models")
        self.assertEqual(seen["range"], "bytes=10-")
        self.assertEqual(result.read_bytes(), data)

    def test_server_ignoring_range_restarts_from_scratch(self):
        data = b"fake-model-bytes-0123456789"
        dest = self._set_fake_model(data)
        dest.write_bytes(b"stale-partial")

        def opener(request, timeout=None):
            return _FakeHTTPResponse(
                200, {"Content-Length": str(len(data))}, data)

        with mock.patch("urllib.request.urlopen", opener):
            result = score.download_model(self.dir / "models")
        self.assertEqual(result.read_bytes(), data)

    def test_dropped_connection_retries_and_resumes(self):
        data = b"fake-model-bytes-0123456789"
        self._set_fake_model(data)
        calls = {"n": 0}

        def opener(request, timeout=None):
            calls["n"] += 1
            if calls["n"] == 1:
                # First attempt: the stream dies after 10 of 28 bytes.
                return _FakeHTTPResponse(
                    200, {"Content-Length": str(len(data))}, data[:10])
            return _range_aware_opener(data)(request, timeout)

        with mock.patch("urllib.request.urlopen", opener):
            result = score.download_model(self.dir / "models")
        self.assertEqual(calls["n"], 2)
        self.assertEqual(result.read_bytes(), data)

    def test_416_with_complete_file_verifies_hash(self):
        import urllib.error
        data = b"fake-model-bytes-0123456789"
        dest = self._set_fake_model(data)
        dest.write_bytes(data)

        def opener(request, timeout=None):
            raise urllib.error.HTTPError(
                request.full_url, 416, "Range Not Satisfiable",
                {"Content-Range": f"bytes */{len(data)}"}, None)

        with mock.patch("urllib.request.urlopen", opener):
            result = score.download_model(self.dir / "models")
        self.assertEqual(result.read_bytes(), data)


# --- Pipeline construction (no TextDetection/TextRecognition) --------------


class _CrashingPaddleModule:
    """Stand-in for paddleocr's TextDetection / TextRecognition: builds
    fine, then crashes at predict() exactly like the oneDNN error on
    Asif's Windows machine (Nov 30)."""

    def __init__(self, *args, **kwargs):
        pass

    def predict(self, *args, **kwargs):
        raise NotImplementedError(
            "(Unimplemented) ConvertPirAttribute2RuntimeAttribute not "
            "support [pir::ArrayAttribute<pir::DoubleAttribute>]")


class _FakePipelineOCR:
    """Stand-in for paddleocr.PaddleOCR: records its kwargs, returns a
    2.x-style result with one box / one text."""

    last_kwargs: dict = {}

    def __init__(self, **kwargs):
        type(self).last_kwargs = dict(kwargs)

    def ocr(self, path):
        # 2.x shape: [page], page = [[box, (text, score)], ...].
        return [[[[[0, 0], [10, 0], [10, 10], [0, 10]],
                  ("Tridosil", 0.9)]]]


class TestPipelineConstruction(unittest.TestCase):
    """The detector and stock recogniser must use the plain PaddleOCR
    pipeline (intake.py's construction) and never touch the 3.x
    TextDetection / TextRecognition modules, whose paddlex static
    runner crashes on Windows oneDNN. The fake module HAS those
    modules (crashing), so the old module-first code would fail here."""

    def setUp(self):
        fake = types.ModuleType("paddleocr")
        fake.PaddleOCR = _FakePipelineOCR
        fake.TextDetection = _CrashingPaddleModule
        fake.TextRecognition = _CrashingPaddleModule
        self._patch = mock.patch.dict(sys.modules, {"paddleocr": fake})
        self._patch.start()

    def tearDown(self):
        self._patch.stop()

    def test_detector_uses_pipeline_not_text_detection(self):
        detector = prepare.PaddleOCRDetector()
        boxes = detector.detect("x.png")
        self.assertEqual(len(boxes), 1)
        self.assertIs(_FakePipelineOCR.last_kwargs.get("enable_mkldnn"),
                      False)

    def test_stock_recogniser_uses_pipeline_not_text_recognition(self):
        recogniser = recognisers.StockPaddleOCRRecognizer()
        self.assertEqual(recogniser.read("x.png"), "Tridosil")
        self.assertIs(_FakePipelineOCR.last_kwargs.get("enable_mkldnn"),
                      False)


# --- Auto-labelling --------------------------------------------------------


def _make_tiny_png(path: Path, size=(60, 30), color=(200, 200, 200)):
    from PIL import Image
    Image.new("RGB", size, color).save(path)


def _raising_post(payload):
    raise RuntimeError("boom")


class TestAutoLabel(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        self.crops = self.dir / "crops"
        (self.crops / "words").mkdir(parents=True)
        (self.crops / "lines").mkdir(parents=True)
        for name in ("w1.png", "w2.png", "w3.png"):
            _make_tiny_png(self.crops / "words" / name)
        _make_tiny_png(self.crops / "lines" / "l1.png", size=(200, 30))

    def tearDown(self):
        import shutil
        shutil.rmtree(self.dir, ignore_errors=True)

    def _labeller(self, reply):
        return auto_label.VisionLabeller(
            base_url="https://example.test/v1", api_key="k",
            model="m", post=lambda payload: reply)

    def test_parse_sheet_reply(self):
        self.assertEqual(
            auto_label.parse_sheet_reply('{"1": "Napa", "2": ""}'),
            {"1": "Napa", "2": ""})
        self.assertEqual(auto_label.parse_sheet_reply(
            'Here you go:\n```json\n{"1": "Tridosil"}\n```'),
            {"1": "Tridosil"})
        self.assertEqual(auto_label.parse_sheet_reply("no json here"), {})
        self.assertEqual(auto_label.parse_sheet_reply('{"1": 5}'), {})
        self.assertEqual(auto_label.parse_sheet_reply('["a"]'), {})

    def test_build_sheet_layout(self):
        sheet = auto_label.build_sheet(
            [self.crops / "words" / "w1.png",
             self.crops / "words" / "w2.png",
             self.crops / "words" / "w3.png"],
            {"cols": 2, "rows": 2, "cell_w": 100, "cell_h": 60})
        self.assertEqual(sheet.size, (200, 120))

    def test_transcribe_sheet_with_stub_post(self):
        labeller = self._labeller('{"1": "Napa", "2": ""}')
        sheet_path = self.dir / "sheet.png"
        auto_label.build_sheet(
            [self.crops / "words" / "w1.png"],
            auto_label.SHEET_LAYOUT["word"]).save(sheet_path)
        self.assertEqual(labeller.transcribe_sheet(sheet_path),
                         {"1": "Napa", "2": ""})

    def test_transcribe_sheet_failure_leaves_blank(self):
        labeller = auto_label.VisionLabeller(
            base_url="https://example.test/v1", api_key="k", model="m",
            post=_raising_post)
        sheet_path = self.dir / "sheet.png"
        auto_label.build_sheet(
            [self.crops / "words" / "w1.png"],
            auto_label.SHEET_LAYOUT["word"]).save(sheet_path)
        self.assertEqual(labeller.transcribe_sheet(sheet_path), {})

    def test_missing_config_raises_system_exit(self):
        with mock.patch.object(auto_label, "_load_dotenv",
                              lambda *a, **k: None), \
                mock.patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(SystemExit):
                auto_label.VisionLabeller(base_url="", api_key="", model="")

    def test_auto_label_fills_only_blank_rows(self):
        rows = [
            {"crop": "words/w1.png", "kind": "word", "expected": "Kept"},
            {"crop": "words/w2.png", "kind": "word", "expected": ""},
            {"crop": "words/w3.png", "kind": "word", "expected": ""},
            {"crop": "lines/l1.png", "kind": "line", "expected": ""},
        ]
        labeller = self._labeller('{"1": "Tridosil", "2": "Navit"}')
        filled, left_blank, audit = auto_label.auto_label(
            rows, self.crops, labeller, kinds=("word",),
            sheets_dir=self.dir / "sheets")
        self.assertEqual(filled, 2)
        self.assertEqual(left_blank, [])
        self.assertEqual(rows[0]["expected"], "Kept")
        self.assertEqual(rows[1]["expected"], "Tridosil")
        self.assertEqual(rows[2]["expected"], "Navit")
        self.assertEqual(rows[3]["expected"], "")  # lines not requested
        self.assertEqual(len(audit), 2)
        self.assertTrue((self.dir / "sheets" / "word_sheet_01.png").is_file())

    def test_auto_label_unreadable_stays_blank(self):
        rows = [{"crop": "words/w1.png", "kind": "word", "expected": ""}]
        labeller = self._labeller('{"1": ""}')
        filled, left_blank, audit = auto_label.auto_label(
            rows, self.crops, labeller, kinds=("word",),
            sheets_dir=self.dir / "sheets")
        self.assertEqual(filled, 0)
        self.assertEqual(left_blank, ["words/w1.png"])
        self.assertEqual(audit, [])

    def test_auto_label_force_refills(self):
        rows = [{"crop": "words/w1.png", "kind": "word", "expected": "Old"}]
        labeller = self._labeller('{"1": "New"}')
        filled, _, _ = auto_label.auto_label(
            rows, self.crops, labeller, kinds=("word",), force=True,
            sheets_dir=self.dir / "sheets")
        self.assertEqual(filled, 1)
        self.assertEqual(rows[0]["expected"], "New")

    def test_read_write_labels_round_trip(self):
        path = self.dir / "labels.csv"
        rows = [{"crop": "words/w1.png", "kind": "word", "expected": "Napa"},
                {"crop": "words/w2.png", "kind": "word", "expected": ""}]
        auto_label.write_labels(path, rows)
        self.assertEqual(auto_label.read_labels(path), rows)


if __name__ == "__main__":
    unittest.main(verbosity=2)
