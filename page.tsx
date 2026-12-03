"use client";

import { useEffect, useRef, useState } from "react";
import { AnimatePresence, motion } from "framer-motion";
import {
  ApiError,
  scanImage,
  type Prescription,
  type SafetyReport,
  type ScanList,
  type ScanResponse,
} from "@/lib/api";
import ScanForm from "@/components/ScanForm";
import ScanProgressModal from "@/components/ScanProgressModal";
import ResultsView from "@/components/ResultsView";
import ReportPrintView from "@/components/ReportPrintView";
import ChatPanel from "@/components/ChatPanel";

export default function ScanPage() {
  const [file, setFile] = useState<File | null>(null);
  const [list, setList] = useState<ScanList>("prescription");
  // Handwritten prescription: skip PaddleOCR, vision LLM only.
  const [handwritten, setHandwritten] = useState(false);
  const [scanning, setScanning] = useState(false);
  // Which path started the current scan: the camera path shows its
  // own laser animation instead of the ScanProgressModal.
  const [scanSource, setScanSource] = useState<"file" | "camera">("file");
  const [scanStep, setScanStep] = useState(0);
  const [scan, setScan] = useState<ScanResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  // Key of the file the latest scan ran for, so re-dropping the same
  // file does not scan it twice. Cleared when the file is removed.
  const autoScannedKey = useRef<string | null>(null);
  // A file dropped while a scan is running — scanned when it finishes.
  const pendingFileRef = useRef<File | null>(null);
  const fileKey = (f: File) => `${f.name}|${f.size}|${f.lastModified}`;
  const stepTimer = useRef<ReturnType<typeof setTimeout> | null>(null);
  const doneTimer = useRef<ReturnType<typeof setTimeout> | null>(null);

  useEffect(() => {
    return () => {
      if (stepTimer.current) clearTimeout(stepTimer.current);
      if (doneTimer.current) clearTimeout(doneTimer.current);
    };
  }, []);

  const onScan = async (
    fileOverride?: File,
    source: "file" | "camera" = "file",
    listOverride?: ScanList,
    handwrittenOverride?: boolean,
  ) => {
    const target = fileOverride ?? file;
    if (!target || scanning) return;
    setScanning(true);
    setScanSource(source);
    setScanStep(0);
    setError(null);
    // The scan is one request; the steps show its phases. The second
    // step appears after a short beat so the state is visible even on
    // a fast scan — it never delays the result itself.
    stepTimer.current = setTimeout(() => setScanStep(1), 1200);
    try {
      const result = await scanImage(target, listOverride ?? list, {
        handwritten: handwrittenOverride ?? handwritten,
      });
      if (stepTimer.current) clearTimeout(stepTimer.current);
      setScanStep(2);
      setScan(result);
      // Let the "Done" step show briefly before the modal closes.
      await new Promise<void>((resolve) => {
        doneTimer.current = setTimeout(() => resolve(), 800);
      });
    } catch (e) {
      setScan(null);
      setError(
        e instanceof ApiError
          ? e.message
          : "স্ক্যান হয়নি। ব্যাকএন্ড চলছে কি না দেখে আবার চেষ্টা করুন।",
      );
    } finally {
      if (stepTimer.current) clearTimeout(stepTimer.current);
      if (doneTimer.current) clearTimeout(doneTimer.current);
      setScanning(false);
    }
  };

  // A file just dropped: the scan starts at once, unless this exact
  // file was already scanned (re-dropping it does nothing) or a scan
  // is running (it waits its turn, see the effect below).
  const handleFileDrop = (dropped: File) => {
    setFile(dropped);
    const k = fileKey(dropped);
    if (k === autoScannedKey.current && !error) return;
    if (scanning) {
      pendingFileRef.current = dropped;
      return;
    }
    autoScannedKey.current = k;
    void onScan(dropped, "file");
  };

  // A file dropped mid-scan starts once the running scan finishes.
  useEffect(() => {
    if (!scanning && pendingFileRef.current) {
      const f = pendingFileRef.current;
      pendingFileRef.current = null;
      handleFileDrop(f);
    }
  }, [scanning, handleFileDrop]);

  const handleFileChange = (f: File | null) => {
    setFile(f);
    if (!f) autoScannedKey.current = null;
  };

  // Flipping the list re-scans the selected file with the new list —
  // with no Scan button this is the only way to switch it after a scan.
  const handleListChange = (next: ScanList) => {
    if (next === list || !file || scanning) return;
    setList(next);
    autoScannedKey.current = fileKey(file);
    void onScan(file, "file", next);
  };

  // Flipping the handwritten switch re-scans the selected file with
  // the new mode — same as flipping the list.
  const handleHandwrittenChange = (next: boolean) => {
    if (next === handwritten || !file || scanning) return;
    setHandwritten(next);
    autoScannedKey.current = fileKey(file);
    void onScan(file, "file", undefined, next);
  };

  // A photo just taken with the camera: it becomes the selected file
  // and the scan starts at once, on the camera path (laser view).
  const handleCameraCapture = (captured: File) => {
    setFile(captured);
    autoScannedKey.current = fileKey(captured);
    void onScan(captured, "camera");
  };

  // The report is a browser print now (real Bangla) — the user picks
  // "Save as PDF" in the print dialog.
  const printReport = () => {
    window.print();
  };

  const prescription: Prescription | null = scan?.prescription ?? null;
  const report: SafetyReport | null = scan?.report ?? null;

  return (
    <div className="space-y-8">
      {/* Hero */}
      <motion.div
        initial={{ opacity: 0, y: 12 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ duration: 0.45, ease: [0.22, 1, 0.36, 1] }}
        className="print-hide pt-2 text-center sm:pt-4"
      >
        <p className="text-xs font-semibold uppercase tracking-[0.18em] text-brand-700">
          ওষুধের নিরাপত্তা যাচাই
        </p>
        <h1 className="mx-auto mt-3 max-w-2xl font-display text-3xl font-bold leading-tight tracking-tight text-ink-900 sm:text-4xl">
          প্রেসক্রিপশন যাচাই করুন কয়েক সেকেন্ডে
        </h1>
        <p className="mx-auto mt-3 max-w-xl text-base text-ink-500">
          প্রেসক্রিপশন বা ওষুধের প্যাকেটের ছবি দিন। RxSentinel ওষুধগুলো
          পড়ে মিথস্ক্রিয়া, একই উপাদান, মাত্রা ও মেয়াদ যাচাই করবে।
        </p>
      </motion.div>

      <div className="print-hide">
        <ScanForm
          onFileChange={handleFileChange}
          list={list}
          onListChange={handleListChange}
          scanning={scanning}
          onScan={handleFileDrop}
          onCameraCapture={handleCameraCapture}
          handwritten={handwritten}
          onHandwrittenChange={handleHandwrittenChange}
        />
      </div>

      {/* Scan progress modal — file-drop scans only. The camera path
          shows its own laser animation instead. */}
      <ScanProgressModal
        open={scanning && scanSource === "file"}
        step={scanStep}
      />

      {error && (
        <p
          role="alert"
          className="print-hide rounded-2xl bg-red-50 px-4 py-3 text-sm text-red-700 ring-1 ring-red-100"
        >
          {error}
        </p>
      )}

      <AnimatePresence>
        {scan && (
          <motion.div
            key="results"
            initial={{ opacity: 0, y: 16 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0 }}
            transition={{ duration: 0.45, ease: [0.22, 1, 0.36, 1] }}
            className="print-hide"
          >
            <ResultsView
              prescription={scan.prescription}
              report={scan.report}
              onPrintReport={printReport}
            />
          </motion.div>
        )}
      </AnimatePresence>

      {/* Print-only Bangla report — hidden on screen. */}
      {scan && (
        <ReportPrintView
          prescription={scan.prescription}
          report={scan.report}
        />
      )}

      <div className="print-hide">
        <ChatPanel prescription={prescription} report={report} />
      </div>

      {/* Sticky bottom action bar — phones only, app-like. The scan
          starts automatically on drop or capture, so this is only the
          PDF print now. */}
      <div className="print-hide fixed inset-x-0 bottom-0 z-40 border-t border-ink-100 bg-white/95 pb-safe backdrop-blur-md md:hidden">
        <div className="px-4 py-3">
          <button
            type="button"
            onClick={printReport}
            disabled={!scan?.report}
            className="min-h-12 w-full rounded-xl bg-ink-900 text-sm font-semibold text-white shadow-soft transition hover:bg-ink-800 disabled:cursor-not-allowed disabled:bg-ink-200"
          >
            PDF ডাউনলোড
          </button>
        </div>
      </div>
    </div>
  );
}
