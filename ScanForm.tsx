"use client";

import { useRef, useState } from "react";
import { motion } from "framer-motion";
import type { ScanList } from "@/lib/api";
import { FileDrop, type FileDropHandle } from "@/components/file-drop";
import CameraCapture from "@/components/CameraCapture";

interface ScanFormProps {
  onFileChange: (file: File | null) => void;
  list: ScanList;
  onListChange: (list: ScanList) => void;
  scanning: boolean;
  /** A file just dropped — the scan starts automatically. */
  onScan: (file: File) => void;
  /** A photo just taken with the camera — starts a scan immediately. */
  onCameraCapture: (file: File) => void;
  /** Handwritten prescription: skip PaddleOCR, vision LLM only. */
  handwritten: boolean;
  onHandwrittenChange: (next: boolean) => void;
}

export default function ScanForm({
  onFileChange,
  list,
  onListChange,
  scanning,
  onScan,
  onCameraCapture,
  handwritten,
  onHandwrittenChange,
}: ScanFormProps) {
  const [cameraOpen, setCameraOpen] = useState(false);
  const fileDropRef = useRef<FileDropHandle | null>(null);

  // Simulated uploader: drives the progress callback and resolves in
  // ~2 s with wobbling speed. The scan starts automatically once a
  // file is dropped; this only drives the row's progress animation.
  const uploadWithProgress = (_file: File, progress: (p: number) => void) => {
    return new Promise<void>((resolve) => {
      let p = 0;
      let last = performance.now();
      const tick = (now: number) => {
        const dt = now - last;
        last = now;
        const t = now / 1000;
        const speed =
          0.55 + 0.45 * Math.abs(Math.sin(t * 2.1)) + Math.random() * 0.15;
        p += (dt / 2000) * speed;
        if (p >= 1) {
          progress(1);
          resolve();
        } else {
          progress(p);
          requestAnimationFrame(tick);
        }
      };
      requestAnimationFrame(tick);
    });
  };

  // First file is the one to scan; the rest stay listed in FileDrop.
  // Dropping a file starts the scan at once — there is no Scan button.
  const handleFilesChange = (files: File[]) => {
    const next = files[0] ?? null;
    onFileChange(next);
    if (next) onScan(next);
  };

  // A captured photo replaces whatever was dropped: one photo to scan.
  const handleCameraCapture = (captured: File) => {
    fileDropRef.current?.clear();
    onCameraCapture(captured);
  };

  return (
    <motion.section
      initial={{ opacity: 0, y: 12 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.45, ease: [0.22, 1, 0.36, 1] }}
      className="rounded-2xl border border-ink-100 bg-white p-4 shadow-soft sm:p-6"
    >
      <FileDrop
        ref={fileDropRef}
        maxSize={10 * 1024 * 1024}
        upload={(file, progress) => uploadWithProgress(file, progress)}
        onFilesChange={handleFilesChange}
      />

      <button
        type="button"
        onClick={() => setCameraOpen(true)}
        disabled={scanning}
        className="mt-4 flex min-h-12 w-full items-center justify-center gap-2 rounded-xl border border-ink-200 bg-white px-4 text-sm font-semibold text-ink-800 transition hover:bg-ink-50 disabled:cursor-not-allowed disabled:opacity-50"
      >
        <svg
          viewBox="0 0 24 24"
          fill="none"
          stroke="currentColor"
          strokeWidth={1.8}
          strokeLinecap="round"
          strokeLinejoin="round"
          className="h-5 w-5"
          aria-hidden="true"
        >
          <path d="M6.827 6.175A2.31 2.31 0 0 1 5.186 7.23c-.38.054-.757.112-1.134.175C2.999 7.58 2.25 8.507 2.25 9.574V18a2.25 2.25 0 0 0 2.25 2.25h15A2.25 2.25 0 0 0 21.75 18V9.574c0-1.067-.75-1.994-1.802-2.169a47.865 47.865 0 0 0-1.134-.175 2.31 2.31 0 0 1-1.64-1.055l-.822-1.316a2.192 2.192 0 0 0-1.736-1.039 48.774 48.774 0 0 0-5.232 0 2.192 2.192 0 0 0-1.736 1.039l-.821 1.316Z" />
          <path d="M16.5 12.75a4.5 4.5 0 1 1-9 0 4.5 4.5 0 0 1 9 0Z" />
        </svg>
        ছবি তুলুন
      </button>

      <CameraCapture
        open={cameraOpen}
        scanning={scanning}
        onClose={() => setCameraOpen(false)}
        onCapture={handleCameraCapture}
      />

      <div className="mt-5">
        <span className="text-xs font-semibold uppercase tracking-wide text-ink-400">
          এই ছবিটি কীসের?
        </span>
        <div
          role="group"
          aria-label="ছবির ধরন"
          className="mt-2 flex rounded-full bg-ink-100 p-1"
        >
          {(
            [
              ["prescription", "প্রেসক্রিপশন"],
              ["dispensed", "দেওয়া ওষুধ"],
            ] as [ScanList, string][]
          ).map(([value, label]) => (
            <button
              key={value}
              type="button"
              aria-pressed={list === value}
              disabled={scanning}
              onClick={() => onListChange(value)}
              className={`min-h-11 flex-1 whitespace-nowrap rounded-full px-4 py-2 text-sm font-medium transition sm:flex-none disabled:cursor-not-allowed disabled:opacity-50 ${
                list === value
                  ? "bg-white text-ink-900 shadow-soft"
                  : "text-ink-500 hover:text-ink-900"
              }`}
            >
              {label}
            </button>
          ))}
        </div>
      </div>

      <label className="mt-4 flex min-h-11 cursor-pointer items-center justify-between gap-3 rounded-xl border border-ink-200 px-4 py-2 text-sm font-medium text-ink-800 transition hover:bg-ink-50">
        <span>
          হাতের লেখা প্রেসক্রিপশন
          <span className="block text-xs font-normal text-ink-400">
            OCR বাদ যাবে — AI সরাসরি পড়বে, স্ক্যান দ্রুত হবে
          </span>
        </span>
        <input
          type="checkbox"
          checked={handwritten}
          disabled={scanning}
          onChange={(e) => onHandwrittenChange(e.target.checked)}
          className="h-5 w-5 shrink-0 accent-teal-600 disabled:cursor-not-allowed"
          aria-label="হাতের লেখা প্রেসক্রিপশন"
        />
      </label>
    </motion.section>
  );
}
