"use client";

import { Loader2, CheckCircle2 } from "lucide-react";

const STAGE_LABELS: Record<string, string> = {
  pending: "Waiting in queue...",
  probing: "Probing video...",
  transcribing: "Transcribing audio...",
  building_edl: "Building EDL...",
  selecting_clips: "Selecting clips...",
  processing_clips: "Processing clips...",
  done: "Done!",
  failed: "Failed",
};

const STAGE_ORDER = [
  "probing",
  "transcribing",
  "building_edl",
  "selecting_clips",
  "processing_clips",
  "done",
];

interface JobProgressProps {
  status: string;
  progress: number;
  error?: string | null;
}

export function JobProgress({ status, progress, error }: JobProgressProps) {
  const percentage = Math.round(progress * 100);
  const label = STAGE_LABELS[status] || status;
  const currentStageIndex = STAGE_ORDER.indexOf(status);

  if (status === "failed") {
    return (
      <div className="w-full max-w-md">
        <div className="flex items-center gap-3">
          <div className="h-5 w-5 rounded-full bg-[var(--color-error)]" />
          <h2 className="text-lg font-semibold text-[var(--color-error)]">
            Processing failed
          </h2>
        </div>
        {error && (
          <p className="mt-4 text-sm text-[var(--color-text-secondary)]">
            {error}
          </p>
        )}
      </div>
    );
  }

  return (
    <div className="w-full max-w-md">
      <div className="flex items-center gap-3">
        <Loader2 className="h-5 w-5 animate-spin text-[var(--color-accent)]" />
        <h2 className="text-lg font-semibold">{label}</h2>
      </div>

      <div className="mt-6">
        <div className="flex items-center justify-between text-sm">
          <span className="text-[var(--color-text-secondary)]">Progress</span>
          <span className="font-mono text-[var(--color-text-secondary)]">
            {percentage}%
          </span>
        </div>
        <div className="mt-2 h-2 overflow-hidden rounded-full bg-[var(--color-border)]">
          <div
            className="h-full rounded-full bg-[var(--color-accent)] transition-all duration-500 ease-out"
            style={{ width: `${percentage}%` }}
          />
        </div>
      </div>

      <div className="mt-8 space-y-3">
        {STAGE_ORDER.map((stage, index) => {
          const isComplete = index < currentStageIndex;
          const isCurrent = stage === status;

          return (
            <div key={stage} className="flex items-center gap-3">
              {isComplete ? (
                <CheckCircle2 className="h-4 w-4 shrink-0 text-[var(--color-success)]" />
              ) : isCurrent ? (
                <div className="relative flex h-4 w-4 shrink-0 items-center justify-center">
                  <div className="animate-pulse-slow h-2.5 w-2.5 rounded-full bg-[var(--color-accent)]" />
                  <div className="absolute h-4 w-4 animate-ping rounded-full bg-[var(--color-accent)]/30" />
                </div>
              ) : (
                <div className="h-4 w-4 shrink-0 rounded-full border border-[var(--color-border)]" />
              )}
              <span
                className={`text-sm ${
                  isComplete
                    ? "text-[var(--color-text-secondary)]"
                    : isCurrent
                      ? "font-medium text-[var(--color-text-primary)]"
                      : "text-[var(--color-text-secondary)]/50"
                }`}
              >
                {STAGE_LABELS[stage]}
              </span>
            </div>
          );
        })}
      </div>
    </div>
  );
}
