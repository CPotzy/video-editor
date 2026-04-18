"use client";

import { Clip } from "@/lib/types";
import { getClipPreviewUrl, getClipDownloadUrl } from "@/lib/api";
import { VideoPreview } from "./VideoPreview";
import { Download, Clock, Sparkles } from "lucide-react";

interface ClipCardProps {
  jobId: string;
  clip: Clip;
}

function formatDuration(seconds: number): string {
  const m = Math.floor(seconds / 60);
  const s = Math.floor(seconds % 60);
  return `${m}:${s.toString().padStart(2, "0")}`;
}

function scoreColor(score: number): string {
  if (score >= 0.8) return "text-[var(--color-success)]";
  if (score >= 0.5) return "text-yellow-400";
  return "text-[var(--color-text-secondary)]";
}

export function ClipCard({ jobId, clip }: ClipCardProps) {
  const previewUrl = getClipPreviewUrl(jobId, clip.index);
  const downloadUrl = getClipDownloadUrl(jobId, clip.index);

  return (
    <div className="overflow-hidden rounded-xl border border-[var(--color-border)] bg-[var(--color-surface)] transition-colors hover:border-[var(--color-accent)]/30">
      <VideoPreview src={previewUrl} />

      <div className="p-4">
        <h3 className="text-sm font-semibold leading-snug">{clip.title}</h3>

        <div className="mt-3 flex items-center gap-4 text-xs text-[var(--color-text-secondary)]">
          <span className="flex items-center gap-1">
            <Clock className="h-3.5 w-3.5" />
            {formatDuration(clip.duration)}
          </span>
          <span className={`flex items-center gap-1 ${scoreColor(clip.hook_score)}`}>
            <Sparkles className="h-3.5 w-3.5" />
            {Math.round(clip.hook_score * 100)}% hook
          </span>
        </div>

        <a
          href={downloadUrl}
          download
          className="mt-4 flex w-full items-center justify-center gap-2 rounded-lg border border-[var(--color-border)] px-4 py-2 text-sm font-medium transition-colors hover:bg-[var(--color-surface-hover)]"
        >
          <Download className="h-4 w-4" />
          Download
        </a>
      </div>
    </div>
  );
}
