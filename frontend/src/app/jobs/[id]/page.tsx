"use client";

import { use } from "react";
import { useJob } from "@/hooks/useJob";
import { JobProgress } from "@/components/JobProgress";
import { ClipCard } from "@/components/ClipCard";
import { Loader2, AlertCircle, ArrowLeft } from "lucide-react";
import Link from "next/link";

interface JobPageProps {
  params: Promise<{ id: string }>;
}

export default function JobPage({ params }: JobPageProps) {
  const { id } = use(params);
  const { job, isLoading, error } = useJob(id);

  if (isLoading) {
    return (
      <div className="flex flex-col items-center justify-center pt-32">
        <Loader2 className="h-8 w-8 animate-spin text-[var(--color-accent)]" />
        <p className="mt-4 text-[var(--color-text-secondary)]">Loading job...</p>
      </div>
    );
  }

  if (error) {
    return (
      <div className="flex flex-col items-center justify-center pt-32">
        <AlertCircle className="h-10 w-10 text-[var(--color-error)]" />
        <p className="mt-4 text-[var(--color-error)]">{error}</p>
        <Link
          href="/"
          className="mt-6 flex items-center gap-2 text-sm text-[var(--color-text-secondary)] transition-colors hover:text-[var(--color-text-primary)]"
        >
          <ArrowLeft className="h-4 w-4" />
          Back to upload
        </Link>
      </div>
    );
  }

  if (!job) return null;

  if (job.status === "failed") {
    return (
      <div className="flex flex-col items-center justify-center pt-32">
        <AlertCircle className="h-10 w-10 text-[var(--color-error)]" />
        <h2 className="mt-4 text-xl font-semibold">Processing failed</h2>
        <p className="mt-2 max-w-md text-center text-[var(--color-text-secondary)]">
          {job.error || "An unexpected error occurred while processing your video."}
        </p>
        <Link
          href="/"
          className="mt-6 flex items-center gap-2 text-sm text-[var(--color-accent)] transition-colors hover:text-[var(--color-accent-hover)]"
        >
          <ArrowLeft className="h-4 w-4" />
          Try another video
        </Link>
      </div>
    );
  }

  if (job.status === "done") {
    return (
      <div>
        <div className="mb-8 flex items-center justify-between">
          <div>
            <h2 className="text-2xl font-bold tracking-tight">Your clips</h2>
            <p className="mt-1 text-[var(--color-text-secondary)]">
              {job.clips.length} clip{job.clips.length !== 1 ? "s" : ""} extracted
              from your video
            </p>
          </div>
          <Link
            href="/"
            className="flex items-center gap-2 rounded-lg border border-[var(--color-border)] px-4 py-2 text-sm transition-colors hover:bg-[var(--color-surface-hover)]"
          >
            <ArrowLeft className="h-4 w-4" />
            New upload
          </Link>
        </div>
        <div className="grid grid-cols-1 gap-6 sm:grid-cols-2 lg:grid-cols-3">
          {job.clips.map((clip) => (
            <ClipCard key={clip.index} jobId={id} clip={clip} />
          ))}
        </div>
      </div>
    );
  }

  return (
    <div className="flex flex-col items-center pt-20">
      <JobProgress status={job.status} progress={job.progress} error={job.error} />
    </div>
  );
}
