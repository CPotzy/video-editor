"use client";

import { useEffect } from "react";
import { useRouter } from "next/navigation";
import { UploadDropzone } from "@/components/UploadDropzone";
import { useUpload } from "@/hooks/useUpload";

export default function HomePage() {
  const router = useRouter();
  const { upload, isUploading, error, jobId } = useUpload();

  useEffect(() => {
    if (jobId) {
      router.push(`/jobs/${jobId}`);
    }
  }, [jobId, router]);

  return (
    <div className="flex flex-col items-center pt-16">
      <h1 className="mb-3 text-3xl font-bold tracking-tight">
        Reels Pipeline
      </h1>
      <p className="mb-10 max-w-md text-center text-[var(--color-text-secondary)]">
        Upload a long-form video and the pipeline will automatically find the
        best clips, add captions, and export vertical reels.
      </p>
      <UploadDropzone
        onUpload={upload}
        isUploading={isUploading}
        error={error}
      />
    </div>
  );
}
