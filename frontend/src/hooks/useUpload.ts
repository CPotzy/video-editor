"use client";

import { useState, useCallback } from "react";
import { uploadVideo } from "@/lib/api";

interface UseUploadReturn {
  upload: (file: File) => Promise<void>;
  isUploading: boolean;
  error: string | null;
  jobId: string | null;
}

export function useUpload(): UseUploadReturn {
  const [isUploading, setIsUploading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [jobId, setJobId] = useState<string | null>(null);

  const upload = useCallback(async (file: File) => {
    setIsUploading(true);
    setError(null);
    setJobId(null);

    try {
      const result = await uploadVideo(file);
      setJobId(result.id);
    } catch (err) {
      const message =
        err instanceof Error ? err.message : "Upload failed unexpectedly";
      setError(message);
    } finally {
      setIsUploading(false);
    }
  }, []);

  return { upload, isUploading, error, jobId };
}
