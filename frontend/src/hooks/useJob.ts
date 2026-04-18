"use client";

import { useState, useEffect, useRef, useCallback } from "react";
import { getJob } from "@/lib/api";
import { Job } from "@/lib/types";

const TERMINAL_STATUSES = new Set(["done", "failed"]);
const POLL_INTERVAL_MS = 2000;

interface UseJobReturn {
  job: Job | null;
  isLoading: boolean;
  error: string | null;
}

export function useJob(id: string | null): UseJobReturn {
  const [job, setJob] = useState<Job | null>(null);
  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const intervalRef = useRef<ReturnType<typeof setInterval> | null>(null);

  const fetchJob = useCallback(async () => {
    if (!id) return;

    try {
      const data = await getJob(id);
      setJob(data);
      setError(null);

      if (TERMINAL_STATUSES.has(data.status)) {
        if (intervalRef.current) {
          clearInterval(intervalRef.current);
          intervalRef.current = null;
        }
      }
    } catch (err) {
      const message =
        err instanceof Error ? err.message : "Failed to fetch job status";
      setError(message);
    } finally {
      setIsLoading(false);
    }
  }, [id]);

  useEffect(() => {
    if (!id) {
      setJob(null);
      setIsLoading(false);
      setError(null);
      return;
    }

    setIsLoading(true);
    setJob(null);
    setError(null);

    fetchJob();

    intervalRef.current = setInterval(fetchJob, POLL_INTERVAL_MS);

    return () => {
      if (intervalRef.current) {
        clearInterval(intervalRef.current);
        intervalRef.current = null;
      }
    };
  }, [fetchJob]);

  return { job, isLoading, error };
}
