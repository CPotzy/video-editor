import { Job } from "./types";

const BASE_URL =
  process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

export async function uploadVideo(file: File): Promise<{ id: string }> {
  const formData = new FormData();
  formData.append("file", file);

  const response = await fetch(`${BASE_URL}/jobs`, {
    method: "POST",
    body: formData,
  });

  if (!response.ok) {
    const text = await response.text().catch(() => "Unknown error");
    throw new Error(`Upload failed (${response.status}): ${text}`);
  }

  return response.json();
}

export async function getJob(id: string): Promise<Job> {
  const response = await fetch(`${BASE_URL}/jobs/${id}`);

  if (!response.ok) {
    const text = await response.text().catch(() => "Unknown error");
    throw new Error(`Failed to fetch job (${response.status}): ${text}`);
  }

  return response.json();
}

export function getClipDownloadUrl(jobId: string, clipIndex: number): string {
  return `${BASE_URL}/jobs/${jobId}/clips/${clipIndex}/download`;
}

export function getClipPreviewUrl(jobId: string, clipIndex: number): string {
  return `${BASE_URL}/jobs/${jobId}/clips/${clipIndex}/preview`;
}
