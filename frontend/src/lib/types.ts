export type JobStatus =
  | "pending"
  | "probing"
  | "transcribing"
  | "building_edl"
  | "selecting_clips"
  | "processing_clips"
  | "done"
  | "failed";

export interface Clip {
  index: number;
  title: string;
  duration: number;
  hook_score: number;
  download_url: string;
}

export interface Job {
  id: string;
  status: JobStatus;
  progress: number;
  error: string | null;
  clips: Clip[];
}

export interface JobCreateResponse {
  id: string;
  status: JobStatus;
}
