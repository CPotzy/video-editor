"""Clip download and preview endpoints."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import FileResponse

from reels_pipeline.models import ClipOutput, Job

from api.deps import JobStore, get_job_store

router = APIRouter(prefix="/jobs/{job_id}/clips/{clip_index}", tags=["clips"])

Store = Annotated[JobStore, Depends(get_job_store)]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _resolve_clip(job_id: str, clip_index: int, store: JobStore) -> tuple[Job, ClipOutput]:
    """Look up a job and one of its clips, raising 404 on missing."""
    job = store.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found")

    clip = next((c for c in job.clips if c.index == clip_index), None)
    if clip is None:
        raise HTTPException(
            status_code=404,
            detail=f"Clip {clip_index} not found for job '{job_id}'",
        )

    if not clip.path.exists():
        raise HTTPException(
            status_code=404,
            detail=f"Clip file not found on disk: {clip.path}",
        )

    return job, clip


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------


@router.get("/download")
async def download_clip(job_id: str, clip_index: int, store: Store) -> FileResponse:
    """Download a clip as an attachment (Content-Disposition: attachment)."""
    job, clip = _resolve_clip(job_id, clip_index, store)
    filename = f"{job.id}_clip{clip.index}_{clip.title}.mp4"
    # Sanitise the filename for the Content-Disposition header.
    safe_filename = "".join(c if c.isalnum() or c in "._- " else "_" for c in filename)
    return FileResponse(
        path=clip.path,
        media_type="video/mp4",
        filename=safe_filename,
    )


@router.get("/preview")
async def preview_clip(job_id: str, clip_index: int, store: Store) -> FileResponse:
    """Stream a clip inline in the browser (Content-Disposition: inline)."""
    _job, clip = _resolve_clip(job_id, clip_index, store)
    return FileResponse(
        path=clip.path,
        media_type="video/mp4",
        headers={"Content-Disposition": "inline"},
    )
