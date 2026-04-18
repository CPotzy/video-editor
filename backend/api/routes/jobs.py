"""Job management endpoints: create, list, and retrieve jobs."""

from __future__ import annotations

import shutil
from typing import Annotated, List

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, UploadFile

from reels_pipeline.config import Settings
from reels_pipeline.models import Job

from api.deps import JobStore, get_job_store, get_settings
from api.schemas import ClipResponse, JobCreateResponse, JobStatusResponse
from api.worker import run_pipeline_job

router = APIRouter(prefix="/jobs", tags=["jobs"])

# ---------------------------------------------------------------------------
# Type aliases for dependency injection
# ---------------------------------------------------------------------------

Store = Annotated[JobStore, Depends(get_job_store)]
AppSettings = Annotated[Settings, Depends(get_settings)]

_VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v", ".ts"}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _job_to_status_response(job: Job) -> JobStatusResponse:
    """Convert an internal ``Job`` model to the public ``JobStatusResponse``."""
    clips = [
        ClipResponse(
            index=c.index,
            title=c.title,
            duration=c.duration,
            hook_score=c.hook_score,
            download_url=f"/jobs/{job.id}/clips/{c.index}/download",
        )
        for c in job.clips
    ]
    return JobStatusResponse(
        id=job.id,
        status=job.status.value,
        progress=round(job.progress, 4),
        error=job.error,
        clips=clips,
    )


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------


@router.post("", response_model=JobCreateResponse, status_code=201)
async def create_job(
    file: UploadFile,
    background_tasks: BackgroundTasks,
    store: Store,
    settings: AppSettings,
) -> JobCreateResponse:
    """Upload a video file and start a new pipeline job.

    The file is persisted to a temporary directory under the configured
    jobs dir and the pipeline runs as a background task.  Returns the
    newly created job immediately so the client can poll for progress.
    """
    # Validate content type / extension
    filename = file.filename or "upload.mp4"
    suffix = "." + filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    if suffix not in _VIDEO_EXTENSIONS:
        raise HTTPException(
            status_code=422,
            detail=f"Unsupported file type '{suffix}'. Accepted: {sorted(_VIDEO_EXTENSIONS)}",
        )

    # Create job and persist the uploaded file
    job = Job()
    job_dir = job.job_dir
    job_dir.mkdir(parents=True, exist_ok=True)
    dest = job_dir / filename

    with dest.open("wb") as buf:
        shutil.copyfileobj(file.file, buf)

    job.source_path = dest
    store.create_job(job)

    # Kick off the pipeline in the background
    background_tasks.add_task(
        run_pipeline_job,
        job_id=job.id,
        source_path=dest,
        job_store=store,
        settings=settings,
    )

    return JobCreateResponse(id=job.id, status=job.status.value)


@router.get("", response_model=List[JobStatusResponse])
async def list_jobs(store: Store) -> List[JobStatusResponse]:
    """Return all known jobs, newest first."""
    return [_job_to_status_response(j) for j in store.list_jobs()]


@router.get("/{job_id}", response_model=JobStatusResponse)
async def get_job(job_id: str, store: Store) -> JobStatusResponse:
    """Return the current state of a single job."""
    job = store.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found")
    return _job_to_status_response(job)
