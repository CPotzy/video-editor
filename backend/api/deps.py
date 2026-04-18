"""FastAPI dependencies for the API layer."""

from __future__ import annotations

from typing import Dict, List, Optional

from reels_pipeline.config import Settings, settings
from reels_pipeline.models import Job


# ---------------------------------------------------------------------------
# Settings dependency
# ---------------------------------------------------------------------------


def get_settings() -> Settings:
    """Return the singleton pipeline settings.

    Injected via ``Depends(get_settings)`` so route handlers never import
    the global directly — making them easy to test with overrides.
    """
    return settings


# ---------------------------------------------------------------------------
# In-memory job store
# ---------------------------------------------------------------------------


class JobStore:
    """Simple in-memory dict-backed store for pipeline jobs.

    All methods are synchronous since dict operations are effectively
    instantaneous.  A production deployment would swap this for a
    database-backed implementation with the same interface.
    """

    def __init__(self) -> None:
        self._jobs: Dict[str, Job] = {}

    # -- mutators ----------------------------------------------------------

    def create_job(self, job: Job) -> Job:
        """Insert a new job.  Returns the same job for convenience."""
        self._jobs[job.id] = job
        return job

    def update_job(self, job: Job) -> Job:
        """Persist changes to an existing job (or upsert)."""
        self._jobs[job.id] = job
        return job

    # -- queries -----------------------------------------------------------

    def get_job(self, job_id: str) -> Optional[Job]:
        """Return the job with *job_id*, or ``None`` if not found."""
        return self._jobs.get(job_id)

    def list_jobs(self) -> List[Job]:
        """Return all jobs, newest first (insertion order reversed)."""
        return list(reversed(self._jobs.values()))


# Module-level singleton — shared across the process lifetime.
_job_store = JobStore()


def get_job_store() -> JobStore:
    """Return the shared in-memory job store.

    Injected via ``Depends(get_job_store)`` in route handlers so it can be
    easily replaced with a real persistence layer later.
    """
    return _job_store
