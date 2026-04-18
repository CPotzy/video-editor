"""API request/response models — the public API contract.

These are intentionally separate from the internal pipeline models so that
the wire format can evolve independently of the domain layer.
"""

from __future__ import annotations

from typing import List, Optional

from pydantic import BaseModel


class ClipResponse(BaseModel):
    """A single finished clip in the API response."""

    index: int
    title: str
    duration: float
    hook_score: float
    download_url: str


class JobCreateResponse(BaseModel):
    """Returned when a new job is created via POST /jobs."""

    id: str
    status: str


class JobStatusResponse(BaseModel):
    """Full job state returned by GET /jobs/{job_id} and GET /jobs."""

    id: str
    status: str
    progress: float  # 0..1
    error: Optional[str] = None
    clips: List[ClipResponse] = []
