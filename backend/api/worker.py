"""Background task runner — drives the full pipeline for a single job.

Designed to be launched via FastAPI's ``BackgroundTasks``.  Each stage
updates the job's status and progress in the :class:`JobStore` so that
polling clients see incremental feedback.
"""

from __future__ import annotations

import logging
import traceback
from pathlib import Path

from reels_pipeline.config import Settings
from reels_pipeline.models import ClipOutput, Job, JobStatus

from api.deps import JobStore

logger = logging.getLogger(__name__)

# Progress fractions for each pipeline stage.
_PROGRESS_PROBE = 0.05
_PROGRESS_TRANSCRIBE = 0.20
_PROGRESS_EDL = 0.25
_PROGRESS_CLIP_SELECT = 0.35
_PROGRESS_PER_CLIP_START = 0.40
_PROGRESS_DONE = 1.0


async def run_pipeline_job(
    job_id: str,
    source_path: Path,
    job_store: JobStore,
    settings: Settings,
) -> None:
    """Execute the full video-to-reels pipeline for a single job.

    Each stage is called in order:
        probe -> transcribe -> edl -> clip_select -> per-clip processing

    The job's status and progress are written back to *job_store* after
    every stage so that GET /jobs/{id} reflects real-time progress.

    On any unhandled exception the job is marked ``FAILED`` with the
    traceback stored in ``job.error``.
    """
    job = job_store.get_job(job_id)
    if job is None:
        logger.error("Job %s not found in store — aborting", job_id)
        return

    try:
        await _run_stages(job, source_path, job_store, settings)
    except Exception:
        tb = traceback.format_exc()
        logger.error("Job %s failed:\n%s", job.id, tb)
        job.status = JobStatus.FAILED
        job.error = tb
        job_store.update_job(job)


async def _run_stages(
    job: Job,
    source_path: Path,
    job_store: JobStore,
    settings: Settings,
) -> None:
    """Run pipeline stages sequentially, updating job state after each."""

    # Late imports keep the top-level import fast and avoid pulling in
    # heavy dependencies (whisper, mediapipe, etc.) until actually needed.
    from reels_pipeline.pipeline.probe import probe
    from reels_pipeline.pipeline.transcribe import transcribe
    from reels_pipeline.pipeline.edl import build_edl
    from reels_pipeline.pipeline.clip_select import select_clips
    from reels_pipeline.pipeline.face_track import track_faces
    from reels_pipeline.pipeline.reframe import build_reframe
    from reels_pipeline.pipeline.captions import build_caption_track, render_captions
    from reels_pipeline.pipeline.export import export_clip
    from reels_pipeline.models import EDL, EDLEntry, EDLEntryType  # noqa: F811
    from reels_pipeline.utils.io import ensure_dir

    import asyncio

    # ── 1. Probe ──────────────────────────────────────────────────────────
    job.status = JobStatus.PROBING
    job.progress = 0.0
    job_store.update_job(job)

    source_info = await probe(source_path)
    job.source_info = source_info
    job.progress = _PROGRESS_PROBE
    job_store.update_job(job)
    logger.info("Job %s: probe complete — %dx%d, %.1fs", job.id, source_info.width, source_info.height, source_info.duration)

    # ── 2. Transcribe ─────────────────────────────────────────────────────
    job.status = JobStatus.TRANSCRIBING
    job.progress = _PROGRESS_PROBE
    job_store.update_job(job)

    # transcribe() is synchronous (loads whisper model) — run in a thread.
    transcript = await asyncio.to_thread(transcribe, source_info)
    job.transcript = transcript
    job.progress = _PROGRESS_TRANSCRIBE
    job_store.update_job(job)
    logger.info("Job %s: transcription complete — %d segments", job.id, len(transcript.segments))

    # ── 3. Build EDL ──────────────────────────────────────────────────────
    job.status = JobStatus.BUILDING_EDL
    job.progress = _PROGRESS_TRANSCRIBE
    job_store.update_job(job)

    edl = build_edl(transcript, source_info.duration)
    job.edl = edl
    job.progress = _PROGRESS_EDL
    job_store.update_job(job)
    logger.info("Job %s: EDL built — %d entries, kept %.1fs", job.id, len(edl.entries), edl.kept_duration)

    # ── 4. Clip selection ─────────────────────────────────────────────────
    job.status = JobStatus.SELECTING_CLIPS
    job.progress = _PROGRESS_EDL
    job_store.update_job(job)

    clip_selection = select_clips(transcript, edl)
    job.clip_selection = clip_selection
    job.progress = _PROGRESS_CLIP_SELECT
    job_store.update_job(job)

    candidates = clip_selection.ranked
    logger.info("Job %s: selected %d clip candidates", job.id, len(candidates))

    if not candidates:
        job.status = JobStatus.DONE
        job.progress = _PROGRESS_DONE
        job_store.update_job(job)
        logger.info("Job %s: no clips selected — done", job.id)
        return

    # ── 5. Per-clip processing ────────────────────────────────────────────
    job.status = JobStatus.PROCESSING_CLIPS
    job.progress = _PROGRESS_PER_CLIP_START
    job_store.update_job(job)

    clip_progress_range = _PROGRESS_DONE - _PROGRESS_PER_CLIP_START
    total_clips = len(candidates)

    for idx, candidate in enumerate(candidates):
        clip_base = _PROGRESS_PER_CLIP_START + (clip_progress_range * idx / total_clips)
        clip_weight = clip_progress_range / total_clips

        logger.info(
            "Job %s: processing clip %d/%d — '%s' [%.1f–%.1fs]",
            job.id, idx + 1, total_clips, candidate.title,
            candidate.start, candidate.end,
        )

        # 5a. Face tracking (synchronous, CPU-bound)
        faces = await asyncio.to_thread(
            track_faces, source_info, candidate.start, candidate.end,
        )
        job.progress = clip_base + clip_weight * 0.25
        job_store.update_job(job)

        # 5b. Reframe
        reframe = build_reframe(source_info, faces)
        job.progress = clip_base + clip_weight * 0.35
        job_store.update_job(job)

        # 5c. Captions
        caption_track = build_caption_track(transcript, candidate.start, candidate.end)
        clip_duration = candidate.end - candidate.start
        caption_dir = ensure_dir(job.job_dir / f"clip_{idx}" / "captions")
        render_captions(caption_track, clip_duration, caption_dir)
        caption_frame_dir = caption_track.frame_dir
        job.progress = clip_base + clip_weight * 0.60
        job_store.update_job(job)

        # 5d. Build a clip-specific EDL covering only this candidate's range
        clip_edl = EDL(
            entries=[
                EDLEntry(
                    type=EDLEntryType.KEEP,
                    start=candidate.start,
                    end=candidate.end,
                )
            ],
            source_duration=source_info.duration,
        )

        # 5e. Export
        output_path = ensure_dir(job.job_dir / "output") / f"clip_{idx}.mp4"
        await export_clip(
            source_path=source_path,
            edl=clip_edl,
            reframe=reframe,
            caption_frame_dir=caption_frame_dir,
            output_path=output_path,
        )
        job.progress = clip_base + clip_weight
        job_store.update_job(job)

        job.clips.append(
            ClipOutput(
                index=idx,
                title=candidate.title,
                path=output_path,
                duration=clip_duration,
                hook_score=candidate.hook_score,
            )
        )
        job_store.update_job(job)
        logger.info("Job %s: clip %d exported to %s", job.id, idx, output_path)

    # ── Done ──────────────────────────────────────────────────────────────
    job.status = JobStatus.DONE
    job.progress = _PROGRESS_DONE
    job_store.update_job(job)
    logger.info("Job %s: pipeline complete — %d clips", job.id, len(job.clips))
