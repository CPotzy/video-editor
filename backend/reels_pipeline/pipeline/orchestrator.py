"""Pipeline orchestrator — runs the full video-to-reels pipeline with checkpointing."""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Callable
from enum import Enum
from pathlib import Path
from typing import Optional

from reels_pipeline.config import Settings
from reels_pipeline.models import (
    ClipCandidate,
    ClipOutput,
    Job,
    JobStatus,
)
from reels_pipeline.utils.io import ensure_dir, load_json, save_json

logger = logging.getLogger(__name__)

# ── Stage enumeration (for checkpointing) ───────────────────────────────────

class Stage(str, Enum):
    """Ordered pipeline stages.  The value doubles as a human-readable label."""

    PROBE = "probe"
    TRANSCRIBE = "transcribe"
    BUILD_EDL = "build_edl"
    SELECT_CLIPS = "select_clips"
    PROCESS_CLIPS = "process_clips"

    @classmethod
    def ordered(cls) -> list[Stage]:
        return [cls.PROBE, cls.TRANSCRIBE, cls.BUILD_EDL, cls.SELECT_CLIPS, cls.PROCESS_CLIPS]


# Progress weight per stage (should sum to ~1.0)
_STAGE_WEIGHTS: dict[Stage, float] = {
    Stage.PROBE: 0.02,
    Stage.TRANSCRIBE: 0.20,
    Stage.BUILD_EDL: 0.03,
    Stage.SELECT_CLIPS: 0.10,
    Stage.PROCESS_CLIPS: 0.65,
}


ProgressCallback = Callable[[str, float], None]


# ── Orchestrator ─────────────────────────────────────────────────────────────


class PipelineOrchestrator:
    """Runs the full video-to-reels pipeline with checkpoint/resume support.

    Usage::

        orch = PipelineOrchestrator(settings)
        job = await orch.run(Path("interview.mp4"))
    """

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    # ── Checkpoint helpers ───────────────────────────────────────────────

    def _job_path(self, job: Job) -> Path:
        job_dir = self.settings.jobs_dir / job.id
        return job_dir / "job.json"

    def _save_checkpoint(self, job: Job) -> None:
        path = self._job_path(job)
        save_json(job, path)
        logger.debug("Checkpoint saved: %s (status=%s)", path, job.status.value)

    def _load_checkpoint(self, job_id: str) -> Job:
        path = self.settings.jobs_dir / job_id / "job.json"
        if not path.exists():
            raise FileNotFoundError(f"No checkpoint found for job {job_id!r}: {path}")
        return load_json(path, Job)

    # ── Progress helper ──────────────────────────────────────────────────

    @staticmethod
    def _emit_progress(
        callback: Optional[ProgressCallback],
        stage: Stage,
        stage_progress: float,
        overall_offset: float,
        stage_weight: float,
    ) -> None:
        if callback is None:
            return
        overall = overall_offset + stage_weight * max(0.0, min(1.0, stage_progress))
        callback(stage.value, min(overall, 1.0))

    # ── Stage runners ────────────────────────────────────────────────────

    async def _run_probe(self, job: Job, cb: Optional[ProgressCallback], offset: float) -> float:
        from reels_pipeline.pipeline.probe import probe

        weight = _STAGE_WEIGHTS[Stage.PROBE]
        self._emit_progress(cb, Stage.PROBE, 0.0, offset, weight)

        job.status = JobStatus.PROBING
        self._save_checkpoint(job)

        job.source_info = await probe(job.source_path)

        self._emit_progress(cb, Stage.PROBE, 1.0, offset, weight)
        self._save_checkpoint(job)
        return offset + weight

    async def _run_transcribe(self, job: Job, cb: Optional[ProgressCallback], offset: float) -> float:
        from reels_pipeline.pipeline.transcribe import transcribe

        weight = _STAGE_WEIGHTS[Stage.TRANSCRIBE]
        self._emit_progress(cb, Stage.TRANSCRIBE, 0.0, offset, weight)

        job.status = JobStatus.TRANSCRIBING
        self._save_checkpoint(job)

        job.transcript = transcribe(job.source_info)

        self._emit_progress(cb, Stage.TRANSCRIBE, 1.0, offset, weight)
        self._save_checkpoint(job)
        return offset + weight

    async def _run_build_edl(self, job: Job, cb: Optional[ProgressCallback], offset: float) -> float:
        from reels_pipeline.pipeline.edl import build_edl

        weight = _STAGE_WEIGHTS[Stage.BUILD_EDL]
        self._emit_progress(cb, Stage.BUILD_EDL, 0.0, offset, weight)

        job.status = JobStatus.BUILDING_EDL
        self._save_checkpoint(job)

        job.edl = build_edl(job.transcript, job.source_info.duration)

        self._emit_progress(cb, Stage.BUILD_EDL, 1.0, offset, weight)
        self._save_checkpoint(job)
        return offset + weight

    async def _run_select_clips(self, job: Job, cb: Optional[ProgressCallback], offset: float) -> float:
        from reels_pipeline.pipeline.clip_select import select_clips

        weight = _STAGE_WEIGHTS[Stage.SELECT_CLIPS]
        self._emit_progress(cb, Stage.SELECT_CLIPS, 0.0, offset, weight)

        job.status = JobStatus.SELECTING_CLIPS
        self._save_checkpoint(job)

        job.clip_selection = select_clips(job.transcript, job.edl, self._settings)

        self._emit_progress(cb, Stage.SELECT_CLIPS, 1.0, offset, weight)
        self._save_checkpoint(job)
        return offset + weight

    async def _process_single_clip(
        self,
        job: Job,
        candidate: ClipCandidate,
        clip_index: int,
        output_dir: Path,
        cb: Optional[ProgressCallback],
        offset: float,
        clip_weight: float,
    ) -> ClipOutput:
        """Run face-track, reframe, captions, and export for a single clip candidate."""
        from reels_pipeline.pipeline.captions import build_caption_track, render_captions
        from reels_pipeline.pipeline.export import export_clip
        from reels_pipeline.pipeline.face_track import track_faces
        from reels_pipeline.pipeline.reframe import build_reframe

        sub_steps = 5  # face_track, reframe, captions, render_captions, export
        step_weight = clip_weight / sub_steps

        # a. Face track
        self._emit_progress(cb, Stage.PROCESS_CLIPS, 0.0, offset, clip_weight)
        faces = track_faces(job.source_info, candidate.start, candidate.end)
        offset_local = offset + step_weight

        # b. Compute reframe
        self._emit_progress(cb, Stage.PROCESS_CLIPS, 0.0, offset_local, step_weight)
        reframe = build_reframe(job.source_info, faces)
        offset_local += step_weight

        # c. Build caption track
        self._emit_progress(cb, Stage.PROCESS_CLIPS, 0.0, offset_local, step_weight)
        caption_track = build_caption_track(job.transcript, candidate.start, candidate.end)
        offset_local += step_weight

        # d. Render caption frames
        self._emit_progress(cb, Stage.PROCESS_CLIPS, 0.0, offset_local, step_weight)
        clip_caption_dir = output_dir / f"clip_{clip_index:03d}_captions"
        caption_frame_dir: Path | None = None
        if caption_track.groups:
            caption_frame_dir = render_captions(
                caption_track,
                candidate.duration,
                clip_caption_dir,
            )
        offset_local += step_weight

        # e. Export clip
        self._emit_progress(cb, Stage.PROCESS_CLIPS, 0.0, offset_local, step_weight)
        clip_path = output_dir / f"clip_{clip_index:03d}_{_safe_filename(candidate.title)}.mp4"

        await export_clip(
            source_path=job.source_path,
            clip_candidate=candidate,
            reframe_result=reframe,
            caption_frame_dir=caption_frame_dir,
            output_path=clip_path,
            edl=job.edl,
        )

        return ClipOutput(
            index=clip_index,
            title=candidate.title,
            path=clip_path,
            duration=candidate.duration,
            hook_score=candidate.hook_score,
        )

    async def _run_process_clips(
        self,
        job: Job,
        output_dir: Path,
        cb: Optional[ProgressCallback],
        offset: float,
    ) -> float:
        weight = _STAGE_WEIGHTS[Stage.PROCESS_CLIPS]
        job.status = JobStatus.PROCESSING_CLIPS
        self._save_checkpoint(job)

        candidates = job.clip_selection.ranked
        if not candidates:
            logger.warning("No clip candidates to process")
            self._emit_progress(cb, Stage.PROCESS_CLIPS, 1.0, offset, weight)
            return offset + weight

        # Determine which clips have already been processed (for resume)
        already_done = {c.index for c in job.clips}
        clip_weight = weight / len(candidates)

        for idx, candidate in enumerate(candidates):
            clip_index = idx + 1
            clip_offset = offset + idx * clip_weight

            if clip_index in already_done:
                logger.info("Skipping clip %d (already processed)", clip_index)
                continue

            logger.info(
                "Processing clip %d/%d: '%s' [%.1f–%.1fs]",
                clip_index,
                len(candidates),
                candidate.title,
                candidate.start,
                candidate.end,
            )

            clip_output = await self._process_single_clip(
                job=job,
                candidate=candidate,
                clip_index=clip_index,
                output_dir=output_dir,
                cb=cb,
                offset=clip_offset,
                clip_weight=clip_weight,
            )

            job.clips.append(clip_output)
            self._save_checkpoint(job)

        self._emit_progress(cb, Stage.PROCESS_CLIPS, 1.0, offset, weight)
        return offset + weight

    # ── Public API ───────────────────────────────────────────────────────

    async def run(
        self,
        source_path: Path,
        output_dir: Path | None = None,
        progress_callback: Optional[ProgressCallback] = None,
    ) -> Job:
        """Execute the full pipeline from scratch.

        Parameters
        ----------
        source_path:
            Path to the input video file.
        output_dir:
            Directory for finished clips.  Defaults to ``<jobs_dir>/<job_id>/clips``.
        progress_callback:
            Optional ``(stage_name, progress)`` callback.

        Returns
        -------
        Job
            The completed (or failed) job.
        """
        source_path = Path(source_path).resolve()
        if not source_path.exists():
            raise FileNotFoundError(f"Source video not found: {source_path}")

        job = Job(source_path=source_path)
        job_dir = self.settings.jobs_dir / job.id
        ensure_dir(job_dir)

        if output_dir is None:
            output_dir = job_dir / "clips"
        output_dir = Path(output_dir).resolve()
        ensure_dir(output_dir)

        logger.info("Starting pipeline job %s for %s", job.id, source_path.name)
        start_time = time.monotonic()

        try:
            offset = await self._run_probe(job, progress_callback, 0.0)
            offset = await self._run_transcribe(job, progress_callback, offset)
            offset = await self._run_build_edl(job, progress_callback, offset)
            offset = await self._run_select_clips(job, progress_callback, offset)
            await self._run_process_clips(job, output_dir, progress_callback, offset)

            job.status = JobStatus.DONE
            job.progress = 1.0
            self._save_checkpoint(job)

        except Exception as exc:
            logger.exception("Pipeline failed: %s", exc)
            job.status = JobStatus.FAILED
            job.error = str(exc)
            self._save_checkpoint(job)
            raise

        elapsed = time.monotonic() - start_time
        logger.info(
            "Pipeline complete: job=%s, %d clips, elapsed=%.1fs",
            job.id,
            len(job.clips),
            elapsed,
        )
        return job

    async def resume(self, job_id: str) -> Job:
        """Resume a previously checkpointed job from the last completed stage.

        Parameters
        ----------
        job_id:
            The job ID to resume.

        Returns
        -------
        Job
            The completed (or failed) job.
        """
        job = self._load_checkpoint(job_id)
        logger.info("Resuming job %s (status=%s)", job.id, job.status.value)

        if job.status == JobStatus.DONE:
            logger.info("Job %s is already done", job.id)
            return job

        if job.source_path is None or not Path(job.source_path).exists():
            raise FileNotFoundError(
                f"Source file for job {job_id} no longer exists: {job.source_path}"
            )

        job_dir = self.settings.jobs_dir / job.id
        output_dir = job_dir / "clips"
        ensure_dir(output_dir)

        start_time = time.monotonic()

        try:
            # Determine which stages are already complete based on populated fields
            offset = 0.0

            if job.source_info is None:
                offset = await self._run_probe(job, None, offset)
            else:
                offset += _STAGE_WEIGHTS[Stage.PROBE]

            if job.transcript is None:
                offset = await self._run_transcribe(job, None, offset)
            else:
                offset += _STAGE_WEIGHTS[Stage.TRANSCRIBE]

            if job.edl is None:
                offset = await self._run_build_edl(job, None, offset)
            else:
                offset += _STAGE_WEIGHTS[Stage.BUILD_EDL]

            if job.clip_selection is None:
                offset = await self._run_select_clips(job, None, offset)
            else:
                offset += _STAGE_WEIGHTS[Stage.SELECT_CLIPS]

            # Process clips always runs (it skips already-processed clips internally)
            await self._run_process_clips(job, output_dir, None, offset)

            job.status = JobStatus.DONE
            job.progress = 1.0
            self._save_checkpoint(job)

        except Exception as exc:
            logger.exception("Pipeline resume failed: %s", exc)
            job.status = JobStatus.FAILED
            job.error = str(exc)
            self._save_checkpoint(job)
            raise

        elapsed = time.monotonic() - start_time
        logger.info(
            "Pipeline resume complete: job=%s, %d clips, elapsed=%.1fs",
            job.id,
            len(job.clips),
            elapsed,
        )
        return job


# ── Helpers ──────────────────────────────────────────────────────────────────


def _safe_filename(title: str, max_len: int = 40) -> str:
    """Convert a clip title into a filesystem-safe slug."""
    slug = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in title)
    slug = slug.strip("_").lower()
    return slug[:max_len] or "untitled"


def _clip_scoped_edl(edl, clip_start: float, clip_end: float):
    """Build an EDL that contains only the keep entries overlapping the clip range.

    Entries are clamped to the clip boundaries so downstream export only
    touches the portion of the source that belongs to this clip.
    """
    from reels_pipeline.models import EDL, EDLEntry, EDLEntryType

    scoped_entries: list[EDLEntry] = []
    for entry in edl.keep_entries:
        # Skip entries outside the clip range
        if entry.end <= clip_start or entry.start >= clip_end:
            continue
        # Clamp to clip boundaries
        clamped_start = max(entry.start, clip_start)
        clamped_end = min(entry.end, clip_end)
        if clamped_end > clamped_start:
            scoped_entries.append(
                EDLEntry(
                    type=EDLEntryType.KEEP,
                    start=clamped_start,
                    end=clamped_end,
                )
            )

    # If no keep entries overlap the clip, keep the entire clip range
    if not scoped_entries:
        scoped_entries.append(
            EDLEntry(type=EDLEntryType.KEEP, start=clip_start, end=clip_end)
        )

    return EDL(
        entries=scoped_entries,
        source_duration=clip_end - clip_start,
    )
