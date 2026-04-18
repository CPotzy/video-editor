"""FFmpeg export: trim-based cuts + zoom + caption overlay."""

from __future__ import annotations

import logging
import os
import shutil
import tempfile
from collections.abc import Callable
from pathlib import Path

from PIL import Image

from reels_pipeline.caption_render.renderer import render_caption_frame
from reels_pipeline.caption_render.styles import default_style
from reels_pipeline.config import Settings, settings as _default_settings
from reels_pipeline.ffmpeg.runner import run_ffmpeg
from reels_pipeline.models import (
    EDL,
    CaptionTrack,
    ClipCandidate,
    EDLEntry,
    EDLEntryType,
    ReframeResult,
)

logger = logging.getLogger(__name__)


def _sub_edl_for_clip(edl: EDL, clip: ClipCandidate) -> EDL:
    """Build a sub-EDL containing only keep entries that overlap the clip."""
    sub_entries: list[EDLEntry] = []
    for entry in edl.keep_entries:
        if entry.end <= clip.start or entry.start >= clip.end:
            continue
        clamped_start = max(entry.start, clip.start)
        clamped_end = min(entry.end, clip.end)
        if clamped_end - clamped_start > 0.01:
            sub_entries.append(
                EDLEntry(type=EDLEntryType.KEEP, start=clamped_start, end=clamped_end)
            )
    return EDL(entries=sub_entries, source_duration=edl.source_duration)


def _build_output_timeline(keeps: list[EDLEntry]) -> list[tuple[float, float, float, float]]:
    """Map keep entries to output timeline.

    Returns list of (src_start, src_end, out_start, out_end).
    """
    timeline = []
    cursor = 0.0
    for entry in keeps:
        dur = entry.end - entry.start
        timeline.append((entry.start, entry.end, cursor, cursor + dur))
        cursor += dur
    return timeline


def _render_synced_captions(
    caption_track: CaptionTrack,
    timeline: list[tuple[float, float, float, float]],
    output_dir: Path,
    fps: int,
    total_duration: float,
    settings: Settings,
) -> int:
    """Render caption PNGs synced to the output timeline (after cuts).

    Returns the number of frames rendered.
    """
    style = default_style(settings)
    w, h = settings.output_width, settings.output_height
    total_frames = int(total_duration * fps) + 1

    # Build a quick lookup: for each output time, what source time is it?
    def out_to_src(out_t: float) -> float | None:
        for src_s, src_e, out_s, out_e in timeline:
            if out_s <= out_t < out_e:
                return src_s + (out_t - out_s)
        return None

    # Pre-render blank frame
    blank = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    blank_path = output_dir / "_blank.png"
    blank.save(blank_path)

    groups = caption_track.groups
    last_key = None
    last_path = blank_path

    for frame_num in range(total_frames):
        out_t = frame_num / fps
        frame_path = output_dir / f"caption_{frame_num:06d}.png"

        src_t = out_to_src(out_t)
        if src_t is None:
            # Between segments (shouldn't happen with tight timeline)
            if frame_path.exists():
                frame_path.unlink()
            os.link(blank_path, frame_path)
            continue

        # Find active caption group at this source time
        active_group = None
        highlight_idx = 0
        for g in groups:
            if g.start <= src_t < g.end:
                active_group = g
                # Find which word is highlighted
                for wi, cw in enumerate(g.words):
                    if cw.start <= src_t < cw.end:
                        highlight_idx = wi
                        break
                    elif src_t >= cw.end:
                        highlight_idx = wi
                break

        if active_group is None:
            key = ("blank",)
        else:
            key = (id(active_group), highlight_idx)

        if key == last_key:
            # Same as previous frame — hardlink
            if frame_path.exists():
                frame_path.unlink()
            os.link(last_path, frame_path)
            continue

        if active_group is None:
            if frame_path.exists():
                frame_path.unlink()
            os.link(blank_path, frame_path)
            last_key = key
            last_path = blank_path
        else:
            word_texts = [cw.text for cw in active_group.words]
            img = render_caption_frame(
                words=word_texts,
                highlight_index=highlight_idx,
                style=style,
                canvas_width=w,
                canvas_height=h,
            )
            if frame_path.exists():
                frame_path.unlink()
            img.save(frame_path)
            last_key = key
            last_path = frame_path

    return total_frames


async def export_clip(
    source_path: Path,
    clip_candidate: ClipCandidate,
    reframe_result: ReframeResult,
    caption_frame_dir: Path | None,
    output_path: Path,
    edl: EDL,
    settings: Settings | None = None,
    on_progress: Callable[[float], None] | None = None,
    caption_track: CaptionTrack | None = None,
) -> Path:
    """Export a clip with trim-based cuts, zoom per segment, and synced captions."""
    s = settings or _default_settings
    tmp_dir = Path(tempfile.mkdtemp(prefix="reels-export-"))

    try:
        sub_edl = _sub_edl_for_clip(edl, clip_candidate)
        keeps = sub_edl.keep_entries
        if not keeps:
            raise RuntimeError(f"No keep entries for clip {clip_candidate.title}")

        kept_duration = sum(e.duration for e in keeps)
        timeline = _build_output_timeline(keeps)
        has_captions = caption_track is not None and len(caption_track.groups) > 0

        # ── Render synced captions ───────────────────────────────────────
        synced_caption_dir = None
        if has_captions:
            synced_caption_dir = tmp_dir / "captions"
            synced_caption_dir.mkdir()
            logger.info("Rendering %d caption groups synced to output timeline...",
                        len(caption_track.groups))
            n_frames = _render_synced_captions(
                caption_track, timeline, synced_caption_dir,
                s.output_fps, kept_duration, s,
            )
            logger.info("Rendered %d synced caption frames", n_frames)

        # ── Determine output paths ───────────────────────────────────────
        if synced_caption_dir:
            intermediate = tmp_dir / "intermediate.mp4"
        else:
            intermediate = output_path

        output_path.parent.mkdir(parents=True, exist_ok=True)

        # ── Pass 1: trim + zoom + concat + scale ────────────────────────
        filter_parts: list[str] = []
        concat_inputs: list[str] = []

        # Alternating zoom levels for visual variety between cuts
        zoom_levels = [1.0, 1.15, 1.05, 1.2, 1.1, 1.18, 1.08, 1.12]
        src_w = reframe_result.source_width
        src_h = reframe_result.source_height
        face_kfs = reframe_result.keyframes

        for i, entry in enumerate(keeps):
            zoom = zoom_levels[i % len(zoom_levels)]

            # Find face y_center for this segment to center zoom on face
            relevant = [kf for kf in face_kfs if entry.start <= kf.timestamp <= entry.end]
            face_y = 0.35  # default bias toward upper third
            if relevant:
                face_y = sum(kf.y_center if hasattr(kf, 'y_center') else 0.35
                             for kf in relevant) / len(relevant)

            if zoom > 1.01:
                scaled_w = int(src_w * zoom)
                scaled_h = int(src_h * zoom)
                # Center crop on face position
                crop_x = max(0, min((scaled_w - src_w) // 2, scaled_w - src_w))
                crop_y = int((scaled_h - src_h) * face_y)
                crop_y = max(0, min(crop_y, scaled_h - src_h))

                filter_parts.append(
                    f"[0:v]trim=start={entry.start:.3f}:end={entry.end:.3f},"
                    f"setpts=PTS-STARTPTS,"
                    f"scale={scaled_w}:{scaled_h},"
                    f"crop={src_w}:{src_h}:{crop_x}:{crop_y}[v{i}]"
                )
            else:
                filter_parts.append(
                    f"[0:v]trim=start={entry.start:.3f}:end={entry.end:.3f},"
                    f"setpts=PTS-STARTPTS[v{i}]"
                )

            filter_parts.append(
                f"[0:a]atrim=start={entry.start:.3f}:end={entry.end:.3f},"
                f"asetpts=PTS-STARTPTS[a{i}]"
            )
            concat_inputs.append(f"[v{i}][a{i}]")

        n = len(keeps)
        concat_str = "".join(concat_inputs)

        scale_chain = (
            f"scale={s.output_width}:{s.output_height}:"
            f"force_original_aspect_ratio=decrease,"
            f"pad={s.output_width}:{s.output_height}:(ow-iw)/2:(oh-ih)/2,"
            f"fps={s.output_fps}"
        )

        if n > 1:
            filter_parts.append(f"{concat_str}concat=n={n}:v=1:a=1[cv][ca]")
            filter_parts.append(f"[cv]{scale_chain}[outv]")
            map_v, map_a = "[outv]", "[ca]"
        else:
            filter_parts.append(f"[v0]{scale_chain}[outv]")
            map_v, map_a = "[outv]", "[a0]"

        filtergraph = ";\n".join(filter_parts)

        pass1_args = [
            "-y", "-i", str(source_path.resolve()),
            "-filter_complex", filtergraph,
            "-map", map_v, "-map", map_a,
            "-c:v", "libx264", "-crf", str(s.crf),
            "-c:a", "aac", "-b:a", s.audio_bitrate,
            "-movflags", "+faststart",
            str(intermediate),
        ]

        logger.info("Pass 1: trim+zoom+concat+scale → %s (%d segments, %.1fs)",
                     intermediate.name, n, kept_duration)
        await run_ffmpeg(pass1_args, settings=s, duration=kept_duration)

        if not synced_caption_dir:
            return output_path

        # ── Pass 2: caption overlay ──────────────────────────────────────
        caption_pattern = str(synced_caption_dir / "caption_%06d.png")

        pass2_args = [
            "-y",
            "-i", str(intermediate),
            "-framerate", str(s.output_fps),
            "-f", "image2", "-start_number", "0",
            "-i", caption_pattern,
            "-filter_complex", "[1:v]format=rgba[cap];[0:v][cap]overlay=0:0:shortest=1[outv]",
            "-map", "[outv]", "-map", "0:a",
            "-c:v", "libx264", "-crf", str(s.crf),
            "-c:a", "copy", "-movflags", "+faststart",
            str(output_path),
        ]

        logger.info("Pass 2: caption overlay → %s", output_path.name)
        await run_ffmpeg(pass2_args, settings=s, duration=kept_duration)

        return output_path

    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
