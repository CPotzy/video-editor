"""Caption track orchestration -- build a caption track and render to frames."""

from __future__ import annotations

import logging
import os
import shutil
from pathlib import Path

def _safe_link(src: Path, dst: Path) -> None:
    """Create a hardlink, removing dst first if it exists."""
    if dst.exists():
        dst.unlink()
    os.link(src, dst)


from reels_pipeline.caption_render.renderer import (
    _find_active_group,
    _find_highlight_index,
    _render_blank_frame,
    render_caption_frame,
)
from reels_pipeline.caption_render.styles import default_style
from reels_pipeline.config import Settings
from reels_pipeline.models import (
    CaptionGroup,
    CaptionTrack,
    CaptionWord,
    Transcript,
    Word,
)

logger = logging.getLogger(__name__)


# ── Caption track construction ───────────────────────────────────────────────


def _filter_words(
    words: list[Word], clip_start: float, clip_end: float
) -> list[Word]:
    """Return words that overlap with *[clip_start, clip_end)*.

    Words that only partially overlap are included.  Timestamps are kept
    in source-relative time.
    """
    filtered: list[Word] = []
    for w in words:
        # Skip words entirely outside the clip.
        if w.end <= clip_start or w.start >= clip_end:
            continue
        filtered.append(w)
    return filtered


def _group_words(
    words: list[Word],
    words_per_group: int,
) -> list[CaptionGroup]:
    """Group words into display groups of *words_per_group*.

    Each group's ``start`` is the first word's start and ``end`` is the
    last word's end.
    """
    if not words:
        return []

    groups: list[CaptionGroup] = []

    for i in range(0, len(words), words_per_group):
        chunk = words[i : i + words_per_group]
        caption_words = [
            CaptionWord(
                text=w.text,
                start=w.start,
                end=w.end,
                is_highlight=False,
            )
            for w in chunk
        ]
        groups.append(
            CaptionGroup(
                words=caption_words,
                start=chunk[0].start,
                end=chunk[-1].end,
            )
        )

    return groups


def build_caption_track(
    transcript: Transcript,
    clip_start: float,
    clip_end: float,
    settings: Settings,
) -> CaptionTrack:
    """Build a :class:`CaptionTrack` for a clip extracted from *transcript*.

    1. Filter transcript words to those within ``[clip_start, clip_end]``.
    2. Group words into display groups of ``settings.caption_words_per_group``.
    3. Each group's start = first word start, end = last word end.

    Parameters
    ----------
    transcript:
        The full speech transcript.
    clip_start:
        Clip start timestamp in seconds (source-relative).
    clip_end:
        Clip end timestamp in seconds (source-relative).
    settings:
        Pipeline settings (used for ``caption_words_per_group``).

    Returns
    -------
    CaptionTrack
        An empty track if no words fall within the clip range.
    """
    all_words = transcript.words
    clip_words = _filter_words(all_words, clip_start, clip_end)

    if not clip_words:
        logger.info("No words found in clip range [%.2f, %.2f]", clip_start, clip_end)
        return CaptionTrack(groups=[])

    groups = _group_words(clip_words, settings.caption_words_per_group)

    logger.info(
        "Built caption track: %d words -> %d groups for clip [%.2f, %.2f]",
        len(clip_words),
        len(groups),
        clip_start,
        clip_end,
    )
    return CaptionTrack(groups=groups)


# ── Caption frame rendering ─────────────────────────────────────────────────


def render_caption_frames(
    track: CaptionTrack,
    output_dir: Path,
    settings: Settings,
) -> Path:
    """Render caption frames as numbered PNGs inside *output_dir*.

    For each group, for each word highlight transition, renders a PNG using
    the caption_render module.  Only re-renders when the highlighted word
    changes.  Hardlinks identical consecutive frames to save disk space.

    Parameters
    ----------
    track:
        Caption track (as produced by :func:`build_caption_track`).
    output_dir:
        Directory where ``caption_000000.png`` files will be written.
    settings:
        Pipeline settings (used for caption styling and output dimensions).

    Returns
    -------
    Path
        The output directory path.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    style = default_style(settings)

    if not track.groups:
        logger.info("Empty caption track -- skipping render")
        track.frame_dir = output_dir
        return output_dir

    # Compute total duration from track groups
    track_start = min(g.start for g in track.groups)
    track_end = max(g.end for g in track.groups)
    duration = track_end - track_start

    fps = settings.output_fps
    width = settings.output_width
    height = settings.output_height
    total_frames = max(int(duration * fps), 1)
    groups = track.groups

    # State tracking for deduplication optimisation
    prev_group_idx: int | None = None
    prev_highlight: int | None = None
    last_rendered_path: Path | None = None
    blank_path: Path | None = None

    for frame_num in range(total_frames):
        time = track_start + frame_num / fps
        frame_path = output_dir / f"caption_{frame_num:06d}.png"

        active_group = _find_active_group(groups, time)

        if active_group is None:
            # No caption at this time -- use a blank frame.
            if blank_path is None:
                blank_img = _render_blank_frame(width, height)
                blank_path = output_dir / "_blank.png"
                blank_img.save(blank_path)

            if last_rendered_path == blank_path:
                _safe_link(blank_path, frame_path)
            else:
                _safe_link(blank_path, frame_path)
                last_rendered_path = blank_path
                prev_group_idx = None
                prev_highlight = None
            continue

        # Determine group index and highlight index
        group_idx = groups.index(active_group)
        hi_idx = _find_highlight_index(active_group, time)

        if group_idx == prev_group_idx and hi_idx == prev_highlight:
            # Identical to the previous frame -- hardlink
            assert last_rendered_path is not None
            _safe_link(last_rendered_path, frame_path)
            continue

        # Must render a new frame
        word_texts = [cw.text for cw in active_group.words]
        img = render_caption_frame(
            words=word_texts,
            highlight_index=hi_idx,
            style=style,
            canvas_width=width,
            canvas_height=height,
        )
        img.save(frame_path)

        prev_group_idx = group_idx
        prev_highlight = hi_idx
        last_rendered_path = frame_path

    logger.info(
        "Rendered %d caption frames to %s (%.1fs @ %d fps)",
        total_frames,
        output_dir,
        duration,
        fps,
    )

    track.frame_dir = output_dir
    return output_dir
