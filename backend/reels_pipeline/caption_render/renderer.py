"""Pillow-based caption frame renderer.

Produces transparent RGBA PNG overlays -- one per video frame -- which are
later composited onto the final output by ffmpeg's ``overlay`` filter.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

from PIL import Image, ImageDraw

from reels_pipeline.caption_render.layout import (
    WordLayout,
    compute_layout,
    get_font,
)
from reels_pipeline.caption_render.styles import CaptionStyle
from reels_pipeline.models import CaptionGroup, CaptionTrack

logger = logging.getLogger(__name__)


# ── Single-frame renderer ───────────────────────────────────────────────────


def render_caption_frame(
    words: list[str],
    highlight_index: int,
    style: CaptionStyle,
    canvas_width: int = 1080,
    canvas_height: int = 1920,
) -> Image.Image:
    """Render one caption frame as a transparent RGBA ``Image``.

    Parameters
    ----------
    words:
        The word strings to draw on the frame.
    highlight_index:
        Index into *words* for the word to highlight.  Pass ``-1`` (or
        any out-of-range value) to highlight nothing.
    style:
        Visual parameters (font, colours, stroke, position).
    canvas_width, canvas_height:
        Output image dimensions in pixels.

    Returns
    -------
    PIL.Image.Image
        An RGBA image with a fully transparent background and the caption
        text rendered on it.
    """
    img = Image.new("RGBA", (canvas_width, canvas_height), (0, 0, 0, 0))
    if not words:
        return img

    draw = ImageDraw.Draw(img)
    font = get_font(style.font_name, style.font_size)

    layouts: list[WordLayout] = compute_layout(
        words=words,
        highlight_index=highlight_index,
        font=font,
        canvas_width=canvas_width,
        canvas_height=canvas_height,
        y_position=style.y_position,
    )

    for wl in layouts:
        fill = style.highlight_color if wl.is_highlighted else style.text_color

        if style.stroke_width > 0:
            # Pillow's built-in stroke support (available since Pillow 8.0)
            # renders the outline in a single call.
            draw.text(
                (wl.x, wl.y),
                wl.text,
                font=font,
                fill=fill,
                stroke_width=style.stroke_width,
                stroke_fill=style.stroke_color,
            )
        else:
            draw.text((wl.x, wl.y), wl.text, font=font, fill=fill)

    return img


# ── Group frame renderer ────────────────────────────────────────────────────


def _find_highlight_index(group: CaptionGroup, time: float) -> int:
    """Return the index of the word that should be highlighted at *time*.

    The highlighted word is the one whose time span contains *time*.  If
    *time* falls before any word's start we highlight the first word; if
    after all words we highlight the last.
    """
    for idx, cw in enumerate(group.words):
        if cw.start <= time < cw.end:
            return idx
    # Past the last word's end -- keep the last word highlighted.
    if group.words and time >= group.words[-1].end:
        return len(group.words) - 1
    # Before the first word but within the group window.
    return 0


def render_frames_for_group(
    group: CaptionGroup,
    style: CaptionStyle,
    output_dir: Path,
    frame_offset: int,
    fps: int,
    canvas_width: int = 1080,
    canvas_height: int = 1920,
) -> int:
    """Render PNG frames for a single ``CaptionGroup``.

    For each video frame in the group's ``[start, end)`` time range at the
    given *fps*:

    * Determine which word should be highlighted based on the frame's
      timestamp.
    * If the highlighted word changed from the previous frame, render a
      fresh PNG.  Otherwise, hardlink the previous frame to save both CPU
      time and disk space.
    * Save as ``frame_{frame_offset + i:06d}.png`` inside *output_dir*.

    Parameters
    ----------
    group:
        The caption group whose words are drawn.
    style:
        Visual parameters (font, colours, stroke, position).
    output_dir:
        Directory to write PNGs into.  Created if it does not exist.
    frame_offset:
        The starting frame number (so multiple groups can write into the
        same directory without colliding).
    fps:
        Video frame rate.
    canvas_width, canvas_height:
        Output image dimensions in pixels.

    Returns
    -------
    int
        The number of frames written.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    word_texts = [cw.text for cw in group.words]
    total_frames = max(int((group.end - group.start) * fps), 1)

    prev_highlight: int | None = None
    last_rendered_path: Path | None = None

    for i in range(total_frames):
        time = group.start + i / fps
        frame_path = output_dir / f"frame_{frame_offset + i:06d}.png"

        hi_idx = _find_highlight_index(group, time)

        if hi_idx == prev_highlight and last_rendered_path is not None:
            # Same highlight as last frame -- hardlink instead of re-rendering.
            os.link(last_rendered_path, frame_path)
        else:
            # Render a new frame.
            img = render_caption_frame(
                words=word_texts,
                highlight_index=hi_idx,
                style=style,
                canvas_width=canvas_width,
                canvas_height=canvas_height,
            )
            img.save(frame_path)
            prev_highlight = hi_idx
            last_rendered_path = frame_path

    logger.info(
        "Rendered %d caption frames for group '%s' (%.2fs-%.2fs) in %s",
        total_frames,
        group.text,
        group.start,
        group.end,
        output_dir,
    )
    return total_frames


# ── Full-track renderer ─────────────────────────────────────────────────────


def _find_active_group(
    groups: list[CaptionGroup], time: float
) -> CaptionGroup | None:
    """Return the group active at *time*, or *None*."""
    for g in groups:
        if g.start <= time < g.end:
            return g
    return None


def _render_blank_frame(width: int, height: int) -> Image.Image:
    """Return a fully transparent frame (no caption visible)."""
    return Image.new("RGBA", (width, height), (0, 0, 0, 0))


def render_caption_track(
    track: CaptionTrack,
    style: CaptionStyle,
    width: int,
    height: int,
    fps: int,
    duration: float,
    output_dir: Path,
) -> Path:
    """Render all caption frames for *track* as numbered PNGs.

    Parameters
    ----------
    track:
        The caption track containing ordered groups.
    style:
        Visual parameters.
    width, height:
        Frame dimensions.
    fps:
        Video frame rate.
    duration:
        Total clip duration in seconds.
    output_dir:
        Directory where ``caption_000000.png`` ... will be written.  Created
        if it does not exist.

    Returns
    -------
    Path
        *output_dir* (for convenience).

    Optimisation
    ------------
    A new PNG is only rendered when the active group **or** highlighted word
    index changes.  Consecutive identical frames are hardlinked (via
    ``os.link``) to the last rendered file, saving both rendering time and
    disk space.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    total_frames = max(int(duration * fps), 1)
    groups = track.groups

    # State tracking for the deduplication optimisation.
    prev_group_idx: int | None = None
    prev_highlight: int | None = None
    last_rendered_path: Path | None = None

    blank_path: Path | None = None  # cached blank-frame path

    for frame_num in range(total_frames):
        time = frame_num / fps
        frame_path = output_dir / f"caption_{frame_num:06d}.png"

        active_group = _find_active_group(groups, time)

        if active_group is None:
            # No caption at this time -- use a blank frame.
            if blank_path is None:
                blank_img = _render_blank_frame(width, height)
                blank_path = output_dir / "_blank.png"
                blank_img.save(blank_path)

            os.link(blank_path, frame_path)
            if last_rendered_path != blank_path:
                last_rendered_path = blank_path
                prev_group_idx = None
                prev_highlight = None
            continue

        # Determine group index and highlight index.
        group_idx = groups.index(active_group)
        hi_idx = _find_highlight_index(active_group, time)

        if group_idx == prev_group_idx and hi_idx == prev_highlight:
            # Identical to the previous frame -- hardlink.
            assert last_rendered_path is not None
            os.link(last_rendered_path, frame_path)
            continue

        # Must render a new frame.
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
    return output_dir
