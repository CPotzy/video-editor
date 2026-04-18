"""Text measurement, line breaking, and word-layout computation.

Core functions (:func:`measure_text`, :func:`break_into_lines`,
:func:`compute_layout`) operate on plain strings and Pillow ``ImageFont``
objects so they can be tested without the full pipeline.

:func:`break_into_groups` bridges back to the pipeline's ``Word`` /
``CaptionGroup`` model types for higher-level callers.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

from PIL import ImageFont

from reels_pipeline.models import CaptionGroup, CaptionWord, Word

logger = logging.getLogger(__name__)

# ── Font loading ─────────────────────────────────────────────────────────────

_font_cache: dict[tuple[str, int], ImageFont.FreeTypeFont] = {}

# Common lookup directories per platform.
_FONT_DIRS: list[Path] = [
    Path("/usr/share/fonts"),
    Path("/usr/local/share/fonts"),
    Path("/System/Library/Fonts"),
    Path("/Library/Fonts"),
    Path.home() / "Library" / "Fonts",
    Path("C:/Windows/Fonts"),
]


def _resolve_font_path(font_name: str) -> str | None:
    """Try to resolve *font_name* to a real file path.

    Accepts an absolute path that already exists, or a bare name like
    ``"Arial"`` which is searched in common font directories for
    ``Arial.ttf``, ``Arial.otf``, etc.
    """
    if Path(font_name).is_file():
        return font_name

    stem = Path(font_name).stem

    for font_dir in _FONT_DIRS:
        if not font_dir.is_dir():
            continue
        for ext in (".ttf", ".otf", ".ttc"):
            candidate = font_dir / f"{stem}{ext}"
            if candidate.is_file():
                return str(candidate)
            # Case-insensitive fallback.
            try:
                for child in font_dir.iterdir():
                    if child.suffix.lower() == ext and child.stem.lower() == stem.lower():
                        return str(child)
            except PermissionError:
                continue

    return None


def get_font(font_name: str, font_size: int) -> ImageFont.FreeTypeFont:
    """Load (and cache) a TrueType / OpenType font.

    Falls back to Pillow's built-in default if the requested font cannot be
    found.
    """
    key = (font_name, font_size)
    if key in _font_cache:
        return _font_cache[key]

    font: ImageFont.FreeTypeFont | None = None

    # 1. Direct Pillow load.
    try:
        font = ImageFont.truetype(font_name, font_size)
    except OSError:
        pass

    # 2. Manual resolution.
    if font is None:
        resolved = _resolve_font_path(font_name)
        if resolved is not None:
            try:
                font = ImageFont.truetype(resolved, font_size)
            except OSError:
                logger.warning("Font file found at %s but failed to load", resolved)

    # 3. Absolute fallback.
    if font is None:
        logger.warning(
            "Could not load font '%s'; falling back to Pillow default", font_name
        )
        font = ImageFont.load_default(size=font_size)

    _font_cache[key] = font
    return font


# ── Text measurement ─────────────────────────────────────────────────────────


def measure_text(text: str, font: ImageFont.FreeTypeFont) -> tuple[int, int]:
    """Return ``(width, height)`` of *text* rendered with *font*.

    Uses ``font.getbbox`` which accounts for actual glyph metrics including
    ascenders and descenders.
    """
    if not text:
        return (0, 0)
    bbox = font.getbbox(text)  # (left, top, right, bottom)
    width = bbox[2] - bbox[0]
    height = bbox[3] - bbox[1]
    return (width, height)


# ── Line breaking ────────────────────────────────────────────────────────────


def break_into_lines(
    words: list[str],
    font: ImageFont.FreeTypeFont,
    max_width: int,
) -> list[list[str]]:
    """Break *words* into lines that fit within *max_width* pixels.

    A greedy algorithm: words are appended to the current line until adding
    the next word would exceed *max_width*, at which point a new line is
    started.  A single word that exceeds *max_width* on its own is placed
    on its own line (it will be clipped or scaled by the renderer).

    Returns a list of lines, each line being a list of word strings.
    """
    if not words:
        return []

    lines: list[list[str]] = []
    current_line: list[str] = []
    current_text = ""

    for word in words:
        candidate = f"{current_text} {word}".strip() if current_text else word
        text_w, _ = measure_text(candidate, font)

        if text_w > max_width and current_line:
            # Current line is full -- flush it.
            lines.append(current_line)
            current_line = [word]
            current_text = word
        else:
            current_line.append(word)
            current_text = candidate

    if current_line:
        lines.append(current_line)

    return lines


# ── Layout computation ───────────────────────────────────────────────────────


@dataclass
class WordLayout:
    """Positioned word ready for the renderer to draw."""

    text: str
    x: int
    y: int
    is_highlighted: bool


def compute_layout(
    words: list[str],
    highlight_index: int,
    font: ImageFont.FreeTypeFont,
    canvas_width: int,
    canvas_height: int,
    y_position: float,
) -> list[WordLayout]:
    """Compute pixel positions for every word in *words*.

    Words are first broken into lines using :func:`break_into_lines` (with a
    generous margin from the canvas edges).  Each line is centred
    horizontally.  The block of lines is positioned vertically so that the
    vertical centre of the block sits at ``canvas_height * y_position``.

    Parameters
    ----------
    words:
        The word strings to lay out.
    highlight_index:
        Index (into the flat *words* list) of the word to mark as
        highlighted.  Pass ``-1`` to highlight nothing.
    font:
        The Pillow font used for measurement.
    canvas_width, canvas_height:
        Dimensions of the output image.
    y_position:
        Vertical position as a fraction of canvas_height (0.0 = top,
        1.0 = bottom).

    Returns
    -------
    list[WordLayout]
        One entry per word in *words*, in order, with its ``(x, y)``
        position and ``is_highlighted`` flag.
    """
    if not words:
        return []

    # Allow a small margin on either side so text doesn't hug the edges.
    margin = int(canvas_width * 0.05)
    max_width = canvas_width - 2 * margin

    lines = break_into_lines(words, font, max_width)

    space_w, _ = measure_text(" ", font)

    # Pre-compute the height of each line (max word height on that line) and
    # per-word widths.
    line_heights: list[int] = []
    line_word_widths: list[list[int]] = []

    for line_words in lines:
        widths: list[int] = []
        max_h = 0
        for w in line_words:
            ww, wh = measure_text(w, font)
            widths.append(ww)
            max_h = max(max_h, wh)
        line_word_widths.append(widths)
        line_heights.append(max_h)

    line_spacing = 8
    total_block_height = sum(line_heights) + line_spacing * max(len(lines) - 1, 0)

    # Position the vertical centre of the text block at y_position.
    block_top = int(canvas_height * y_position) - total_block_height // 2

    # Clamp to keep text on screen.
    block_top = max(block_top, 4)
    block_top = min(block_top, canvas_height - total_block_height - 4)

    # Build the layout list, tracking the flat word index.
    layouts: list[WordLayout] = []
    flat_idx = 0
    y_cursor = block_top

    for line_idx, line_words in enumerate(lines):
        widths = line_word_widths[line_idx]
        line_total_w = sum(widths) + space_w * max(len(line_words) - 1, 0)

        # Centre the line horizontally.
        x_cursor = (canvas_width - line_total_w) // 2
        x_cursor = max(x_cursor, margin)

        for word_idx, word in enumerate(line_words):
            layouts.append(
                WordLayout(
                    text=word,
                    x=x_cursor,
                    y=y_cursor,
                    is_highlighted=(flat_idx == highlight_index),
                )
            )
            x_cursor += widths[word_idx] + space_w
            flat_idx += 1

        y_cursor += line_heights[line_idx] + line_spacing

    return layouts


# ── Word → CaptionGroup grouping ────────────────────────────────────────────


def break_into_groups(
    words: list[Word],
    max_width: int,
    font: ImageFont.FreeTypeFont,
    max_words: int = 5,
) -> list[CaptionGroup]:
    """Split *words* into display groups that fit within *max_width*.

    Each group contains up to *max_words* words **and** its rendered text
    fits within *max_width* pixels.  When adding the next word would exceed
    either limit the current group is flushed and a new one started.

    Word timing from the source ``Word`` objects is preserved in the
    resulting ``CaptionWord`` entries, and the group's ``start`` / ``end``
    span from the first word's start to the last word's end.

    Returns an empty list when *words* is empty.
    """
    if not words:
        return []

    groups: list[CaptionGroup] = []
    current_words: list[CaptionWord] = []
    current_text = ""

    for word in words:
        # Build the candidate line with this word appended.
        candidate = f"{current_text} {word.text}".strip() if current_text else word.text
        text_w, _ = measure_text(candidate, font)

        fits = text_w <= max_width and len(current_words) < max_words

        if not fits and current_words:
            # Flush the current group.
            groups.append(
                CaptionGroup(
                    words=current_words,
                    start=current_words[0].start,
                    end=current_words[-1].end,
                )
            )
            current_words = []
            current_text = ""

        caption_word = CaptionWord(
            text=word.text,
            start=word.start,
            end=word.end,
            is_highlight=False,
        )
        current_words.append(caption_word)
        current_text = " ".join(cw.text for cw in current_words)

    # Flush remaining words.
    if current_words:
        groups.append(
            CaptionGroup(
                words=current_words,
                start=current_words[0].start,
                end=current_words[-1].end,
            )
        )

    return groups
