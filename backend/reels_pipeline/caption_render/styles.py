"""Font, color, and layout presets for caption rendering.

Provides the ``CaptionStyle`` dataclass that bundles every visual parameter
needed by the renderer, plus factory helpers to build styles from
``Settings`` and a handful of named presets.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from reels_pipeline.config import Settings


# ── Colour helpers ───────────────────────────────────────────────────────────


def hex_to_rgba(hex_color: str) -> tuple[int, int, int, int]:
    """Convert a hex colour string to an ``(R, G, B, A)`` tuple.

    Supports ``#RRGGBB`` (alpha defaults to 255) and ``#RRGGBBAA``.

    Examples
    --------
    >>> hex_to_rgba("#FFD700")
    (255, 215, 0, 255)
    >>> hex_to_rgba("#00000080")
    (0, 0, 0, 128)
    """
    h = hex_color.lstrip("#")
    if len(h) == 6:
        return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16), 255)
    if len(h) == 8:
        return (
            int(h[0:2], 16),
            int(h[2:4], 16),
            int(h[4:6], 16),
            int(h[6:8], 16),
        )
    raise ValueError(f"Invalid hex colour: {hex_color!r}")


# ── Style dataclass ─────────────────────────────────────────────────────────


@dataclass(frozen=True)
class CaptionStyle:
    """Immutable bundle of visual parameters for rendered captions.

    All colour fields are stored as ``(R, G, B, A)`` tuples so the
    renderer can pass them directly to Pillow drawing calls.
    """

    font_name: str
    font_size: int
    text_color: tuple[int, int, int, int]
    highlight_color: tuple[int, int, int, int]
    stroke_color: tuple[int, int, int, int]
    stroke_width: int
    y_position: float  # fraction from top (0.0 = top, 1.0 = bottom)


# ── Factory helpers ─────────────────────────────────────────────────────────


def default_style(settings: Settings) -> CaptionStyle:
    """Build a ``CaptionStyle`` from the supplied *settings*."""
    return CaptionStyle(
        font_name=settings.caption_font,
        font_size=settings.caption_font_size,
        text_color=hex_to_rgba(settings.caption_text_color),
        highlight_color=hex_to_rgba(settings.caption_highlight_color),
        stroke_color=hex_to_rgba(settings.caption_stroke_color),
        stroke_width=settings.caption_stroke_width,
        y_position=settings.caption_y_position,
    )


# ── Named presets ───────────────────────────────────────────────────────────
# These are module-level constants using sensible hard-coded defaults.  For a
# style derived from the user's runtime configuration use ``default_style()``.

PRESETS: dict[str, CaptionStyle] = {}


def _register_presets() -> None:
    """Populate the ``PRESETS`` mapping with the built-in styles."""

    PRESETS["default"] = CaptionStyle(
        font_name="Arial",
        font_size=64,
        text_color=(255, 255, 255, 255),        # white
        highlight_color=(255, 215, 0, 255),      # gold
        stroke_color=(0, 0, 0, 255),             # black
        stroke_width=3,
        y_position=0.75,
    )

    PRESETS["bold"] = CaptionStyle(
        font_name="Arial",
        font_size=83,                            # ~1.3x of default
        text_color=(255, 255, 255, 255),
        highlight_color=(255, 69, 0, 255),       # orange-red
        stroke_color=(0, 0, 0, 255),
        stroke_width=5,
        y_position=0.75,
    )

    PRESETS["minimal"] = CaptionStyle(
        font_name="Helvetica",
        font_size=48,
        text_color=(238, 238, 238, 255),
        highlight_color=(255, 255, 255, 255),
        stroke_color=(0, 0, 0, 0),              # fully transparent
        stroke_width=0,
        y_position=0.80,
    )


_register_presets()
