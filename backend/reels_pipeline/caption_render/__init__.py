"""Caption rendering with Pillow PNG overlays."""

from reels_pipeline.caption_render.layout import (
    WordLayout,
    break_into_groups,
    break_into_lines,
    compute_layout,
    get_font,
    measure_text,
)
from reels_pipeline.caption_render.renderer import (
    render_caption_frame,
    render_caption_track,
    render_frames_for_group,
)
from reels_pipeline.caption_render.styles import (
    PRESETS,
    CaptionStyle,
    default_style,
    hex_to_rgba,
)

__all__ = [
    "CaptionStyle",
    "PRESETS",
    "default_style",
    "hex_to_rgba",
    "WordLayout",
    "get_font",
    "measure_text",
    "break_into_groups",
    "break_into_lines",
    "compute_layout",
    "render_caption_frame",
    "render_caption_track",
    "render_frames_for_group",
]
