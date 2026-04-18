"""Timestamp conversion helpers."""

from __future__ import annotations


def seconds_to_ffmpeg(seconds: float) -> str:
    """Convert seconds to HH:MM:SS.mmm format for FFmpeg."""
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = seconds % 60
    return f"{h:02d}:{m:02d}:{s:06.3f}"


def ffmpeg_to_seconds(ts: str) -> float:
    """Parse HH:MM:SS.mmm or SS.mmm to seconds."""
    parts = ts.split(":")
    if len(parts) == 3:
        return int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2])
    if len(parts) == 2:
        return int(parts[0]) * 60 + float(parts[1])
    return float(parts[0])


def clamp(value: float, lo: float, hi: float) -> float:
    """Clamp a value between lo and hi."""
    return max(lo, min(hi, value))


def format_duration(seconds: float) -> str:
    """Human-readable duration string, e.g. '1m 23s'."""
    if seconds < 60:
        return f"{seconds:.1f}s"
    m = int(seconds // 60)
    s = seconds % 60
    if m < 60:
        return f"{m}m {s:.0f}s"
    h = m // 60
    m = m % 60
    return f"{h}h {m}m {s:.0f}s"
