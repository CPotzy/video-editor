"""FFprobe wrapper — extract source video metadata."""

from __future__ import annotations

import json
import logging
import subprocess
from pathlib import Path

from reels_pipeline.config import Settings
from reels_pipeline.models import SourceInfo

logger = logging.getLogger(__name__)


def _parse_frame_rate(rate_str: str) -> float:
    """Parse an ffprobe r_frame_rate fraction like '30000/1001' into a float."""
    if "/" in rate_str:
        num, den = rate_str.split("/", 1)
        denominator = float(den)
        if denominator == 0:
            return 0.0
        return float(num) / denominator
    return float(rate_str)


def probe(path: Path, settings: Settings) -> SourceInfo:
    """Run ffprobe and return a populated :class:`SourceInfo`.

    Executes::

        ffprobe -v quiet -print_format json -show_format -show_streams <path>

    Parses the JSON output to extract video stream width, height, fps
    (from ``r_frame_rate``), codec name, optional audio codec and sample
    rate, and duration from ``format.duration``.

    Parameters
    ----------
    path:
        Path to the source video file.
    settings:
        Pipeline settings (used for the ``ffprobe_bin`` path).

    Raises
    ------
    FileNotFoundError
        If *path* does not exist.
    RuntimeError
        If ffprobe fails or the output cannot be parsed.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Source file not found: {path}")

    cmd = [
        settings.ffprobe_bin,
        "-v", "quiet",
        "-print_format", "json",
        "-show_format",
        "-show_streams",
        str(path),
    ]

    logger.debug("Running: %s", " ".join(cmd))

    result = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )

    if result.returncode != 0:
        raise RuntimeError(
            f"ffprobe exited with code {result.returncode}: "
            f"{result.stderr.decode(errors='replace').strip()}"
        )

    try:
        data = json.loads(result.stdout.decode())
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"Failed to parse ffprobe JSON output: {exc}") from exc

    streams = data.get("streams", [])
    fmt = data.get("format", {})

    # ── Locate video stream ──────────────────────────────────────────────
    video_stream: dict | None = None
    for s in streams:
        if s.get("codec_type") == "video":
            video_stream = s
            break

    if video_stream is None:
        raise RuntimeError(f"No video stream found in {path}")

    width = int(video_stream["width"])
    height = int(video_stream["height"])
    codec = video_stream.get("codec_name", "unknown")

    # Frame rate — prefer r_frame_rate, fall back to avg_frame_rate
    fps_str = video_stream.get("r_frame_rate") or video_stream.get("avg_frame_rate", "30/1")
    fps = _parse_frame_rate(fps_str)
    if fps <= 0:
        fps_str = video_stream.get("avg_frame_rate", "30/1")
        fps = _parse_frame_rate(fps_str)
    if fps <= 0:
        fps = 30.0  # safe fallback

    # Duration from format.duration
    duration = 0.0
    if "duration" in fmt:
        duration = float(fmt["duration"])
    elif "duration" in video_stream:
        duration = float(video_stream["duration"])

    # ── Locate audio stream (optional) ───────────────────────────────────
    audio_codec: str | None = None
    audio_sample_rate: int | None = None
    for s in streams:
        if s.get("codec_type") == "audio":
            audio_codec = s.get("codec_name")
            raw_rate = s.get("sample_rate")
            if raw_rate is not None:
                audio_sample_rate = int(raw_rate)
            break

    info = SourceInfo(
        path=path,
        width=width,
        height=height,
        fps=fps,
        duration=duration,
        codec=codec,
        audio_codec=audio_codec,
        audio_sample_rate=audio_sample_rate,
    )

    logger.info(
        "Probed %s: %dx%d @ %.2f fps, %.1fs, codec=%s, audio=%s",
        path.name, width, height, fps, duration, codec, audio_codec,
    )

    return info
