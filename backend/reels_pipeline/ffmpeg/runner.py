"""Async subprocess wrapper for FFmpeg / FFprobe with progress parsing."""

from __future__ import annotations

import asyncio
import logging
import re
from collections.abc import Callable

from reels_pipeline.config import Settings, settings as _default_settings
from reels_pipeline.utils.time import ffmpeg_to_seconds

logger = logging.getLogger(__name__)

# Matches FFmpeg's progress output, e.g.  "time=00:01:23.45"
_TIME_RE = re.compile(r"time=(\d{2}:\d{2}:\d{2}\.\d+)")


async def run_ffmpeg(
    args: list[str],
    settings: Settings | None = None,
    progress_callback: Callable[[float], None] | None = None,
    duration: float | None = None,
) -> None:
    """Run an FFmpeg command asynchronously.

    Parameters
    ----------
    args:
        Arguments to pass *after* the ffmpeg binary (e.g. ``["-i", "in.mp4",
        "out.mp4"]``).
    settings:
        Pipeline settings (provides the ``ffmpeg_bin`` path).  Falls back to
        the module-level default when ``None``.
    progress_callback:
        Called with a progress fraction ``0..1`` as FFmpeg writes
        ``time=…`` lines to stderr.  Requires *duration* to be set.
    duration:
        Expected total duration in seconds.  When provided together with
        *progress_callback*, the callback receives a fraction in ``[0, 1]``.

    Raises
    ------
    RuntimeError
        If FFmpeg exits with a non-zero return code.
    """
    _settings = settings or _default_settings
    cmd = [_settings.ffmpeg_bin, *args]
    logger.debug("ffmpeg command: %s", " ".join(cmd))

    proc = await asyncio.create_subprocess_exec(
        *cmd,
        stdout=asyncio.subprocess.DEVNULL,
        stderr=asyncio.subprocess.PIPE,
    )

    stderr_lines: list[str] = []
    assert proc.stderr is not None  # appease type checkers

    while True:
        raw = await proc.stderr.readline()
        if not raw:
            break
        line = raw.decode("utf-8", errors="replace").rstrip()
        stderr_lines.append(line)

        if progress_callback is not None and duration and duration > 0:
            match = _TIME_RE.search(line)
            if match:
                elapsed = ffmpeg_to_seconds(match.group(1))
                fraction = min(elapsed / duration, 1.0)
                progress_callback(fraction)

    returncode = await proc.wait()

    if returncode != 0:
        # Include the last portion of stderr for diagnosis.
        tail = "\n".join(stderr_lines[-30:])
        raise RuntimeError(
            f"ffmpeg exited with code {returncode}:\n{tail}"
        )

    logger.debug("ffmpeg finished successfully")


async def run_ffprobe(
    args: list[str],
    settings: Settings | None = None,
) -> str:
    """Run FFprobe and return its stdout as a string.

    Parameters
    ----------
    args:
        Arguments to pass *after* the ffprobe binary.
    settings:
        Pipeline settings (provides the ``ffprobe_bin`` path).  Falls back
        to the module-level default when ``None``.

    Raises
    ------
    RuntimeError
        If FFprobe exits with a non-zero return code.
    """
    _settings = settings or _default_settings
    cmd = [_settings.ffprobe_bin, *args]
    logger.debug("ffprobe command: %s", " ".join(cmd))

    proc = await asyncio.create_subprocess_exec(
        *cmd,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )

    stdout_bytes, stderr_bytes = await proc.communicate()

    if proc.returncode != 0:
        stderr_text = stderr_bytes.decode("utf-8", errors="replace").strip()
        raise RuntimeError(
            f"ffprobe exited with code {proc.returncode}:\n{stderr_text}"
        )

    return stdout_bytes.decode("utf-8", errors="replace")
