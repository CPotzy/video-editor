"""EDL-to-FFmpeg concat demuxer file writer."""

from __future__ import annotations

from pathlib import Path

from reels_pipeline.models import EDL, EDLEntry


def write_concat_file(
    edl: EDL,
    source_path: Path,
    output_path: Path,
) -> Path:
    """Write an FFmpeg concat-demuxer text file from *edl* keep entries.

    Each keep entry becomes a stanza that references *source_path* with
    ``inpoint`` / ``outpoint`` directives so FFmpeg can seek into the source
    for each segment.

    Parameters
    ----------
    edl:
        Edit Decision List.  Only the keep entries are written.
    source_path:
        Absolute path to the source video file.
    output_path:
        Directory where the concat file will be written.

    Returns
    -------
    Path
        The path to the generated concat text file.
    """
    concat_path = output_path / "concat.txt"
    # Resolve the source path so the concat file contains an absolute
    # reference — FFmpeg requires this when ``-safe 0`` is used.
    resolved_source = str(source_path.resolve())

    lines: list[str] = []
    for entry in edl.keep_entries:
        # FFmpeg concat demuxer format:
        #   file 'path'
        #   inpoint <seconds>
        #   outpoint <seconds>
        lines.append(f"file '{resolved_source}'")
        lines.append(f"inpoint {entry.start}")
        lines.append(f"outpoint {entry.end}")

    concat_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return concat_path
