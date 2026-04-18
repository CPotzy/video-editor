"""Edit Decision List construction -- pure functions.

This module analyses a :class:`Transcript` and produces an :class:`EDL` that
marks which portions of the source video should be kept and which should be cut
(silences, filler words, etc.).

Algorithm
---------
1. Collect all words from the transcript.
2. Flag filler words (case-insensitive match against ``settings.filler_words``).
3. Find gaps between words > ``min_silence_duration`` and mark as silence cuts.
4. Also cut out filler words.
5. Build keep/cut entries covering the full duration (0 to ``source_duration``).
6. Merge tiny keep segments (< ``min_keep_duration``) into surrounding cuts.
7. Pad keep boundaries by ``silence_padding`` for natural transitions.
8. Clamp all boundaries to ``[0, source_duration]``.
"""

from __future__ import annotations

import logging

from reels_pipeline.config import Settings
from reels_pipeline.models import (
    EDL,
    EDLEntry,
    EDLEntryType,
    Transcript,
    Word,
)
from reels_pipeline.utils.time import clamp

logger = logging.getLogger(__name__)


# ── Filler detection ─────────────────────────────────────────────────────────


def detect_fillers(
    words: list[Word],
    filler_words: list[str],
) -> list[Word]:
    """Return the subset of *words* that are filler words.

    Both single-token fillers (``"um"``) and bigram fillers (``"you know"``)
    are matched.  Matching is case-insensitive and strips leading/trailing
    whitespace from each word's text.
    """
    if not words or not filler_words:
        return []

    # Partition filler list into single-word and bigram sets for fast lookups.
    single_fillers: set[str] = set()
    bigram_fillers: set[str] = set()
    for f in filler_words:
        normalised = f.lower().strip()
        if " " in normalised:
            bigram_fillers.add(normalised)
        else:
            single_fillers.add(normalised)

    flagged: list[Word] = []
    flagged_indices: set[int] = set()

    # Single-word matches
    for idx, w in enumerate(words):
        if w.text.lower().strip() in single_fillers:
            flagged.append(w)
            flagged_indices.add(idx)

    # Bigram matches -- flag both words
    for idx in range(len(words) - 1):
        bigram = f"{words[idx].text.lower().strip()} {words[idx + 1].text.lower().strip()}"
        if bigram in bigram_fillers:
            for j in (idx, idx + 1):
                if j not in flagged_indices:
                    flagged.append(words[j])
                    flagged_indices.add(j)

    # Return in temporal order
    flagged.sort(key=lambda w: w.start)
    return flagged


# ── Silence detection ────────────────────────────────────────────────────────


def find_silences(
    words: list[Word],
    source_duration: float,
    min_gap: float,
) -> list[tuple[float, float]]:
    """Find gaps between words that exceed *min_gap* seconds.

    Also considers the gap from time-zero to the first word and from the last
    word to *source_duration*.

    Returns a list of ``(start, end)`` tuples.
    """
    if not words:
        # The entire file is silence
        if source_duration > 0:
            return [(0.0, source_duration)]
        return []

    sorted_words = sorted(words, key=lambda w: w.start)
    silences: list[tuple[float, float]] = []

    # Leading silence
    if sorted_words[0].start >= min_gap:
        silences.append((0.0, sorted_words[0].start))

    # Inter-word gaps
    for i in range(len(sorted_words) - 1):
        gap_start = sorted_words[i].end
        gap_end = sorted_words[i + 1].start
        if gap_end - gap_start >= min_gap:
            silences.append((gap_start, gap_end))

    # Trailing silence
    last_end = sorted_words[-1].end
    if source_duration - last_end >= min_gap:
        silences.append((last_end, source_duration))

    return silences


# ── Internal helpers ─────────────────────────────────────────────────────────


def _build_cut_intervals(
    words: list[Word],
    source_duration: float,
    min_silence_duration: float,
    filler_words: list[str],
) -> list[tuple[float, float, str]]:
    """Return a sorted list of ``(start, end, reason)`` cut intervals."""
    cuts: list[tuple[float, float, str]] = []

    # Silence cuts
    for start, end in find_silences(words, source_duration, min_silence_duration):
        cuts.append((start, end, "silence"))

    # Filler cuts -- each filler word becomes its own cut region
    for fw in detect_fillers(words, filler_words):
        cuts.append((fw.start, fw.end, f"filler: {fw.text.lower().strip()}"))

    cuts.sort(key=lambda c: c[0])
    return cuts


def _merge_overlapping_cuts(
    cuts: list[tuple[float, float, str]],
) -> list[tuple[float, float, str]]:
    """Merge overlapping / adjacent cut intervals."""
    if not cuts:
        return []

    merged: list[tuple[float, float, str]] = [cuts[0]]
    for start, end, reason in cuts[1:]:
        prev_start, prev_end, prev_reason = merged[-1]
        if start <= prev_end:
            # Overlapping -- extend and combine reasons
            combined_reason = (
                prev_reason if prev_reason == reason else f"{prev_reason}; {reason}"
            )
            merged[-1] = (prev_start, max(prev_end, end), combined_reason)
        else:
            merged.append((start, end, reason))
    return merged


def _cuts_to_entries(
    merged_cuts: list[tuple[float, float, str]],
    source_duration: float,
) -> list[EDLEntry]:
    """Build an alternating KEEP / CUT entry list covering [0, source_duration]."""
    entries: list[EDLEntry] = []
    cursor = 0.0

    for cut_start, cut_end, reason in merged_cuts:
        # Keep region before this cut
        if cut_start > cursor:
            entries.append(
                EDLEntry(type=EDLEntryType.KEEP, start=cursor, end=cut_start)
            )
        # The cut itself
        entries.append(
            EDLEntry(
                type=EDLEntryType.CUT,
                start=max(cursor, cut_start),
                end=cut_end,
                reason=reason,
            )
        )
        cursor = cut_end

    # Trailing keep region
    if cursor < source_duration:
        entries.append(
            EDLEntry(type=EDLEntryType.KEEP, start=cursor, end=source_duration)
        )

    return entries


def _merge_tiny_keeps(
    entries: list[EDLEntry],
    min_keep: float,
) -> list[EDLEntry]:
    """Merge KEEP segments shorter than *min_keep* into adjacent CUT segments."""
    if not entries:
        return []

    result: list[EDLEntry] = list(entries)
    changed = True

    while changed:
        changed = False
        new_result: list[EDLEntry] = []
        i = 0
        while i < len(result):
            entry = result[i]
            if (
                entry.type == EDLEntryType.KEEP
                and entry.duration < min_keep
            ):
                # Absorb this tiny keep into surrounding cuts
                changed = True
                if new_result and new_result[-1].type == EDLEntryType.CUT:
                    # Extend previous cut to cover this keep
                    prev = new_result[-1]
                    new_end = entry.end
                    combined_reason = prev.reason or "merged"
                    # Also absorb the next entry if it's a cut
                    if i + 1 < len(result) and result[i + 1].type == EDLEntryType.CUT:
                        next_cut = result[i + 1]
                        new_end = next_cut.end
                        combined_reason = f"{combined_reason}; {next_cut.reason or 'merged'}"
                        i += 1  # skip next cut
                    new_result[-1] = EDLEntry(
                        type=EDLEntryType.CUT,
                        start=prev.start,
                        end=new_end,
                        reason=combined_reason,
                    )
                elif i + 1 < len(result) and result[i + 1].type == EDLEntryType.CUT:
                    # Merge forward into next cut
                    next_cut = result[i + 1]
                    new_result.append(
                        EDLEntry(
                            type=EDLEntryType.CUT,
                            start=entry.start,
                            end=next_cut.end,
                            reason=next_cut.reason or "merged",
                        )
                    )
                    i += 1  # skip next cut
                else:
                    # No adjacent cut -- keep it (edge case: lone tiny keep)
                    new_result.append(entry)
            else:
                new_result.append(entry)
            i += 1
        result = new_result

    return result


def _pad_keep_boundaries(
    entries: list[EDLEntry],
    padding: float,
    source_duration: float,
) -> list[EDLEntry]:
    """Expand each KEEP entry by *padding* on both sides (stealing from cuts).

    The result is re-normalised so entries still tile [0, source_duration]
    without overlaps.  All boundaries are clamped to [0, source_duration].
    """
    if padding <= 0 or not entries:
        return list(entries)

    # Expand keeps
    expanded: list[EDLEntry] = []
    for e in entries:
        if e.type == EDLEntryType.KEEP:
            new_start = clamp(e.start - padding, 0.0, source_duration)
            new_end = clamp(e.end + padding, 0.0, source_duration)
            expanded.append(
                EDLEntry(type=EDLEntryType.KEEP, start=new_start, end=new_end)
            )
        else:
            expanded.append(EDLEntry(type=e.type, start=e.start, end=e.end, reason=e.reason))

    # Merge overlapping keeps and rebuild alternating structure
    keeps: list[tuple[float, float]] = []
    for e in expanded:
        if e.type == EDLEntryType.KEEP:
            if keeps and e.start <= keeps[-1][1]:
                keeps[-1] = (keeps[-1][0], max(keeps[-1][1], e.end))
            else:
                keeps.append((e.start, e.end))

    # Collect cut reasons from original entries for gap ranges
    original_cuts = {(e.start, e.end): e.reason for e in entries if e.type == EDLEntryType.CUT}

    # Rebuild entries from merged keep intervals
    result: list[EDLEntry] = []
    cursor = 0.0
    for k_start, k_end in keeps:
        if k_start > cursor:
            # Find a matching reason from original cuts that overlap this gap
            reason = _find_cut_reason(cursor, k_start, original_cuts)
            result.append(
                EDLEntry(type=EDLEntryType.CUT, start=cursor, end=k_start, reason=reason)
            )
        result.append(EDLEntry(type=EDLEntryType.KEEP, start=k_start, end=k_end))
        cursor = k_end

    if cursor < source_duration:
        reason = _find_cut_reason(cursor, source_duration, original_cuts)
        result.append(
            EDLEntry(type=EDLEntryType.CUT, start=cursor, end=source_duration, reason=reason)
        )

    # Filter out zero-duration entries and clamp all boundaries
    clamped: list[EDLEntry] = []
    for e in result:
        start = clamp(e.start, 0.0, source_duration)
        end = clamp(e.end, 0.0, source_duration)
        if end - start > 1e-6:
            clamped.append(
                EDLEntry(type=e.type, start=start, end=end, reason=e.reason)
            )

    return clamped


def _find_cut_reason(
    start: float,
    end: float,
    original_cuts: dict[tuple[float, float], str | None],
) -> str | None:
    """Find the reason from an original cut that overlaps the given range."""
    for (cs, ce), reason in original_cuts.items():
        # Check if there's any overlap
        if cs < end and ce > start:
            return reason
    return None


# ── Public API ───────────────────────────────────────────────────────────────


def build_edl(
    transcript: Transcript,
    source_duration: float,
    settings: Settings | None = None,
    *,
    min_silence_duration: float | None = None,
    silence_padding: float | None = None,
    min_keep_duration: float | None = None,
    filler_words: list[str] | None = None,
) -> EDL:
    """Construct an :class:`EDL` from a transcript.

    Parameters
    ----------
    transcript:
        The speech transcript of the source.
    source_duration:
        Total duration of the source in seconds.
    settings:
        Pipeline settings. Individual kwargs override settings values.
    min_silence_duration, silence_padding, min_keep_duration, filler_words:
        Optional overrides for the corresponding settings fields.
    """
    from reels_pipeline.config import settings as default_settings

    s = settings or default_settings
    _min_silence = min_silence_duration if min_silence_duration is not None else s.min_silence_duration
    _padding = silence_padding if silence_padding is not None else s.silence_padding
    _min_keep = min_keep_duration if min_keep_duration is not None else s.min_keep_duration
    _fillers = filler_words if filler_words is not None else s.filler_words

    words = transcript.words

    # Handle empty transcript -- keep everything
    if not words:
        logger.info("Empty transcript -- keeping entire source")
        return EDL(
            entries=[
                EDLEntry(type=EDLEntryType.KEEP, start=0.0, end=source_duration),
            ],
            source_duration=source_duration,
        )

    # 1-2. Identify cut intervals (silences + fillers)
    raw_cuts = _build_cut_intervals(
        words,
        source_duration,
        _min_silence,
        _fillers,
    )

    # 3. Merge overlapping cuts
    merged_cuts = _merge_overlapping_cuts(raw_cuts)

    # 5. Build alternating keep/cut entries covering [0, source_duration]
    entries = _cuts_to_entries(merged_cuts, source_duration)

    # 6. Merge tiny keeps into surrounding cuts
    entries = _merge_tiny_keeps(entries, _min_keep)

    # 7-8. Pad keep boundaries and clamp to [0, source_duration]
    entries = _pad_keep_boundaries(entries, _padding, source_duration)

    edl = EDL(entries=entries, source_duration=source_duration)

    logger.info(
        "EDL built: %d entries (%d keep, %d cut), kept %.1fs of %.1fs (%.0f%%)",
        len(edl.entries),
        len(edl.keep_entries),
        len(edl.cut_entries),
        edl.kept_duration,
        source_duration,
        100.0 * edl.kept_duration / source_duration if source_duration > 0 else 0,
    )

    return edl
