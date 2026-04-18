"""Tests for EDL construction logic in reels_pipeline.pipeline.edl."""

from __future__ import annotations

import pytest

from reels_pipeline.config import Settings
from reels_pipeline.models import (
    EDL,
    EDLEntry,
    EDLEntryType,
    Transcript,
    TranscriptSegment,
    Word,
)
from reels_pipeline.pipeline.edl import (
    build_edl,
    detect_fillers,
    find_silences,
)


# ── Helpers ──────────────────────────────────────────────────────────────────

COMMON_FILLERS = ["um", "uh", "uhm", "like", "you know", "i mean"]


def _make_words(specs: list[tuple[str, float, float]]) -> list[Word]:
    """Quick helper: build Word objects from (text, start, end) tuples."""
    return [Word(text=t, start=s, end=e) for t, s, e in specs]


def _settings(**overrides) -> Settings:  # type: ignore[no-untyped-def]
    """Build a Settings object with test-friendly defaults and optional overrides."""
    defaults = dict(
        min_silence_duration=0.5,
        silence_padding=0.05,
        min_keep_duration=0.15,
        filler_words=["um", "uh", "uhm", "like", "you know", "i mean"],
    )
    defaults.update(overrides)
    return Settings(**defaults)


# ── detect_fillers ────────────────────────────────────────────────────────────


class TestDetectFillers:
    """Tests for detect_fillers()."""

    def test_finds_common_fillers(self) -> None:
        """Single-token fillers like 'um' and 'uh' are detected."""
        words = _make_words([
            ("So", 0.0, 0.3),
            ("um", 0.5, 0.8),
            ("we", 1.0, 1.2),
            ("uh", 1.5, 1.8),
            ("go", 2.0, 2.3),
        ])
        fillers = detect_fillers(words, COMMON_FILLERS)
        filler_texts = {w.text.lower() for w in fillers}
        assert "um" in filler_texts, "Expected 'um' to be flagged"
        assert "uh" in filler_texts, "Expected 'uh' to be flagged"

    def test_ignores_normal_words(self) -> None:
        """Words that merely start with filler-like letters are NOT fillers."""
        words = _make_words([
            ("umbrella", 0.0, 0.5),
            ("uhuru", 0.6, 1.0),
            ("understand", 1.1, 1.6),
            ("likely", 1.7, 2.0),
        ])
        fillers = detect_fillers(words, COMMON_FILLERS)
        assert len(fillers) == 0, (
            f"Expected no fillers, but got: {[w.text for w in fillers]}"
        )

    def test_bigrams_you_know(self) -> None:
        """Bigram filler 'you know' flags both constituent words."""
        words = _make_words([
            ("The", 0.0, 0.2),
            ("you", 0.3, 0.5),
            ("know", 0.55, 0.8),
            ("thing", 0.9, 1.2),
        ])
        fillers = detect_fillers(words, COMMON_FILLERS)
        flagged_texts = [w.text.lower() for w in fillers]
        assert "you" in flagged_texts, "Expected 'you' from 'you know' bigram"
        assert "know" in flagged_texts, "Expected 'know' from 'you know' bigram"

    def test_bigrams_i_mean(self) -> None:
        """Bigram filler 'i mean' flags both words."""
        words = _make_words([
            ("Well", 0.0, 0.3),
            ("I", 0.4, 0.5),
            ("mean", 0.55, 0.8),
            ("it's", 0.9, 1.1),
        ])
        fillers = detect_fillers(words, COMMON_FILLERS)
        flagged_texts = [w.text.lower() for w in fillers]
        assert "i" in flagged_texts
        assert "mean" in flagged_texts

    def test_case_insensitive(self) -> None:
        """Filler detection is case-insensitive."""
        words = _make_words([
            ("UM", 0.0, 0.3),
            ("Like", 0.5, 0.8),
        ])
        fillers = detect_fillers(words, COMMON_FILLERS)
        assert len(fillers) == 2

    def test_empty_words(self) -> None:
        """No words yields no fillers."""
        assert detect_fillers([], COMMON_FILLERS) == []

    def test_empty_filler_list(self) -> None:
        """No filler definitions yields no detections."""
        words = _make_words([("um", 0.0, 0.3)])
        assert detect_fillers(words, []) == []

    def test_filler_also_single_and_bigram(self) -> None:
        """A word that is both a single filler and part of a bigram is not double-counted."""
        words = _make_words([
            ("like", 0.0, 0.3),
            ("you", 0.5, 0.7),
            ("know", 0.75, 1.0),
        ])
        fillers = detect_fillers(words, COMMON_FILLERS)
        # "like" is single filler, "you"+"know" is bigram -- 3 total
        assert len(fillers) == 3


# ── find_silences ─────────────────────────────────────────────────────────────


class TestFindSilences:
    """Tests for find_silences()."""

    def test_gaps_found(self) -> None:
        """Inter-word gaps exceeding min_gap are detected."""
        words = _make_words([
            ("hello", 1.0, 1.5),
            ("world", 3.0, 3.5),  # 1.5s gap
        ])
        silences = find_silences(words, source_duration=5.0, min_gap=0.5)
        gaps = [(s, e) for s, e in silences if s >= 1.5 and e <= 3.0]
        assert len(gaps) >= 1, "Expected a gap between 'hello' and 'world'"

    def test_no_gaps_continuous_speech(self) -> None:
        """Words with no significant gaps yield no silences."""
        words = _make_words([
            ("one", 0.0, 0.3),
            ("two", 0.32, 0.6),
            ("three", 0.62, 0.9),
        ])
        silences = find_silences(words, source_duration=0.9, min_gap=0.5)
        assert silences == [], f"Expected no silences, got {silences}"

    def test_silence_at_start(self) -> None:
        """A long gap before the first word is a leading silence."""
        words = _make_words([
            ("hello", 2.0, 2.5),
        ])
        silences = find_silences(words, source_duration=5.0, min_gap=0.5)
        leading = [s for s in silences if s[0] == 0.0]
        assert len(leading) == 1, "Expected leading silence"
        assert leading[0][1] == pytest.approx(2.0)

    def test_silence_at_end(self) -> None:
        """A long gap after the last word is a trailing silence."""
        words = _make_words([
            ("hello", 0.0, 0.5),
        ])
        silences = find_silences(words, source_duration=5.0, min_gap=0.5)
        trailing = [s for s in silences if s[1] == pytest.approx(5.0)]
        assert len(trailing) == 1, "Expected trailing silence"
        assert trailing[0][0] == pytest.approx(0.5)

    def test_empty_words_full_silence(self) -> None:
        """No words means the entire duration is silence."""
        silences = find_silences([], source_duration=10.0, min_gap=0.5)
        assert len(silences) == 1
        assert silences[0] == (0.0, 10.0)

    def test_empty_words_zero_duration(self) -> None:
        """No words and zero duration yields no silences."""
        silences = find_silences([], source_duration=0.0, min_gap=0.5)
        assert silences == []

    @pytest.mark.parametrize(
        "min_gap,expected_count",
        [
            (0.3, 2),  # Both the 0.5s and 1.5s gaps qualify
            (1.0, 1),  # Only the 1.5s gap qualifies
            (2.0, 0),  # Neither gap qualifies
        ],
    )
    def test_min_gap_threshold(self, min_gap: float, expected_count: int) -> None:
        """Different min_gap thresholds control how many silences are found."""
        words = _make_words([
            ("a", 0.0, 0.3),
            ("b", 0.8, 1.0),   # 0.5s gap before b
            ("c", 2.5, 2.8),   # 1.5s gap before c
        ])
        silences = find_silences(words, source_duration=2.8, min_gap=min_gap)
        assert len(silences) == expected_count, (
            f"With min_gap={min_gap}, expected {expected_count} silences, "
            f"got {len(silences)}: {silences}"
        )


# ── build_edl ─────────────────────────────────────────────────────────────────


class TestBuildEDL:
    """Tests for build_edl()."""

    @staticmethod
    def _transcript_from_words(words: list[Word]) -> Transcript:
        """Create a minimal transcript from a word list."""
        if not words:
            return Transcript(segments=[])
        seg = TranscriptSegment(
            start=words[0].start,
            end=words[-1].end,
            text=" ".join(w.text for w in words),
            words=words,
        )
        return Transcript(segments=[seg])

    def test_covers_full_duration(self) -> None:
        """EDL entries must span from 0 to source_duration without gaps."""
        words = _make_words([
            ("hello", 1.0, 1.5),
            ("there", 3.0, 3.5),
            ("world", 5.0, 5.5),
        ])
        transcript = self._transcript_from_words(words)
        s = _settings(
            min_silence_duration=0.5,
            silence_padding=0.0,
            min_keep_duration=0.0,
            filler_words=[],
        )
        edl = build_edl(transcript, source_duration=10.0, settings=s)

        # First entry starts at 0
        assert edl.entries[0].start == pytest.approx(0.0, abs=1e-3), (
            f"First entry starts at {edl.entries[0].start}, expected 0.0"
        )
        # Last entry ends at source_duration
        assert edl.entries[-1].end == pytest.approx(10.0, abs=1e-3), (
            f"Last entry ends at {edl.entries[-1].end}, expected 10.0"
        )
        # No gaps between entries
        for i in range(len(edl.entries) - 1):
            assert edl.entries[i].end == pytest.approx(edl.entries[i + 1].start, abs=1e-3), (
                f"Gap between entries {i} and {i+1}: "
                f"{edl.entries[i].end} != {edl.entries[i+1].start}"
            )

    def test_no_overlaps(self) -> None:
        """No two entries may overlap."""
        words = _make_words([
            ("one", 0.5, 1.0),
            ("um", 1.5, 1.8),
            ("two", 3.0, 3.5),
            ("uh", 4.0, 4.3),
            ("three", 5.0, 5.5),
        ])
        transcript = self._transcript_from_words(words)
        s = _settings(
            min_silence_duration=0.5,
            silence_padding=0.05,
            min_keep_duration=0.15,
            filler_words=["um", "uh"],
        )
        edl = build_edl(transcript, source_duration=8.0, settings=s)

        for i in range(len(edl.entries) - 1):
            assert edl.entries[i].end <= edl.entries[i + 1].start + 1e-6, (
                f"Overlap between entries {i} and {i+1}: "
                f"entry[{i}].end={edl.entries[i].end} > entry[{i+1}].start={edl.entries[i+1].start}"
            )

    def test_merges_tiny_keeps(self) -> None:
        """KEEP segments shorter than min_keep_duration are absorbed into CUT regions."""
        words = _make_words([
            ("a", 1.0, 1.05),  # only 0.05s of speech
            ("hello", 4.0, 4.5),
        ])
        transcript = self._transcript_from_words(words)
        s = _settings(
            min_silence_duration=0.5,
            silence_padding=0.0,
            min_keep_duration=0.15,
            filler_words=[],
        )
        edl = build_edl(transcript, source_duration=6.0, settings=s)

        for entry in edl.keep_entries:
            assert entry.duration >= 0.14, (
                f"Found a keep entry too short: {entry.duration}s at "
                f"[{entry.start}, {entry.end}]"
            )

    def test_padding_expands_keeps(self) -> None:
        """Keep boundaries are expanded by silence_padding."""
        words = _make_words([
            ("hello", 2.0, 2.5),
            ("world", 2.6, 3.0),
        ])
        transcript = self._transcript_from_words(words)

        # Without padding
        s_no_pad = _settings(
            min_silence_duration=0.5,
            silence_padding=0.0,
            min_keep_duration=0.0,
            filler_words=[],
        )
        edl_no_pad = build_edl(transcript, source_duration=5.0, settings=s_no_pad)

        # With padding
        s_padded = _settings(
            min_silence_duration=0.5,
            silence_padding=0.2,
            min_keep_duration=0.0,
            filler_words=[],
        )
        edl_padded = build_edl(transcript, source_duration=5.0, settings=s_padded)

        assert edl_padded.kept_duration >= edl_no_pad.kept_duration, (
            f"Padded kept_duration ({edl_padded.kept_duration}) should be >= "
            f"unpadded ({edl_no_pad.kept_duration})"
        )

    def test_empty_transcript_keeps_everything(self) -> None:
        """An empty transcript produces a single KEEP entry spanning the full duration."""
        transcript = Transcript(segments=[])
        s = _settings(
            min_silence_duration=0.5,
            silence_padding=0.0,
            min_keep_duration=0.0,
            filler_words=[],
        )
        edl = build_edl(transcript, source_duration=60.0, settings=s)

        assert len(edl.entries) == 1, (
            f"Expected 1 entry, got {len(edl.entries)}"
        )
        entry = edl.entries[0]
        assert entry.type == EDLEntryType.KEEP
        assert entry.start == pytest.approx(0.0)
        assert entry.end == pytest.approx(60.0)

    def test_source_duration_stored(self) -> None:
        """The source_duration is preserved on the EDL object."""
        transcript = Transcript(segments=[])
        s = _settings()
        edl = build_edl(transcript, source_duration=42.5, settings=s)
        assert edl.source_duration == pytest.approx(42.5)

    def test_fillers_cut(self) -> None:
        """Filler words produce CUT entries."""
        words = _make_words([
            ("So", 0.5, 0.8),
            ("um", 1.0, 1.3),
            ("yeah", 1.5, 1.8),
        ])
        transcript = self._transcript_from_words(words)
        s = _settings(
            min_silence_duration=2.0,  # high threshold so silences are not cut
            silence_padding=0.0,
            min_keep_duration=0.0,
            filler_words=["um"],
        )
        edl = build_edl(transcript, source_duration=3.0, settings=s)

        cut_reasons = [e.reason for e in edl.cut_entries if e.reason]
        has_filler_cut = any("filler" in r for r in cut_reasons)
        assert has_filler_cut, (
            f"Expected a filler cut, but cut reasons were: {cut_reasons}"
        )

    def test_all_entries_have_positive_duration(self, sample_transcript: Transcript) -> None:
        """Every entry in a built EDL has positive duration."""
        s = _settings(
            min_silence_duration=0.5,
            silence_padding=0.05,
            min_keep_duration=0.15,
            filler_words=["um", "uh"],
        )
        edl = build_edl(sample_transcript, source_duration=15.0, settings=s)
        for i, entry in enumerate(edl.entries):
            assert entry.duration > 0, (
                f"Entry {i} ({entry.type.value}) has non-positive duration: "
                f"[{entry.start}, {entry.end}]"
            )
