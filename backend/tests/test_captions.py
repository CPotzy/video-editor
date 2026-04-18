"""Tests for caption layout and track building."""

from __future__ import annotations

import pytest

from PIL import ImageFont

from reels_pipeline.caption_render.layout import break_into_groups, get_font
from reels_pipeline.config import Settings
from reels_pipeline.models import (
    CaptionGroup,
    CaptionTrack,
    CaptionWord,
    Transcript,
    TranscriptSegment,
    Word,
)
from reels_pipeline.pipeline.captions import build_caption_track


# ── Helpers ──────────────────────────────────────────────────────────────────


def _make_words(specs: list[tuple[str, float, float]]) -> list[Word]:
    """Build Word objects from (text, start, end) tuples."""
    return [Word(text=t, start=s, end=e) for t, s, e in specs]


def _make_transcript(words: list[Word]) -> Transcript:
    """Wrap words into a single-segment transcript."""
    if not words:
        return Transcript(segments=[])
    seg = TranscriptSegment(
        start=words[0].start,
        end=words[-1].end,
        text=" ".join(w.text for w in words),
        words=words,
    )
    return Transcript(segments=[seg])


def _default_settings(**overrides) -> Settings:  # type: ignore[no-untyped-def]
    defaults = dict(
        caption_words_per_group=5,
        caption_font="Arial",
        caption_font_size=48,
        output_width=1080,
        output_height=1920,
    )
    defaults.update(overrides)
    return Settings(**defaults)


@pytest.fixture()
def default_font() -> ImageFont.FreeTypeFont:
    """A font for testing layout -- use the Pillow default at a reasonable size."""
    return get_font("Arial", 48)


# ── break_into_groups ─────────────────────────────────────────────────────────


class TestBreakIntoGroups:
    """Tests for break_into_groups from caption_render.layout."""

    def test_respects_max_words(self, default_font: ImageFont.FreeTypeFont) -> None:
        """No group should contain more than max_words."""
        words = _make_words([
            ("one", 0.0, 0.3),
            ("two", 0.35, 0.6),
            ("three", 0.65, 0.9),
            ("four", 0.95, 1.2),
            ("five", 1.25, 1.5),
            ("six", 1.55, 1.8),
            ("seven", 1.85, 2.1),
            ("eight", 2.15, 2.4),
        ])
        max_words = 3
        groups = break_into_groups(
            words, max_width=9999, font=default_font, max_words=max_words
        )

        for i, group in enumerate(groups):
            assert len(group.words) <= max_words, (
                f"Group {i} has {len(group.words)} words, exceeds max_words={max_words}"
            )

    def test_timing_matches_first_last_word(self, default_font: ImageFont.FreeTypeFont) -> None:
        """Group start/end should match the first/last word in the group."""
        words = _make_words([
            ("hello", 1.0, 1.5),
            ("beautiful", 1.6, 2.2),
            ("world", 2.3, 2.8),
        ])
        groups = break_into_groups(words, max_width=9999, font=default_font, max_words=5)

        for group in groups:
            assert group.start == group.words[0].start, (
                f"Group start {group.start} != first word start {group.words[0].start}"
            )
            assert group.end == group.words[-1].end, (
                f"Group end {group.end} != last word end {group.words[-1].end}"
            )

    def test_all_words_assigned(self, default_font: ImageFont.FreeTypeFont) -> None:
        """Every input word appears in exactly one group."""
        words = _make_words([
            ("a", 0.0, 0.1),
            ("b", 0.15, 0.25),
            ("c", 0.3, 0.4),
            ("d", 0.45, 0.55),
            ("e", 0.6, 0.7),
            ("f", 0.75, 0.85),
            ("g", 0.9, 1.0),
        ])
        groups = break_into_groups(words, max_width=9999, font=default_font, max_words=3)

        total_words = sum(len(g.words) for g in groups)
        assert total_words == len(words), (
            f"Expected {len(words)} words across groups, got {total_words}"
        )

    def test_empty_words(self, default_font: ImageFont.FreeTypeFont) -> None:
        """Empty word list yields empty group list."""
        groups = break_into_groups([], max_width=9999, font=default_font, max_words=5)
        assert groups == []

    def test_narrow_width_forces_small_groups(self, default_font: ImageFont.FreeTypeFont) -> None:
        """When max_width is very small, groups should have fewer words."""
        words = _make_words([
            ("supercalifragilistic", 0.0, 0.5),
            ("expialidocious", 0.6, 1.0),
            ("is", 1.1, 1.2),
            ("a", 1.3, 1.35),
        ])
        # Very narrow width -- each long word alone fills the line
        groups_narrow = break_into_groups(words, max_width=50, font=default_font, max_words=10)
        groups_wide = break_into_groups(words, max_width=9999, font=default_font, max_words=10)

        assert len(groups_narrow) >= len(groups_wide), (
            f"Narrow width produced {len(groups_narrow)} groups, "
            f"wide produced {len(groups_wide)} -- narrow should have >= groups"
        )

    @pytest.mark.parametrize("max_words", [1, 2, 4, 6])
    def test_max_words_parametrized(
        self, max_words: int, default_font: ImageFont.FreeTypeFont
    ) -> None:
        """Group size is bounded by max_words for various values."""
        words = _make_words([
            (f"word{i}", i * 0.3, i * 0.3 + 0.25) for i in range(12)
        ])
        groups = break_into_groups(
            words, max_width=9999, font=default_font, max_words=max_words
        )
        for group in groups:
            assert len(group.words) <= max_words


# ── build_caption_track ───────────────────────────────────────────────────────


class TestBuildCaptionTrack:
    """Tests for build_caption_track from pipeline.captions."""

    def test_filters_by_time(self) -> None:
        """Only words within the clip range are included."""
        words = _make_words([
            ("before", 1.0, 1.5),
            ("inside", 5.0, 5.5),
            ("also", 6.0, 6.5),
            ("after", 20.0, 20.5),
        ])
        transcript = _make_transcript(words)
        s = _default_settings()
        track = build_caption_track(transcript, clip_start=4.0, clip_end=10.0, settings=s)

        # Collect all word texts from all groups
        all_texts = [w.text for g in track.groups for w in g.words]
        assert "before" not in all_texts, "Word 'before' should be excluded (before clip)"
        assert "after" not in all_texts, "Word 'after' should be excluded (after clip)"
        assert "inside" in all_texts, "Word 'inside' should be included"
        assert "also" in all_texts, "Word 'also' should be included"

    def test_word_timestamps_preserved(self) -> None:
        """Word timestamps remain in source-relative time (not shifted)."""
        words = _make_words([
            ("hello", 10.0, 10.5),
            ("world", 11.0, 11.5),
        ])
        transcript = _make_transcript(words)
        s = _default_settings()
        track = build_caption_track(transcript, clip_start=9.0, clip_end=15.0, settings=s)

        all_caption_words = [w for g in track.groups for w in g.words]
        assert len(all_caption_words) >= 2

        # The current implementation preserves source-relative timestamps
        hello_word = next((w for w in all_caption_words if w.text == "hello"), None)
        assert hello_word is not None, "Expected 'hello' in caption track"
        assert hello_word.start == pytest.approx(10.0, abs=0.01), (
            f"Expected source-relative start=10.0, got {hello_word.start}"
        )

    def test_empty_produces_empty_track(self) -> None:
        """No words in range yields an empty track."""
        words = _make_words([
            ("outside", 1.0, 1.5),
        ])
        transcript = _make_transcript(words)
        s = _default_settings()
        track = build_caption_track(transcript, clip_start=5.0, clip_end=10.0, settings=s)

        assert len(track.groups) == 0, (
            f"Expected empty track, got {len(track.groups)} groups"
        )

    def test_empty_transcript(self) -> None:
        """An empty transcript yields an empty track."""
        transcript = Transcript(segments=[])
        s = _default_settings()
        track = build_caption_track(transcript, clip_start=0.0, clip_end=10.0, settings=s)
        assert len(track.groups) == 0

    def test_partial_overlap_word_included(self) -> None:
        """A word that partially overlaps the clip boundary is included."""
        words = _make_words([
            ("straddling", 4.5, 5.5),  # starts before clip, ends inside
        ])
        transcript = _make_transcript(words)
        s = _default_settings()
        track = build_caption_track(transcript, clip_start=5.0, clip_end=10.0, settings=s)

        all_texts = [w.text for g in track.groups for w in g.words]
        assert "straddling" in all_texts, (
            "Word straddling the clip boundary should be included"
        )

    def test_timestamps_non_negative(self) -> None:
        """All timestamps should be >= 0."""
        words = _make_words([
            ("first", 5.0, 5.5),
            ("second", 6.0, 6.5),
            ("third", 7.0, 7.5),
        ])
        transcript = _make_transcript(words)
        s = _default_settings()
        track = build_caption_track(transcript, clip_start=5.0, clip_end=10.0, settings=s)

        for group in track.groups:
            assert group.start >= 0, f"Group start {group.start} is negative"
            assert group.end >= 0, f"Group end {group.end} is negative"
            for w in group.words:
                assert w.start >= 0, f"Word '{w.text}' start {w.start} is negative"
                assert w.end >= 0, f"Word '{w.text}' end {w.end} is negative"

    def test_groups_respect_words_per_group(self) -> None:
        """Groups have at most caption_words_per_group words."""
        words = _make_words([
            (f"w{i}", i * 0.3, i * 0.3 + 0.25) for i in range(12)
        ])
        transcript = _make_transcript(words)
        s = _default_settings(caption_words_per_group=3)
        track = build_caption_track(transcript, clip_start=0.0, clip_end=10.0, settings=s)

        for i, group in enumerate(track.groups):
            assert len(group.words) <= 3, (
                f"Group {i} has {len(group.words)} words, exceeds words_per_group=3"
            )

    def test_all_clip_words_present(self) -> None:
        """All words within the clip range appear in the track."""
        words = _make_words([
            ("a", 1.0, 1.3),
            ("b", 1.5, 1.8),
            ("c", 2.0, 2.3),
        ])
        transcript = _make_transcript(words)
        s = _default_settings()
        track = build_caption_track(transcript, clip_start=0.0, clip_end=5.0, settings=s)

        all_texts = [w.text for g in track.groups for w in g.words]
        assert set(all_texts) == {"a", "b", "c"}, (
            f"Expected all words, got: {all_texts}"
        )
