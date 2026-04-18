"""Tests for clip selection: pure helpers and mocked API calls.

Tests the utility functions (boundary snapping, duration filtering,
ranking) as well as the Claude API integration via unittest.mock.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest

from reels_pipeline.config import Settings
from reels_pipeline.models import (
    ClipCandidate,
    ClipSelection,
    EDL,
    EDLEntry,
    EDLEntryType,
    Transcript,
    TranscriptSegment,
    Word,
)
from reels_pipeline.pipeline.clip_select import (
    _parse_tool_response,
    _snap_to_edl_boundary,
    _snap_clip_boundaries,
    select_clips,
)


# -- Fixtures local to this module --------------------------------------------


@pytest.fixture()
def edl_for_snapping() -> EDL:
    """An EDL with well-defined keep/cut boundaries for snap tests."""
    return EDL(
        entries=[
            EDLEntry(type=EDLEntryType.CUT, start=0.0, end=2.0, reason="silence"),
            EDLEntry(type=EDLEntryType.KEEP, start=2.0, end=10.0),
            EDLEntry(type=EDLEntryType.CUT, start=10.0, end=12.0, reason="silence"),
            EDLEntry(type=EDLEntryType.KEEP, start=12.0, end=25.0),
            EDLEntry(type=EDLEntryType.CUT, start=25.0, end=28.0, reason="silence"),
            EDLEntry(type=EDLEntryType.KEEP, start=28.0, end=45.0),
            EDLEntry(type=EDLEntryType.CUT, start=45.0, end=50.0, reason="silence"),
        ],
        source_duration=50.0,
    )


# -- _snap_to_edl_boundary ---------------------------------------------------


class TestSnapToEDLBoundary:
    """Tests for _snap_to_edl_boundary()."""

    def test_exact_boundary_unchanged(self, edl_for_snapping: EDL) -> None:
        result = _snap_to_edl_boundary(2.0, edl_for_snapping)
        assert result == 2.0

    def test_snaps_to_nearest_edge(self, edl_for_snapping: EDL) -> None:
        result = _snap_to_edl_boundary(2.3, edl_for_snapping)
        assert result == 2.0, f"Expected snap to 2.0, got {result}"

    def test_snaps_to_end_edge(self, edl_for_snapping: EDL) -> None:
        result = _snap_to_edl_boundary(9.7, edl_for_snapping)
        assert result == 10.0, f"Expected snap to 10.0, got {result}"

    def test_snaps_between_keeps(self, edl_for_snapping: EDL) -> None:
        result = _snap_to_edl_boundary(11.0, edl_for_snapping)
        assert result in (10.0, 12.0), f"Expected snap to 10.0 or 12.0, got {result}"

    @pytest.mark.parametrize(
        "t,expected_options",
        [
            (0.0, {2.0}),
            (50.0, {45.0}),
            (28.5, {28.0}),
            (44.5, {45.0}),
        ],
    )
    def test_various_positions(
        self, t: float, expected_options: set[float], edl_for_snapping: EDL
    ) -> None:
        result = _snap_to_edl_boundary(t, edl_for_snapping)
        assert result in expected_options, (
            f"Snap({t}) = {result}, expected one of {expected_options}"
        )


# -- _snap_clip_boundaries ---------------------------------------------------


class TestSnapClipBoundaries:
    """Tests for _snap_clip_boundaries()."""

    def test_snaps_both_start_and_end(self, edl_for_snapping: EDL) -> None:
        clip: dict[str, Any] = {
            "start": 2.3, "end": 24.8, "title": "Test",
            "hook_score": 0.8, "reason": "Testing",
        }
        snapped = _snap_clip_boundaries(clip, edl_for_snapping)
        assert snapped["start"] == 2.0
        assert snapped["end"] == 25.0

    def test_preserves_other_fields(self, edl_for_snapping: EDL) -> None:
        clip: dict[str, Any] = {
            "start": 3.0, "end": 24.0, "title": "My Great Clip",
            "hook_score": 0.9, "reason": "Very engaging",
        }
        snapped = _snap_clip_boundaries(clip, edl_for_snapping)
        assert snapped["title"] == "My Great Clip"
        assert snapped["hook_score"] == 0.9
        assert snapped["reason"] == "Very engaging"

    def test_swapped_start_end_corrected(self, edl_for_snapping: EDL) -> None:
        clip: dict[str, Any] = {
            "start": 44.5, "end": 2.3, "title": "Swapped",
            "hook_score": 0.5, "reason": "Test",
        }
        snapped = _snap_clip_boundaries(clip, edl_for_snapping)
        assert snapped["start"] < snapped["end"]

    def test_does_not_mutate_original(self, edl_for_snapping: EDL) -> None:
        clip: dict[str, Any] = {
            "start": 2.3, "end": 24.8, "title": "Test",
            "hook_score": 0.7, "reason": "Test",
        }
        orig_start, orig_end = clip["start"], clip["end"]
        _snap_clip_boundaries(clip, edl_for_snapping)
        assert clip["start"] == orig_start
        assert clip["end"] == orig_end


# -- Duration filtering -------------------------------------------------------


class TestFilterByDuration:
    @staticmethod
    def _make_candidates(durations: list[float]) -> list[ClipCandidate]:
        return [
            ClipCandidate(start=0.0, end=d, title=f"Clip {i}", hook_score=0.5)
            for i, d in enumerate(durations)
        ]

    def test_filter_too_short(self) -> None:
        filtered = [c for c in self._make_candidates([5, 20, 30, 8, 60]) if c.duration >= 15]
        assert len(filtered) == 3

    def test_filter_too_long(self) -> None:
        filtered = [c for c in self._make_candidates([30, 60, 95, 45, 120]) if c.duration <= 90]
        assert len(filtered) == 3

    def test_filter_combined(self) -> None:
        filtered = [c for c in self._make_candidates([5, 20, 95, 45, 60]) if 15 <= c.duration <= 90]
        assert len(filtered) == 3


# -- Ranking ------------------------------------------------------------------


class TestRanking:
    def test_ranking_descending(self) -> None:
        candidates = [
            ClipCandidate(start=0, end=20, title="Low", hook_score=0.2),
            ClipCandidate(start=0, end=20, title="High", hook_score=0.9),
            ClipCandidate(start=0, end=20, title="Mid", hook_score=0.5),
            ClipCandidate(start=0, end=20, title="Very High", hook_score=0.95),
        ]
        scores = [c.hook_score for c in ClipSelection(candidates=candidates).ranked]
        assert scores == sorted(scores, reverse=True)

    def test_ranking_preserves_all(self) -> None:
        candidates = [
            ClipCandidate(start=0, end=20, title=f"C{i}", hook_score=i * 0.1)
            for i in range(1, 8)
        ]
        assert len(ClipSelection(candidates=candidates).ranked) == len(candidates)

    def test_ranking_stable_for_ties(self) -> None:
        candidates = [
            ClipCandidate(start=0, end=20, title=t, hook_score=0.5)
            for t in ("A", "B", "C")
        ]
        assert {c.title for c in ClipSelection(candidates=candidates).ranked} == {"A", "B", "C"}


# -- Helpers for mocked API tests ---------------------------------------------


def _make_tool_use_block(clips: list[dict[str, Any]]) -> SimpleNamespace:
    return SimpleNamespace(type="tool_use", name="submit_clips", input={"clips": clips})


def _make_text_block(text: str) -> SimpleNamespace:
    return SimpleNamespace(type="text", text=text)


def _make_response(clips: list[dict[str, Any]]) -> SimpleNamespace:
    return SimpleNamespace(
        content=[_make_text_block("Selections:"), _make_tool_use_block(clips)],
    )


def _test_settings(**overrides: Any) -> Settings:
    defaults: dict[str, Any] = dict(
        jobs_dir=Path("/tmp/reels-pipeline-test/jobs"),
        anthropic_api_key="test-key-123",
        clip_model="claude-sonnet-4-20250514",
        max_clips=5,
        min_clip_duration=15.0,
        max_clip_duration=90.0,
    )
    defaults.update(overrides)
    return Settings(**defaults)


def _make_transcript() -> Transcript:
    words = [
        Word(text="Hello", start=2.0, end=2.5),
        Word(text="world", start=2.6, end=3.0),
        Word(text="this", start=3.1, end=3.4),
        Word(text="is", start=3.5, end=3.7),
        Word(text="a", start=3.8, end=3.9),
        Word(text="test", start=4.0, end=4.3),
    ]
    seg = TranscriptSegment(
        start=words[0].start, end=words[-1].end,
        text=" ".join(w.text for w in words), words=words,
    )
    return Transcript(language="en", segments=[seg])


def _make_api_edl() -> EDL:
    return EDL(
        entries=[
            EDLEntry(type=EDLEntryType.CUT, start=0.0, end=2.0, reason="silence"),
            EDLEntry(type=EDLEntryType.KEEP, start=2.0, end=15.0),
            EDLEntry(type=EDLEntryType.CUT, start=15.0, end=17.0, reason="silence"),
            EDLEntry(type=EDLEntryType.KEEP, start=17.0, end=40.0),
            EDLEntry(type=EDLEntryType.CUT, start=40.0, end=42.0, reason="silence"),
            EDLEntry(type=EDLEntryType.KEEP, start=42.0, end=55.0),
            EDLEntry(type=EDLEntryType.CUT, start=55.0, end=60.0, reason="silence"),
        ],
        source_duration=60.0,
    )


# -- _parse_tool_response ----------------------------------------------------


class TestParseToolResponse:
    def test_parses_clips_from_tool_use(self) -> None:
        clips = [
            {"start": 2.0, "end": 18.0, "title": "Hook", "hook_score": 0.9, "reason": "Strong."},
            {"start": 20.0, "end": 45.0, "title": "Insight", "hook_score": 0.7, "reason": "Arc."},
        ]
        result = _parse_tool_response(_make_response(clips))
        assert len(result) == 2
        assert result[0]["title"] == "Hook"

    def test_no_tool_use_returns_empty(self) -> None:
        resp = SimpleNamespace(content=[_make_text_block("No clips.")])
        assert _parse_tool_response(resp) == []

    def test_wrong_tool_name_returns_empty(self) -> None:
        block = SimpleNamespace(
            type="tool_use", name="wrong",
            input={"clips": [{"start": 0, "end": 10, "title": "X", "hook_score": 0.5, "reason": "Y"}]},
        )
        assert _parse_tool_response(SimpleNamespace(content=[block])) == []

    def test_string_input_parsed(self) -> None:
        clips = [{"start": 5.0, "end": 20.0, "title": "Test", "hook_score": 0.8, "reason": "Good."}]
        block = SimpleNamespace(type="tool_use", name="submit_clips", input=json.dumps({"clips": clips}))
        result = _parse_tool_response(SimpleNamespace(content=[block]))
        assert len(result) == 1

    def test_empty_clips_array(self) -> None:
        assert _parse_tool_response(_make_response([])) == []


# -- select_clips (mocked Anthropic API) -------------------------------------


def _mock_settings(**overrides: Any) -> SimpleNamespace:
    """Create a mock settings namespace with test-friendly defaults."""
    defaults: dict[str, Any] = dict(
        clip_provider="anthropic",
        anthropic_api_key="test-key-123",
        google_api_key=None,
        clip_model="claude-sonnet-4-20250514",
        max_clips=5,
        min_clip_duration=15.0,
        max_clip_duration=90.0,
    )
    defaults.update(overrides)
    return SimpleNamespace(**defaults)


class TestSelectClipsMocked:
    """select_clips is sync. We mock _call_anthropic to return raw clip dicts."""

    def test_parses_tool_use_into_candidates(self) -> None:
        mock_clips = [
            {"start": 2.5, "end": 18.0, "title": "Opening Hook", "hook_score": 0.9, "reason": "Strong."},
            {"start": 17.5, "end": 45.0, "title": "Key Insight", "hook_score": 0.75, "reason": "Good arc."},
        ]
        with patch("reels_pipeline.pipeline.clip_select._call_anthropic", return_value=mock_clips):
            result = select_clips(_make_transcript(), _make_api_edl(), _mock_settings())
        assert isinstance(result, ClipSelection)
        assert len(result.candidates) >= 1

    def test_empty_response_returns_empty_selection(self) -> None:
        with patch("reels_pipeline.pipeline.clip_select._call_anthropic", return_value=[]):
            result = select_clips(_make_transcript(), _make_api_edl(), _mock_settings())
        assert len(result.candidates) == 0

    def test_missing_api_key_raises(self) -> None:
        with pytest.raises(RuntimeError, match="API key"):
            select_clips(_make_transcript(), _make_api_edl(), _mock_settings(anthropic_api_key=None))

    def test_short_clips_filtered_out(self) -> None:
        mock_clips = [
            {"start": 2.0, "end": 5.0, "title": "Too Short", "hook_score": 0.9, "reason": "Short."},
            {"start": 2.0, "end": 55.0, "title": "Just Right", "hook_score": 0.8, "reason": "Good."},
        ]
        with patch("reels_pipeline.pipeline.clip_select._call_anthropic", return_value=mock_clips):
            result = select_clips(_make_transcript(), _make_api_edl(), _mock_settings())
        titles = {c.title for c in result.candidates}
        assert "Too Short" not in titles
        assert "Just Right" in titles

    def test_candidates_sorted_by_hook_score(self) -> None:
        mock_clips = [
            {"start": 2.0, "end": 40.0, "title": "Low", "hook_score": 0.3, "reason": "A"},
            {"start": 2.0, "end": 55.0, "title": "High", "hook_score": 0.95, "reason": "B"},
            {"start": 17.0, "end": 40.0, "title": "Mid", "hook_score": 0.6, "reason": "C"},
        ]
        with patch("reels_pipeline.pipeline.clip_select._call_anthropic", return_value=mock_clips):
            result = select_clips(_make_transcript(), _make_api_edl(), _mock_settings())
        if len(result.candidates) >= 2:
            for i in range(len(result.candidates) - 1):
                assert result.candidates[i].hook_score >= result.candidates[i + 1].hook_score

    def test_max_clips_respected(self) -> None:
        mock_clips = [
            {"start": 2.0, "end": 40.0, "title": f"Clip {i}", "hook_score": round(0.5 + i * 0.04, 2), "reason": f"R{i}"}
            for i in range(10)
        ]
        with patch("reels_pipeline.pipeline.clip_select._call_anthropic", return_value=mock_clips):
            result = select_clips(_make_transcript(), _make_api_edl(), _mock_settings(max_clips=3))
        assert len(result.candidates) <= 3
