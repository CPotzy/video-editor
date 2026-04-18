"""Tests for Pydantic model serialization, properties, and validation."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from reels_pipeline.models import (
    ClipCandidate,
    ClipOutput,
    ClipSelection,
    CropKeyframe,
    EDL,
    EDLEntry,
    EDLEntryType,
    FaceDetection,
    Job,
    JobStatus,
    ReframeResult,
    SourceInfo,
    Transcript,
    TranscriptSegment,
    Word,
)


# -- SourceInfo round-trip ----------------------------------------------------


class TestSourceInfoSerialization:
    """SourceInfo JSON round-trip."""

    def test_round_trip_json(self, sample_source_info: SourceInfo) -> None:
        """Serialize to JSON and deserialize -- all fields must survive."""
        json_str = sample_source_info.model_dump_json()
        restored = SourceInfo.model_validate_json(json_str)
        assert restored.width == sample_source_info.width
        assert restored.height == sample_source_info.height
        assert restored.fps == sample_source_info.fps
        assert restored.duration == sample_source_info.duration
        assert restored.codec == sample_source_info.codec
        assert restored.audio_codec == sample_source_info.audio_codec
        assert restored.audio_sample_rate == sample_source_info.audio_sample_rate

    def test_round_trip_dict(self, sample_source_info: SourceInfo) -> None:
        """model_dump -> model_validate round trip."""
        data = sample_source_info.model_dump()
        restored = SourceInfo.model_validate(data)
        assert restored == sample_source_info

    def test_optional_audio_fields(self) -> None:
        """audio_codec and audio_sample_rate may be None."""
        info = SourceInfo(
            path=Path("/tmp/video.mp4"),
            width=1280,
            height=720,
            fps=24.0,
            duration=60.0,
            codec="h264",
        )
        assert info.audio_codec is None
        assert info.audio_sample_rate is None


# -- Transcript properties ----------------------------------------------------


class TestTranscriptProperties:
    """Transcript .words and .duration computed properties."""

    def test_words_flattens_all_segments(self, sample_transcript: Transcript) -> None:
        """The .words property returns every word across all segments."""
        all_words = sample_transcript.words
        total_expected = sum(len(seg.words) for seg in sample_transcript.segments)
        assert len(all_words) == total_expected, (
            f"Expected {total_expected} words, got {len(all_words)}"
        )

    def test_words_preserves_order(self, sample_transcript: Transcript) -> None:
        """Words must come out in segment order."""
        words = sample_transcript.words
        for i in range(len(words) - 1):
            assert words[i].start <= words[i + 1].start, (
                f"Word order violated at index {i}: {words[i].start} > {words[i + 1].start}"
            )

    def test_duration_matches_last_segment_end(self, sample_transcript: Transcript) -> None:
        """Transcript .duration is the end of the last segment."""
        expected = sample_transcript.segments[-1].end
        assert sample_transcript.duration == expected

    def test_duration_empty_transcript(self) -> None:
        """An empty transcript has 0 duration."""
        t = Transcript(segments=[])
        assert t.duration == 0.0

    def test_words_empty_transcript(self) -> None:
        """An empty transcript yields an empty word list."""
        t = Transcript(segments=[])
        assert t.words == []

    def test_from_fixture_json(self, sample_transcript_json: dict) -> None:
        """Deserialize the sample_transcript.json fixture."""
        transcript = Transcript.model_validate(sample_transcript_json)
        assert len(transcript.segments) >= 3
        assert len(transcript.words) >= 40


# -- EDL properties -----------------------------------------------------------


class TestEDLProperties:
    """EDL .keep_entries, .cut_entries, .kept_duration."""

    def test_keep_entries_only_keeps(self, sample_edl: EDL) -> None:
        """keep_entries returns only KEEP entries."""
        for entry in sample_edl.keep_entries:
            assert entry.type == EDLEntryType.KEEP

    def test_cut_entries_only_cuts(self, sample_edl: EDL) -> None:
        """cut_entries returns only CUT entries."""
        for entry in sample_edl.cut_entries:
            assert entry.type == EDLEntryType.CUT

    def test_partition_covers_all_entries(self, sample_edl: EDL) -> None:
        """keep + cut entries == all entries."""
        assert (
            len(sample_edl.keep_entries) + len(sample_edl.cut_entries)
            == len(sample_edl.entries)
        )

    def test_kept_duration_positive(self, sample_edl: EDL) -> None:
        """The kept duration must be positive when there are keep entries."""
        assert sample_edl.kept_duration > 0.0

    def test_kept_duration_less_than_source(self, sample_edl: EDL) -> None:
        """Kept duration must not exceed source duration."""
        assert sample_edl.kept_duration <= sample_edl.source_duration + 1e-6, (
            f"Kept duration {sample_edl.kept_duration} exceeds "
            f"source duration {sample_edl.source_duration}"
        )

    def test_entry_duration_property(self) -> None:
        """EDLEntry.duration computed correctly."""
        entry = EDLEntry(type=EDLEntryType.KEEP, start=2.0, end=5.5)
        assert entry.duration == pytest.approx(3.5)

    def test_from_fixture_json(self, sample_edl_json: dict) -> None:
        """Deserialize the sample_edl.json fixture."""
        edl = EDL.model_validate(sample_edl_json)
        assert len(edl.entries) > 0
        assert edl.source_duration > 0.0
        # Verify alternating pattern in fixture
        assert edl.entries[0].type == EDLEntryType.CUT
        assert edl.entries[1].type == EDLEntryType.KEEP


# -- ClipSelection ranking ---------------------------------------------------


class TestClipSelectionRanking:
    """ClipSelection .ranked returns candidates sorted by hook_score descending."""

    def test_ranked_ordering(self) -> None:
        scores = [0.3, 0.9, 0.6, 0.1, 0.75]
        candidates = [
            ClipCandidate(
                start=float(i * 10),
                end=float(i * 10 + 8),
                title=f"Clip {i}",
                hook_score=s,
            )
            for i, s in enumerate(scores)
        ]
        selection = ClipSelection(candidates=candidates)
        ranked = selection.ranked

        for i in range(len(ranked) - 1):
            assert ranked[i].hook_score >= ranked[i + 1].hook_score, (
                f"Rank violation at position {i}: "
                f"{ranked[i].hook_score} < {ranked[i + 1].hook_score}"
            )

    def test_ranked_first_is_best(self) -> None:
        """The first ranked clip has the highest hook_score."""
        candidates = [
            ClipCandidate(start=0, end=10, title="Low", hook_score=0.2),
            ClipCandidate(start=10, end=20, title="High", hook_score=0.95),
            ClipCandidate(start=20, end=30, title="Mid", hook_score=0.5),
        ]
        selection = ClipSelection(candidates=candidates)
        assert selection.ranked[0].hook_score == 0.95
        assert selection.ranked[0].title == "High"

    def test_ranked_empty(self) -> None:
        """Ranking an empty selection returns an empty list."""
        selection = ClipSelection(candidates=[])
        assert selection.ranked == []


# -- Job ----------------------------------------------------------------------


class TestJob:
    """Job model basics."""

    def test_job_dir_contains_id(self) -> None:
        """job_dir must end with the job ID."""
        job = Job()
        assert job.job_dir.name == job.id
        assert ".reels-pipeline" in str(job.job_dir)

    def test_job_dir_path(self) -> None:
        """job_dir follows ~/.reels-pipeline/jobs/<id>."""
        job = Job(id="abc123")
        expected = Path.home() / ".reels-pipeline" / "jobs" / "abc123"
        assert job.job_dir == expected

    def test_default_status_pending(self) -> None:
        """A new job starts in PENDING status."""
        job = Job()
        assert job.status == JobStatus.PENDING

    def test_job_id_auto_generated(self) -> None:
        """Each Job gets a unique auto-generated ID."""
        jobs = [Job() for _ in range(5)]
        ids = {j.id for j in jobs}
        assert len(ids) == 5, "Job IDs should be unique"

    def test_job_id_is_12_chars(self) -> None:
        """Auto-generated Job ID is 12 hex characters."""
        job = Job()
        assert len(job.id) == 12
        assert all(c in "0123456789abcdef" for c in job.id)


# -- Validation ---------------------------------------------------------------


class TestModelValidation:
    """Pydantic validation constraints."""

    def test_hook_score_upper_bound(self) -> None:
        """hook_score > 1.0 must raise a validation error."""
        with pytest.raises(ValidationError):
            ClipCandidate(start=0, end=10, title="Bad", hook_score=1.5)

    def test_hook_score_lower_bound(self) -> None:
        """hook_score < 0.0 must raise a validation error."""
        with pytest.raises(ValidationError):
            ClipCandidate(start=0, end=10, title="Bad", hook_score=-0.1)

    @pytest.mark.parametrize("score", [0.0, 0.5, 1.0])
    def test_hook_score_valid_range(self, score: float) -> None:
        """Boundary and midpoint values are accepted."""
        clip = ClipCandidate(start=0, end=10, title="OK", hook_score=score)
        assert clip.hook_score == score

    def test_word_default_confidence(self) -> None:
        """Word confidence defaults to 1.0."""
        w = Word(text="hello", start=0.0, end=0.5)
        assert w.confidence == 1.0

    def test_clip_candidate_duration(self) -> None:
        """ClipCandidate.duration computed property."""
        c = ClipCandidate(start=5.0, end=15.0, title="test", hook_score=0.5)
        assert c.duration == pytest.approx(10.0)
