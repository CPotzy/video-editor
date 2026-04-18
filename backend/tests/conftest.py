"""Shared fixtures for the reels-pipeline test suite."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from reels_pipeline.config import Settings
from reels_pipeline.models import (
    EDL,
    EDLEntry,
    EDLEntryType,
    FaceDetection,
    SourceInfo,
    Transcript,
    TranscriptSegment,
    Word,
)
from reels_pipeline.pipeline.edl import build_edl

FIXTURES_DIR = Path(__file__).parent / "fixtures"


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------


@pytest.fixture()
def settings() -> Settings:
    """Settings with test-friendly defaults (no API key, CPU whisper, etc.)."""
    return Settings(
        jobs_dir=Path("/tmp/reels-pipeline-test/jobs"),
        whisper_model="tiny",
        whisper_device="cpu",
        whisper_compute_type="int8",
        anthropic_api_key=None,
        min_silence_duration=0.5,
        silence_padding=0.05,
        min_keep_duration=0.15,
        caption_words_per_group=5,
        output_width=1080,
        output_height=1920,
        ema_alpha=0.15,
    )


# ---------------------------------------------------------------------------
# Words & Transcript
# ---------------------------------------------------------------------------


@pytest.fixture()
def sample_words() -> list[Word]:
    """~30 seconds of realistic words with speech, gaps, and fillers."""
    return [
        # 0.0 - 0.5s: leading silence
        Word(text="So", start=0.5, end=0.72, confidence=0.95),
        Word(text="today", start=0.74, end=1.1, confidence=0.98),
        Word(text="we're", start=1.12, end=1.35, confidence=0.97),
        Word(text="going", start=1.37, end=1.62, confidence=0.96),
        Word(text="to", start=1.64, end=1.78, confidence=0.97),
        Word(text="talk", start=1.8, end=2.1, confidence=0.99),
        Word(text="about", start=2.12, end=2.45, confidence=0.98),
        # --- filler "um" + silence gap ---
        Word(text="um", start=2.8, end=3.1, confidence=0.72),
        # --- 0.4s gap (below 0.5 threshold) ---
        Word(text="building", start=3.5, end=3.95, confidence=0.97),
        Word(text="a", start=3.97, end=4.05, confidence=0.96),
        Word(text="video", start=4.08, end=4.45, confidence=0.99),
        Word(text="editing", start=4.47, end=4.85, confidence=0.98),
        Word(text="pipeline", start=4.87, end=5.35, confidence=0.95),
        # --- silence gap 0.45s ---
        Word(text="and", start=5.8, end=5.95, confidence=0.97),
        # --- filler "uh" ---
        Word(text="uh", start=6.0, end=6.3, confidence=0.65),
        # --- 0.4s gap ---
        Word(text="how", start=6.7, end=6.9, confidence=0.98),
        Word(text="it", start=6.92, end=7.02, confidence=0.97),
        Word(text="actually", start=7.05, end=7.55, confidence=0.96),
        Word(text="works", start=7.57, end=7.9, confidence=0.99),
        Word(text="in", start=7.92, end=8.02, confidence=0.97),
        Word(text="practice", start=8.05, end=8.55, confidence=0.98),
        # --- 1.65s silence gap (above threshold) ---
        Word(text="The", start=10.2, end=10.38, confidence=0.97),
        Word(text="first", start=10.4, end=10.72, confidence=0.98),
        Word(text="step", start=10.74, end=11.05, confidence=0.99),
        Word(text="is", start=11.07, end=11.2, confidence=0.96),
        # --- filler bigram "you know" ---
        Word(text="you", start=11.5, end=11.65, confidence=0.88),
        Word(text="know", start=11.67, end=11.9, confidence=0.85),
        # --- gap ---
        Word(text="transcribing", start=12.3, end=12.95, confidence=0.94),
        Word(text="the", start=12.97, end=13.1, confidence=0.97),
        Word(text="audio", start=13.12, end=13.55, confidence=0.98),
    ]


@pytest.fixture()
def sample_transcript(sample_words: list[Word]) -> Transcript:
    """Transcript with 2 segments (~30 seconds of speech with gaps and fillers)."""
    seg1_words = sample_words[:21]  # "So" through "practice"
    seg2_words = sample_words[21:]  # "The" through "audio"

    seg1 = TranscriptSegment(
        start=seg1_words[0].start,
        end=seg1_words[-1].end,
        text=" ".join(w.text for w in seg1_words),
        words=seg1_words,
    )
    seg2 = TranscriptSegment(
        start=seg2_words[0].start,
        end=seg2_words[-1].end,
        text=" ".join(w.text for w in seg2_words),
        words=seg2_words,
    )

    return Transcript(language="en", segments=[seg1, seg2])


# ---------------------------------------------------------------------------
# Source
# ---------------------------------------------------------------------------


@pytest.fixture()
def sample_source_info() -> SourceInfo:
    """A 1920x1080 30fps video, 60 seconds long."""
    return SourceInfo(
        path=Path("/tmp/test_video.mp4"),
        width=1920,
        height=1080,
        fps=30.0,
        duration=60.0,
        codec="h264",
        audio_codec="aac",
        audio_sample_rate=44100,
    )


# ---------------------------------------------------------------------------
# EDL
# ---------------------------------------------------------------------------


@pytest.fixture()
def sample_edl(sample_transcript: Transcript) -> EDL:
    """EDL built from sample_transcript via build_edl (60s source)."""
    return build_edl(
        sample_transcript,
        source_duration=60.0,
        min_silence_duration=0.5,
        silence_padding=0.05,
        min_keep_duration=0.15,
        filler_words=["um", "uh", "uhm", "like", "you know", "basically", "actually"],
    )


# ---------------------------------------------------------------------------
# Face detections
# ---------------------------------------------------------------------------


@pytest.fixture()
def sample_faces() -> list[FaceDetection]:
    """Face detections at various timestamps across a 60s video."""
    return [
        # Face centred at ~40% from left
        FaceDetection(timestamp=0.0, x_center=0.40, y_center=0.35, width=0.12, height=0.18),
        FaceDetection(timestamp=0.5, x_center=0.41, y_center=0.35, width=0.12, height=0.18),
        FaceDetection(timestamp=1.0, x_center=0.42, y_center=0.36, width=0.12, height=0.18),
        FaceDetection(timestamp=1.5, x_center=0.43, y_center=0.36, width=0.12, height=0.18),
        # Face moves to the right side
        FaceDetection(timestamp=2.0, x_center=0.60, y_center=0.35, width=0.12, height=0.18),
        FaceDetection(timestamp=2.5, x_center=0.62, y_center=0.35, width=0.12, height=0.18),
        FaceDetection(timestamp=3.0, x_center=0.63, y_center=0.36, width=0.12, height=0.18),
        # Face near the far left edge
        FaceDetection(timestamp=5.0, x_center=0.08, y_center=0.34, width=0.12, height=0.18),
        # Face near the far right edge
        FaceDetection(timestamp=8.0, x_center=0.92, y_center=0.35, width=0.12, height=0.18),
    ]


# ---------------------------------------------------------------------------
# Temporary output directory
# ---------------------------------------------------------------------------


@pytest.fixture()
def tmp_output_dir(tmp_path: Path) -> Path:
    """Temporary directory for test outputs."""
    out = tmp_path / "output"
    out.mkdir()
    return out


# ---------------------------------------------------------------------------
# JSON fixture loaders
# ---------------------------------------------------------------------------


@pytest.fixture()
def sample_transcript_json() -> dict:
    """Load the transcript fixture from JSON."""
    with open(FIXTURES_DIR / "sample_transcript.json") as f:
        return json.load(f)


@pytest.fixture()
def sample_edl_json() -> dict:
    """Load the EDL fixture from JSON."""
    with open(FIXTURES_DIR / "sample_edl.json") as f:
        return json.load(f)
