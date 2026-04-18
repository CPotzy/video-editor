"""Shared data models for the reels pipeline."""

from __future__ import annotations

import uuid
from enum import Enum
from pathlib import Path
from typing import Optional

from pydantic import BaseModel, Field


# ── Source info ──────────────────────────────────────────────────────────────

class SourceInfo(BaseModel):
    """Metadata extracted from the input video via ffprobe."""

    path: Path
    width: int
    height: int
    fps: float
    duration: float  # seconds
    codec: str
    audio_codec: Optional[str] = None
    audio_sample_rate: Optional[int] = None


# ── Transcript ───────────────────────────────────────────────────────────────

class Word(BaseModel):
    """A single word with timing information."""

    text: str
    start: float  # seconds
    end: float
    confidence: float = 1.0


class TranscriptSegment(BaseModel):
    """A contiguous segment of speech."""

    start: float
    end: float
    text: str
    words: list[Word] = Field(default_factory=list)


class Transcript(BaseModel):
    """Full transcript of the source video."""

    language: str = "en"
    segments: list[TranscriptSegment] = Field(default_factory=list)

    @property
    def words(self) -> list[Word]:
        return [w for seg in self.segments for w in seg.words]

    @property
    def duration(self) -> float:
        if not self.segments:
            return 0.0
        return self.segments[-1].end


# ── EDL (Edit Decision List) ────────────────────────────────────────────────

class EDLEntryType(str, Enum):
    KEEP = "keep"
    CUT = "cut"


class EDLEntry(BaseModel):
    """A single keep/cut region in the edit decision list."""

    type: EDLEntryType
    start: float
    end: float
    reason: Optional[str] = None  # e.g., "silence", "filler: um"

    @property
    def duration(self) -> float:
        return self.end - self.start


class EDL(BaseModel):
    """Edit Decision List — ordered sequence of keep/cut entries."""

    entries: list[EDLEntry] = Field(default_factory=list)
    source_duration: float = 0.0

    @property
    def keep_entries(self) -> list[EDLEntry]:
        return [e for e in self.entries if e.type == EDLEntryType.KEEP]

    @property
    def cut_entries(self) -> list[EDLEntry]:
        return [e for e in self.entries if e.type == EDLEntryType.CUT]

    @property
    def kept_duration(self) -> float:
        return sum(e.duration for e in self.keep_entries)


# ── Clip selection ───────────────────────────────────────────────────────────

class ClipCandidate(BaseModel):
    """A candidate clip identified by the LLM."""

    start: float
    end: float
    title: str
    hook_score: float = Field(ge=0.0, le=1.0)
    reason: str = ""

    @property
    def duration(self) -> float:
        return self.end - self.start


class ClipSelection(BaseModel):
    """LLM-ranked list of candidate clips."""

    candidates: list[ClipCandidate] = Field(default_factory=list)

    @property
    def ranked(self) -> list[ClipCandidate]:
        return sorted(self.candidates, key=lambda c: c.hook_score, reverse=True)


# ── Face tracking ────────────────────────────────────────────────────────────

class FaceDetection(BaseModel):
    """Face bounding box at a given timestamp."""

    timestamp: float
    x_center: float  # normalized 0..1
    y_center: float
    width: float  # normalized
    height: float


# ── Reframe ──────────────────────────────────────────────────────────────────

class CropKeyframe(BaseModel):
    """A crop position at a specific time."""

    timestamp: float
    x: int  # left edge in source pixels
    y: int  # top edge (usually 0)
    w: int  # crop width
    h: int  # crop height


class ReframeResult(BaseModel):
    """Reframe plan: sequence of crop keyframes for 9:16 output."""

    source_width: int
    source_height: int
    output_width: int = 1080
    output_height: int = 1920
    keyframes: list[CropKeyframe] = Field(default_factory=list)


# ── Captions ─────────────────────────────────────────────────────────────────

class CaptionWord(BaseModel):
    """A word in a caption group with its highlight timing."""

    text: str
    start: float
    end: float
    is_highlight: bool = False


class CaptionGroup(BaseModel):
    """A display group of words shown together on screen."""

    words: list[CaptionWord]
    start: float  # when group first appears
    end: float  # when group disappears

    @property
    def text(self) -> str:
        return " ".join(w.text for w in self.words)


class CaptionTrack(BaseModel):
    """Full caption track — ordered list of display groups."""

    groups: list[CaptionGroup] = Field(default_factory=list)
    frame_dir: Optional[Path] = None  # directory of rendered PNG frames


# ── Job state ────────────────────────────────────────────────────────────────

class JobStatus(str, Enum):
    PENDING = "pending"
    PROBING = "probing"
    TRANSCRIBING = "transcribing"
    BUILDING_EDL = "building_edl"
    SELECTING_CLIPS = "selecting_clips"
    PROCESSING_CLIPS = "processing_clips"
    DONE = "done"
    FAILED = "failed"


class ClipOutput(BaseModel):
    """A finished clip."""

    index: int
    title: str
    path: Path
    duration: float
    hook_score: float = 0.0


class Job(BaseModel):
    """Top-level pipeline job state."""

    id: str = Field(default_factory=lambda: uuid.uuid4().hex[:12])
    source_path: Optional[Path] = None
    status: JobStatus = JobStatus.PENDING
    progress: float = 0.0  # 0..1
    error: Optional[str] = None
    source_info: Optional[SourceInfo] = None
    transcript: Optional[Transcript] = None
    edl: Optional[EDL] = None
    clip_selection: Optional[ClipSelection] = None
    clips: list[ClipOutput] = Field(default_factory=list)

    @property
    def job_dir(self) -> Path:
        return Path.home() / ".reels-pipeline" / "jobs" / self.id
