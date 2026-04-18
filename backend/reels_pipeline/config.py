"""Pipeline configuration via Pydantic Settings."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from pydantic import Field
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """Global pipeline settings, loaded from env / .env file."""

    model_config = {"env_prefix": "REELS_", "env_file": ".env"}

    # Paths
    jobs_dir: Path = Path.home() / ".reels-pipeline" / "jobs"
    ffmpeg_bin: str = "ffmpeg"
    ffprobe_bin: str = "ffprobe"

    # Transcription
    whisper_model: str = "base"
    whisper_device: str = "cpu"
    whisper_compute_type: str = "int8"

    # EDL
    min_silence_duration: float = 0.5  # seconds
    silence_padding: float = 0.05  # seconds added to keep boundaries
    min_keep_duration: float = 0.15  # merge tiny keep segments
    filler_words: list[str] = Field(
        default_factory=lambda: [
            "um", "uh", "uhm", "uhh", "er", "ah",
            "like", "you know", "i mean", "sort of", "kind of",
            "basically", "actually", "literally", "right",
        ]
    )

    # Clip selection
    anthropic_api_key: Optional[str] = None
    google_api_key: Optional[str] = None
    clip_provider: str = "google"  # "google" or "anthropic"
    clip_model: str = "gemini-2.5-flash"
    max_clip_duration: float = 90.0
    min_clip_duration: float = 15.0
    max_clips: int = 5

    # Face tracking
    face_sample_interval: float = 0.5  # seconds between samples

    # Reframe
    ema_alpha: float = 0.15  # smoothing factor for crop position
    output_width: int = 1080
    output_height: int = 1920

    # Captions
    caption_words_per_group: int = 5
    caption_font_size: int = 80
    caption_font: str = "Arial Bold"
    caption_highlight_color: str = "#FFD700"
    caption_text_color: str = "#FFFFFF"
    caption_stroke_color: str = "#000000"
    caption_stroke_width: int = 5
    caption_y_position: float = 0.75  # fraction from top

    # Export
    crf: int = 22
    audio_bitrate: str = "128k"
    output_fps: int = 30


settings = Settings()
