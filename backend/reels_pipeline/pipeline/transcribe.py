"""Transcription via faster-whisper."""

from __future__ import annotations

import logging

from reels_pipeline.config import Settings
from reels_pipeline.models import SourceInfo, Transcript, TranscriptSegment, Word

logger = logging.getLogger(__name__)


def transcribe(source: SourceInfo, settings: Settings) -> Transcript:
    """Transcribe *source* using faster-whisper and return a :class:`Transcript`.

    Uses ``settings.whisper_model``, ``settings.whisper_device``, and
    ``settings.whisper_compute_type`` to configure the Whisper model.
    Word-level timestamps are enabled for downstream EDL construction
    and caption generation.

    Parameters
    ----------
    source:
        Source video metadata (must include a valid ``path``).
    settings:
        Pipeline settings controlling model selection and compute options.

    Returns
    -------
    Transcript
        A complete transcript with word-level timing.  Returns an empty
        transcript if the audio contains no detectable speech.
    """
    from faster_whisper import WhisperModel  # defer heavy import

    logger.info(
        "Loading whisper model=%s device=%s compute_type=%s",
        settings.whisper_model,
        settings.whisper_device,
        settings.whisper_compute_type,
    )

    model = WhisperModel(
        settings.whisper_model,
        device=settings.whisper_device,
        compute_type=settings.whisper_compute_type,
    )

    logger.info("Transcribing %s ...", source.path.name)

    segments_iter, info = model.transcribe(
        str(source.path),
        beam_size=5,
        word_timestamps=True,
        vad_filter=True,
    )

    language = info.language or "en"
    segments: list[TranscriptSegment] = []

    for seg in segments_iter:
        words: list[Word] = []
        if seg.words:
            for w in seg.words:
                words.append(
                    Word(
                        text=w.word.strip(),
                        start=round(w.start, 3),
                        end=round(w.end, 3),
                        confidence=round(w.probability, 4),
                    )
                )

        segments.append(
            TranscriptSegment(
                start=round(seg.start, 3),
                end=round(seg.end, 3),
                text=seg.text.strip(),
                words=words,
            )
        )

    transcript = Transcript(language=language, segments=segments)

    total_words = len(transcript.words)
    logger.info(
        "Transcription complete: lang=%s, %d segments, %d words, %.1fs of speech",
        language,
        len(segments),
        total_words,
        transcript.duration,
    )

    return transcript
