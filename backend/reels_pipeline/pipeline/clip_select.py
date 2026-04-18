"""Clip selection via LLM (Google Gemini or Anthropic Claude)."""

from __future__ import annotations

import json
import logging
from typing import Any

from reels_pipeline.config import Settings, settings
from reels_pipeline.models import (
    EDL,
    EDLEntryType,
    ClipCandidate,
    ClipSelection,
    Transcript,
)
from reels_pipeline.utils.time import clamp

logger = logging.getLogger(__name__)

# ── Prompt engineering ───────────────────────────────────────────────────────

SYSTEM_PROMPT = """\
You are an expert short-form video editor. Your job is to identify the best \
clips from a long-form video transcript that would work as standalone \
Instagram Reels or TikToks (15-90 seconds each).

A great Reel has:
- **Strong opening hook** -- the first 1-2 seconds must grab attention. \
  Look for surprising statements, bold claims, emotional moments, or \
  intriguing questions.
- **Self-contained narrative arc** -- the clip should make sense without \
  additional context. It needs a clear beginning, middle, and payoff.
- **Emotional peak** -- the best clips hit an emotional high point: humour, \
  insight, inspiration, controversy, or vulnerability.
- **Visual moment** -- favour segments where the speaker is animated, \
  demonstrating something, or where the energy shifts noticeably.

You will receive a timestamped transcript. Return your ranked clip selections \
as a JSON object with a "clips" array. Each clip needs start (seconds), \
end (seconds), title (short catchy string), hook_score (0-1), and reason."""

CLIP_TOOL_SCHEMA: dict[str, Any] = {
    "name": "submit_clips",
    "description": (
        "Submit the selected clip candidates, ranked by predicted engagement. "
        "Each clip must have valid start/end timestamps from the transcript."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "clips": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "start": {
                            "type": "number",
                            "description": "Start timestamp in seconds.",
                        },
                        "end": {
                            "type": "number",
                            "description": "End timestamp in seconds.",
                        },
                        "title": {
                            "type": "string",
                            "description": "Short, catchy title for the clip (max 60 chars).",
                        },
                        "hook_score": {
                            "type": "number",
                            "description": "Opening-hook strength from 0.0 (weak) to 1.0 (irresistible).",
                        },
                        "reason": {
                            "type": "string",
                            "description": "One-sentence explanation of why this clip would engage viewers.",
                        },
                    },
                    "required": ["start", "end", "title", "hook_score", "reason"],
                },
                "minItems": 1,
            },
        },
        "required": ["clips"],
    },
}


# ── Helpers ──────────────────────────────────────────────────────────────────


def _build_annotated_transcript(transcript: Transcript, edl: EDL) -> str:
    """Build a condensed, timestamp-annotated transcript for the LLM."""
    words = transcript.words
    if not words:
        return "(empty transcript)"

    word_idx = 0
    lines: list[str] = []

    for entry in edl.entries:
        if entry.type == EDLEntryType.CUT:
            lines.append(f"  [CUT {entry.start:.1f}-{entry.end:.1f}: {entry.reason or 'silence'}]")
            while word_idx < len(words) and words[word_idx].start < entry.end:
                word_idx += 1
            continue

        region_words: list[str] = []
        last_ts: float | None = None

        while word_idx < len(words) and words[word_idx].start < entry.end:
            w = words[word_idx]
            if last_ts is None or w.start - last_ts >= 5.0:
                region_words.append(f"[{w.start:.1f}s]")
                last_ts = w.start
            region_words.append(w.text)
            word_idx += 1

        if region_words:
            lines.append(f"  [{entry.start:.1f}-{entry.end:.1f}] " + " ".join(region_words))

    return "\n".join(lines)


def _snap_to_edl_boundary(t: float, edl: EDL) -> float:
    """Snap a timestamp to the nearest EDL keep-entry edge."""
    best = t
    best_dist = float("inf")

    for entry in edl.keep_entries:
        for edge in (entry.start, entry.end):
            dist = abs(t - edge)
            if dist < best_dist:
                best_dist = dist
                best = edge

    return best


def _snap_clip_boundaries(clip: dict[str, Any], edl: EDL) -> dict[str, Any]:
    """Snap clip start/end to the nearest keep-entry edges."""
    clip = dict(clip)
    clip["start"] = _snap_to_edl_boundary(clip["start"], edl)
    clip["end"] = _snap_to_edl_boundary(clip["end"], edl)
    if clip["start"] >= clip["end"]:
        clip["start"], clip["end"] = clip["end"], clip["start"]
    return clip


def _parse_tool_response(response: Any) -> list[dict[str, Any]]:
    """Extract clip data from a Claude tool_use response."""
    for block in response.content:
        if block.type == "tool_use" and block.name == "submit_clips":
            raw_input = block.input
            if isinstance(raw_input, str):
                raw_input = json.loads(raw_input)
            return raw_input.get("clips", [])
    return []


def _parse_gemini_response(text: str) -> list[dict[str, Any]]:
    """Extract clip data from Gemini's JSON text response."""
    # Strip markdown code fences if present
    cleaned = text.strip()
    if cleaned.startswith("```"):
        # Remove first and last lines (``` markers)
        lines = cleaned.split("\n")
        lines = lines[1:]  # remove opening ```json or ```
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        cleaned = "\n".join(lines)

    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError:
        logger.warning("Failed to parse Gemini response as JSON: %s", cleaned[:200])
        return []

    if isinstance(data, dict) and "clips" in data:
        return data["clips"]
    if isinstance(data, list):
        return data
    return []


# ── Provider-specific callers ────────────────────────────────────────────────


def _call_google(annotated: str, s: Settings) -> list[dict[str, Any]]:
    """Call Google Gemini for clip selection."""
    from google import genai
    from google.genai.types import GenerateContentConfig

    client = genai.Client(api_key=s.google_api_key)

    user_message = (
        f"Duration: {s.max_clip_duration:.0f}s max per clip\n"
        f"Select up to {s.max_clips} clips between "
        f"{s.min_clip_duration:.0f}-{s.max_clip_duration:.0f}s each.\n\n"
        f"Timestamped transcript:\n{annotated}\n\n"
        f"Return ONLY a JSON object with a \"clips\" array. Each clip must have: "
        f"start (number, seconds), end (number, seconds), title (string), "
        f"hook_score (number 0-1), reason (string).\n"
        f"Example: {{\"clips\": [{{\"start\": 5.0, \"end\": 30.0, \"title\": \"Big Moment\", "
        f"\"hook_score\": 0.9, \"reason\": \"Strong opener\"}}]}}"
    )

    logger.info("Calling Gemini (%s) for clip selection ...", s.clip_model)

    response = client.models.generate_content(
        model=s.clip_model,
        contents=SYSTEM_PROMPT + "\n\n" + user_message,
        config=GenerateContentConfig(
            response_mime_type="application/json",
            temperature=0.7,
        ),
    )

    return _parse_gemini_response(response.text)


def _call_anthropic(annotated: str, edl: EDL, s: Settings) -> list[dict[str, Any]]:
    """Call Anthropic Claude for clip selection."""
    import anthropic

    user_message = (
        f"Duration: {edl.source_duration:.1f}s\n"
        f"Kept duration after edits: {edl.kept_duration:.1f}s\n\n"
        f"Timestamped transcript:\n{annotated}\n\n"
        f"Select up to {s.max_clips} clips between "
        f"{s.min_clip_duration:.0f}-{s.max_clip_duration:.0f}s each. "
        f"Use the submit_clips tool to return your selections."
    )

    logger.info("Calling Claude (%s) for clip selection ...", s.clip_model)

    client = anthropic.Anthropic(api_key=s.anthropic_api_key)
    response = client.messages.create(
        model=s.clip_model,
        max_tokens=4096,
        system=SYSTEM_PROMPT,
        tools=[CLIP_TOOL_SCHEMA],
        tool_choice={"type": "tool", "name": "submit_clips"},
        messages=[{"role": "user", "content": user_message}],
    )

    return _parse_tool_response(response)


# ── Public API ───────────────────────────────────────────────────────────────


def select_clips(
    transcript: Transcript,
    edl: EDL,
    clip_settings: Settings | None = None,
) -> ClipSelection:
    """Use an LLM to select the best clip candidates from the transcript.

    Supports Google Gemini (default) and Anthropic Claude. Set
    ``clip_provider`` in settings to choose.
    """
    s = clip_settings or settings

    # Determine provider
    provider = s.clip_provider

    if provider == "google":
        if not s.google_api_key:
            raise RuntimeError(
                "Google API key is required for clip selection. "
                "Set REELS_GOOGLE_API_KEY in your environment."
            )
    elif provider == "anthropic":
        if not s.anthropic_api_key:
            raise RuntimeError(
                "Anthropic API key is required for clip selection. "
                "Set REELS_ANTHROPIC_API_KEY in your environment."
            )
    else:
        raise RuntimeError(f"Unknown clip provider: {provider!r}")

    annotated = _build_annotated_transcript(transcript, edl)

    if provider == "google":
        raw_clips = _call_google(annotated, s)
    else:
        raw_clips = _call_anthropic(annotated, edl, s)

    if not raw_clips:
        logger.warning("LLM returned no clips -- returning empty selection")
        return ClipSelection(candidates=[])

    # Post-process: snap to EDL boundaries, filter by duration
    candidates: list[ClipCandidate] = []
    for raw in raw_clips:
        snapped = _snap_clip_boundaries(raw, edl)

        start = clamp(snapped["start"], 0.0, edl.source_duration)
        end = clamp(snapped["end"], 0.0, edl.source_duration)
        duration = end - start

        if duration < s.min_clip_duration:
            logger.debug("Skipping clip '%s' -- too short (%.1fs)", raw.get("title", "?"), duration)
            continue
        if duration > s.max_clip_duration:
            logger.debug("Skipping clip '%s' -- too long (%.1fs)", raw.get("title", "?"), duration)
            continue

        candidates.append(
            ClipCandidate(
                start=round(start, 3),
                end=round(end, 3),
                title=str(raw.get("title", "Untitled"))[:60],
                hook_score=clamp(float(raw.get("hook_score", 0.5)), 0.0, 1.0),
                reason=str(raw.get("reason", "")),
            )
        )

    candidates.sort(key=lambda c: c.hook_score, reverse=True)
    candidates = candidates[: s.max_clips]

    selection = ClipSelection(candidates=candidates)
    logger.info("Clip selection: %d candidates (of %d raw)", len(candidates), len(raw_clips))

    return selection
