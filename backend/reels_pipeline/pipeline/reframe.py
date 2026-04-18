"""Crop keyframe computation for 9:16 reframing -- pure logic, unit-testable."""

from __future__ import annotations

import logging

from reels_pipeline.config import Settings, settings as default_settings
from reels_pipeline.models import (
    CropKeyframe,
    FaceDetection,
    ReframeResult,
    SourceInfo,
)
from reels_pipeline.utils.time import clamp

logger = logging.getLogger(__name__)


def compute_crop_dimensions(source_width: int, source_height: int) -> tuple[int, int]:
    """Compute crop width and height for a 9:16 output.

    Returns (crop_w, crop_h) where both are rounded to even numbers.
    If the source is narrower than the ideal crop, full width is used.
    """
    crop_w = int(source_height * 9 / 16)
    crop_h = source_height

    if crop_w > source_width:
        crop_w = source_width

    # Round to even for codec compatibility
    crop_w = crop_w // 2 * 2
    crop_h = crop_h // 2 * 2

    return crop_w, crop_h


def face_to_crop_x(
    face: FaceDetection, source_width: int, crop_w: int
) -> int:
    """Compute the crop X position centred on a face, clamped to frame bounds."""
    max_x = max(0, source_width - crop_w)
    ideal_x = face.x_center * source_width - crop_w / 2.0
    return int(clamp(ideal_x, 0.0, float(max_x)))


def smooth_keyframes(
    keyframes: list[CropKeyframe], alpha: float = 0.15
) -> list[CropKeyframe]:
    """Apply EMA smoothing to keyframe X positions.

    alpha=1.0 means no smoothing (follows raw positions exactly).
    Lower alpha = more smoothing.
    """
    if len(keyframes) <= 1:
        return list(keyframes)

    alpha = clamp(alpha, 0.01, 1.0)
    smoothed: list[CropKeyframe] = []
    ema_x = float(keyframes[0].x)

    # Determine max_x from first keyframe's dimensions
    # (all keyframes in a sequence share the same w)
    source_width_estimate = keyframes[0].x + keyframes[0].w
    # Find the actual max by looking at all keyframes
    for kf in keyframes:
        source_width_estimate = max(source_width_estimate, kf.x + kf.w)
    max_x = max(0, source_width_estimate - keyframes[0].w)

    for kf in keyframes:
        ema_x = alpha * kf.x + (1.0 - alpha) * ema_x
        clamped_x = int(clamp(round(ema_x), 0.0, float(max_x)))
        smoothed.append(
            CropKeyframe(
                timestamp=kf.timestamp,
                x=clamped_x,
                y=kf.y,
                w=kf.w,
                h=kf.h,
            )
        )

    return smoothed


def build_reframe(
    source_info: SourceInfo,
    faces: list[FaceDetection] | None = None,
    settings: Settings | None = None,
    output_width: int = 1080,
    output_height: int = 1920,
) -> ReframeResult:
    """Build a ReframeResult from face detections.

    Parameters
    ----------
    source_info:
        Source video metadata (width, height).
    faces:
        Chronologically ordered face detections. May be empty/None,
        in which case a single centre-crop keyframe is produced.
    settings:
        Pipeline settings (used for ema_alpha). Falls back to defaults.
    output_width, output_height:
        Desired output dimensions.
    """
    if faces is None:
        faces = []
    if settings is None:
        settings = default_settings

    src_w = source_info.width
    src_h = source_info.height

    crop_w, crop_h = compute_crop_dimensions(src_w, src_h)
    max_x = max(0, src_w - crop_w)

    # No faces -> single centred keyframe
    if not faces:
        centre_x = max_x // 2
        logger.info("No faces -- centre crop at x=%d (%dx%d)", centre_x, crop_w, crop_h)
        return ReframeResult(
            source_width=src_w,
            source_height=src_h,
            output_width=output_width,
            output_height=output_height,
            keyframes=[
                CropKeyframe(timestamp=0.0, x=centre_x, y=0, w=crop_w, h=crop_h)
            ],
        )

    # Build raw keyframes from face positions (sorted by time)
    sorted_faces = sorted(faces, key=lambda f: f.timestamp)
    raw_keyframes = [
        CropKeyframe(
            timestamp=f.timestamp,
            x=face_to_crop_x(f, src_w, crop_w),
            y=0,
            w=crop_w,
            h=crop_h,
        )
        for f in sorted_faces
    ]

    # EMA smoothing
    smoothed = smooth_keyframes(raw_keyframes, alpha=settings.ema_alpha)

    # Post-clamp after smoothing (EMA can drift slightly)
    for i, kf in enumerate(smoothed):
        if kf.x < 0 or kf.x > max_x:
            smoothed[i] = CropKeyframe(
                timestamp=kf.timestamp,
                x=int(clamp(float(kf.x), 0.0, float(max_x))),
                y=kf.y,
                w=kf.w,
                h=kf.h,
            )

    logger.info(
        "Reframe: %d keyframes, crop %dx%d, x range [%d, %d]",
        len(smoothed), crop_w, crop_h,
        min(kf.x for kf in smoothed),
        max(kf.x for kf in smoothed),
    )

    return ReframeResult(
        source_width=src_w,
        source_height=src_h,
        output_width=output_width,
        output_height=output_height,
        keyframes=smoothed,
    )


# Keep backward-compatible alias
compute_reframe = build_reframe
