"""Face detection via MediaPipe Tasks API for reframing guidance."""

from __future__ import annotations

import logging
import tempfile
from pathlib import Path
from typing import Optional

import cv2

from reels_pipeline.config import Settings
from reels_pipeline.models import FaceDetection, SourceInfo

logger = logging.getLogger(__name__)

# Cache the model path after first download
_model_path: Optional[str] = None


def _get_model_path() -> str:
    """Download the MediaPipe face detection model if needed."""
    global _model_path
    if _model_path is not None:
        return _model_path

    import urllib.request
    model_url = "https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/latest/blaze_face_short_range.tflite"
    model_dir = Path(tempfile.gettempdir()) / "mediapipe_models"
    model_dir.mkdir(exist_ok=True)
    model_file = model_dir / "blaze_face_short_range.tflite"

    if not model_file.exists():
        logger.info("Downloading MediaPipe face detection model...")
        urllib.request.urlretrieve(model_url, model_file)

    _model_path = str(model_file)
    return _model_path


def _detect_face_in_frame(frame) -> tuple[float, float, float, float] | None:
    """Run MediaPipe face detection on a single BGR frame.

    Returns (x_center, y_center, width, height) in normalised
    coordinates (0..1), or None if no face is found.
    """
    import mediapipe as mp
    from mediapipe.tasks.python import vision

    model_path = _get_model_path()

    base_options = mp.tasks.BaseOptions(model_asset_path=model_path)
    options = vision.FaceDetectorOptions(
        base_options=base_options,
        min_detection_confidence=0.5,
    )

    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)

    with vision.FaceDetector.create_from_options(options) as detector:
        result = detector.detect(mp_image)

    if not result.detections:
        return None

    # Use the detection with the highest confidence
    best = max(result.detections, key=lambda d: d.categories[0].score)
    bb = best.bounding_box

    # MediaPipe Tasks gives origin_x, origin_y, width, height in pixels
    h, w = frame.shape[:2]
    x_center = (bb.origin_x + bb.width / 2.0) / w
    y_center = (bb.origin_y + bb.height / 2.0) / h
    norm_w = bb.width / w
    norm_h = bb.height / h

    return (x_center, y_center, norm_w, norm_h)


def track_faces(
    source: SourceInfo,
    start: float,
    end: float,
    settings: Settings,
) -> list[FaceDetection]:
    """Detect faces in frames sampled between *start* and *end*.

    Samples frames every face_sample_interval seconds. Falls back to
    centre (0.5, 0.5) when no face is detected.
    """
    if end <= start:
        return []

    interval = settings.face_sample_interval
    if interval <= 0:
        interval = 0.5

    timestamps: list[float] = []
    t = start
    while t < end:
        timestamps.append(round(t, 3))
        t += interval
    if not timestamps or timestamps[-1] < end - 0.01:
        timestamps.append(round(min(t, end), 3))

    if not timestamps:
        return []

    detections: list[FaceDetection] = []

    cap = cv2.VideoCapture(str(source.path))
    if not cap.isOpened():
        logger.warning("Could not open video %s -- returning centre fallbacks", source.path)
        return [
            FaceDetection(timestamp=ts, x_center=0.5, y_center=0.5, width=0.2, height=0.3)
            for ts in timestamps
        ]

    try:
        for ts in timestamps:
            cap.set(cv2.CAP_PROP_POS_MSEC, ts * 1000.0)
            ret, frame = cap.read()

            result = None
            if ret and frame is not None:
                result = _detect_face_in_frame(frame)

            if result is not None:
                x_center, y_center, w, h = result
                detections.append(
                    FaceDetection(timestamp=ts, x_center=x_center, y_center=y_center, width=w, height=h)
                )
            else:
                detections.append(
                    FaceDetection(timestamp=ts, x_center=0.5, y_center=0.5, width=0.2, height=0.3)
                )
    finally:
        cap.release()

    fallbacks = sum(1 for d in detections if d.x_center == 0.5 and d.y_center == 0.5)
    logger.info(
        "Face tracking: %d detections from %.1f-%.1fs (%d with centre fallback)",
        len(detections), start, end, fallbacks,
    )

    return detections
