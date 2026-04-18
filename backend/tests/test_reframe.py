"""Tests for reframe computation in reels_pipeline.pipeline.reframe."""

from __future__ import annotations

from pathlib import Path

import pytest

from reels_pipeline.config import Settings
from reels_pipeline.models import (
    CropKeyframe,
    FaceDetection,
    ReframeResult,
    SourceInfo,
)
from reels_pipeline.pipeline.reframe import compute_reframe


# ── Helpers ──────────────────────────────────────────────────────────────────


def _source_info(width: int = 1920, height: int = 1080) -> SourceInfo:
    return SourceInfo(
        path=Path("/tmp/test.mp4"),
        width=width,
        height=height,
        fps=30.0,
        duration=60.0,
        codec="h264",
    )


def _default_settings(**overrides) -> Settings:  # type: ignore[no-untyped-def]
    defaults = dict(
        output_width=1080,
        output_height=1920,
        ema_alpha=0.15,
    )
    defaults.update(overrides)
    return Settings(**defaults)


# ── Crop dimensions (tested via compute_reframe) ─────────────────────────────


class TestCropDimensions:
    """Verify the crop rectangle sizing embedded in compute_reframe."""

    def test_crop_dimensions_16_9(self) -> None:
        """1920x1080 source: crop_w = int(1080*9/16) rounded even, crop_h = 1080."""
        info = _source_info(1920, 1080)
        result = compute_reframe(info, faces=[], settings=_default_settings())
        kf = result.keyframes[0]
        # 1080 * 9/16 = 607.5 -> int = 607 -> //2*2 = 606
        expected_w = int(1080 * 9 / 16) // 2 * 2
        assert kf.w == expected_w, f"Expected crop_w={expected_w}, got {kf.w}"
        assert kf.h == 1080, f"Expected crop_h=1080, got {kf.h}"
        assert kf.w % 2 == 0, "crop_w must be even"

    def test_crop_dimensions_4_3(self) -> None:
        """1440x1080 (4:3) source also produces a 9:16-ish crop."""
        info = _source_info(1440, 1080)
        result = compute_reframe(info, faces=[], settings=_default_settings())
        kf = result.keyframes[0]
        expected_w = int(1080 * 9 / 16) // 2 * 2
        assert kf.w == expected_w

    def test_crop_dimensions_narrow_source(self) -> None:
        """A narrow source (e.g. 400x1080) uses the full width."""
        info = _source_info(400, 1080)
        result = compute_reframe(info, faces=[], settings=_default_settings())
        kf = result.keyframes[0]
        # 400 is narrower than 1080*9/16 = 607, so crop_w = 400
        assert kf.w == 400, f"Expected full width 400, got {kf.w}"

    def test_crop_dimensions_very_narrow(self) -> None:
        """A 9:16 source (540x960) uses full width."""
        info = _source_info(540, 960)
        result = compute_reframe(info, faces=[], settings=_default_settings())
        kf = result.keyframes[0]
        assert kf.w <= 540

    @pytest.mark.parametrize(
        "width,height",
        [(1920, 1080), (1280, 720), (3840, 2160), (640, 480)],
    )
    def test_crop_dimensions_always_even(self, width: int, height: int) -> None:
        """crop_w is always even."""
        info = _source_info(width, height)
        result = compute_reframe(info, faces=[], settings=_default_settings())
        kf = result.keyframes[0]
        assert kf.w % 2 == 0, f"crop_w={kf.w} is odd for {width}x{height}"

    @pytest.mark.parametrize(
        "width,height",
        [(1920, 1080), (1280, 720), (3840, 2160)],
    )
    def test_crop_fits_in_source(self, width: int, height: int) -> None:
        """Crop dimensions must not exceed source dimensions."""
        info = _source_info(width, height)
        result = compute_reframe(info, faces=[], settings=_default_settings())
        kf = result.keyframes[0]
        assert kf.w <= width, f"crop_w={kf.w} > source width={width}"
        assert kf.h <= height, f"crop_h={kf.h} > source height={height}"


# ── Face centre / edge / clamp tests via compute_reframe ─────────────────────


class TestFaceToCropX:
    """Verify crop X positioning for various face positions."""

    def test_face_center_crop(self) -> None:
        """A face at the centre produces a centred crop."""
        face = FaceDetection(
            timestamp=0.0, x_center=0.5, y_center=0.5, width=0.1, height=0.15
        )
        info = _source_info(1920, 1080)
        result = compute_reframe(info, faces=[face], settings=_default_settings())
        kf = result.keyframes[0]
        crop_w = kf.w
        # Expected: int(0.5 * 1920 - crop_w/2) clamped to [0, 1920-crop_w]
        expected = int(0.5 * 1920 - crop_w / 2.0)
        assert kf.x == expected, f"Expected x={expected}, got {kf.x}"

    def test_face_left_edge_clamped(self) -> None:
        """A face at the far left clamps the crop X to 0."""
        face = FaceDetection(
            timestamp=0.0, x_center=0.05, y_center=0.5, width=0.1, height=0.15
        )
        info = _source_info(1920, 1080)
        result = compute_reframe(info, faces=[face], settings=_default_settings())
        kf = result.keyframes[0]
        assert kf.x == 0, f"Expected x=0 (clamped), got {kf.x}"

    def test_face_right_edge_clamped(self) -> None:
        """A face at the far right clamps the crop X to max."""
        face = FaceDetection(
            timestamp=0.0, x_center=0.95, y_center=0.5, width=0.1, height=0.15
        )
        info = _source_info(1920, 1080)
        result = compute_reframe(info, faces=[face], settings=_default_settings())
        kf = result.keyframes[0]
        max_x = 1920 - kf.w
        assert kf.x == max_x, f"Expected x={max_x} (clamped), got {kf.x}"

    @pytest.mark.parametrize("x_center", [0.0, 0.1, 0.3, 0.5, 0.7, 0.9, 1.0])
    def test_crop_always_within_bounds(self, x_center: float) -> None:
        """Crop X is always in [0, source_width - crop_w]."""
        face = FaceDetection(
            timestamp=0.0, x_center=x_center, y_center=0.5, width=0.1, height=0.15
        )
        info = _source_info(1920, 1080)
        result = compute_reframe(info, faces=[face], settings=_default_settings())
        kf = result.keyframes[0]
        max_x = 1920 - kf.w
        assert 0 <= kf.x <= max_x, (
            f"x={kf.x} out of bounds [0, {max_x}] for x_center={x_center}"
        )


# ── EMA smoothing (tested via jittery face input) ────────────────────────────


class TestSmoothKeyframes:
    """Verify EMA smoothing behaviour through compute_reframe."""

    def test_ema_reduces_jitter(self) -> None:
        """EMA smoothing should reduce rapid oscillations in X position."""
        info = _source_info(1920, 1080)
        # Simulate jittery face tracking: alternating far-left / far-right
        faces = []
        for i in range(10):
            x_center = 0.2 if i % 2 == 0 else 0.8
            faces.append(
                FaceDetection(
                    timestamp=i * 0.5,
                    x_center=x_center,
                    y_center=0.5,
                    width=0.1,
                    height=0.15,
                )
            )

        # With EMA smoothing (alpha=0.15)
        result_smooth = compute_reframe(
            info, faces=faces, settings=_default_settings(ema_alpha=0.15)
        )
        # With no smoothing (alpha=1.0)
        result_raw = compute_reframe(
            info, faces=faces, settings=_default_settings(ema_alpha=1.0)
        )

        def total_variation(kfs: list[CropKeyframe]) -> float:
            return sum(abs(kfs[i + 1].x - kfs[i].x) for i in range(len(kfs) - 1))

        smooth_var = total_variation(result_smooth.keyframes)
        raw_var = total_variation(result_raw.keyframes)

        assert smooth_var < raw_var, (
            f"Smoothed variation ({smooth_var}) should be less than "
            f"raw variation ({raw_var})"
        )

    def test_ema_first_keyframe_unchanged(self) -> None:
        """The first keyframe's X is based on the first face (EMA starts there)."""
        info = _source_info(1920, 1080)
        face = FaceDetection(
            timestamp=0.0, x_center=0.4, y_center=0.5, width=0.1, height=0.15
        )
        faces = [
            face,
            FaceDetection(
                timestamp=0.5, x_center=0.8, y_center=0.5, width=0.1, height=0.15
            ),
        ]
        result = compute_reframe(info, faces=faces, settings=_default_settings())
        # First keyframe should be at the first face position
        crop_w = result.keyframes[0].w
        expected_x = int(0.4 * 1920 - crop_w / 2.0)
        expected_x = max(0, min(expected_x, 1920 - crop_w))
        assert result.keyframes[0].x == expected_x

    def test_ema_preserves_count(self) -> None:
        """Smoothing produces the same number of keyframes as faces."""
        info = _source_info(1920, 1080)
        faces = [
            FaceDetection(
                timestamp=i * 0.5, x_center=0.4 + i * 0.05,
                y_center=0.5, width=0.1, height=0.15,
            )
            for i in range(6)
        ]
        result = compute_reframe(info, faces=faces, settings=_default_settings())
        assert len(result.keyframes) == len(faces)

    def test_ema_preserves_timestamps(self) -> None:
        """Smoothing does not alter timestamps."""
        info = _source_info(1920, 1080)
        faces = [
            FaceDetection(
                timestamp=t, x_center=0.5, y_center=0.5, width=0.1, height=0.15
            )
            for t in [0.0, 0.5, 1.0, 1.5]
        ]
        result = compute_reframe(info, faces=faces, settings=_default_settings())
        for face, kf in zip(faces, result.keyframes):
            assert kf.timestamp == face.timestamp


# ── build_reframe (integration-level) ────────────────────────────────────────


class TestBuildReframe:
    """Integration tests for compute_reframe."""

    def test_no_faces_center_crop(self) -> None:
        """No face detections produces a single centre-crop keyframe."""
        info = _source_info()
        result = compute_reframe(info, faces=[], settings=_default_settings())

        assert len(result.keyframes) == 1, "Expected exactly 1 keyframe for no-face case"
        kf = result.keyframes[0]
        assert kf.timestamp == 0.0
        # Centre crop: x = max_x // 2
        crop_w = kf.w
        max_x = 1920 - crop_w
        expected_x = max_x // 2
        assert kf.x == expected_x, f"Expected centred x={expected_x}, got {kf.x}"
        assert kf.y == 0

    def test_single_face_static_crop(self) -> None:
        """A single face produces one keyframe centred on that face."""
        info = _source_info()
        faces = [
            FaceDetection(timestamp=0.0, x_center=0.4, y_center=0.35, width=0.1, height=0.15),
        ]
        result = compute_reframe(info, faces=faces, settings=_default_settings())

        assert len(result.keyframes) == 1

    def test_multiple_faces_produces_multiple_keyframes(
        self, sample_faces: list[FaceDetection], sample_source_info: SourceInfo, settings: Settings
    ) -> None:
        """Multiple faces produce multiple keyframes."""
        result = compute_reframe(sample_source_info, faces=sample_faces, settings=settings)
        assert len(result.keyframes) == len(sample_faces), (
            f"Expected {len(sample_faces)} keyframes, got {len(result.keyframes)}"
        )

    def test_output_dimensions_stored(self) -> None:
        """Output width/height are stored on the result."""
        info = _source_info()
        s = _default_settings(output_width=1080, output_height=1920)
        result = compute_reframe(info, faces=[], settings=s)
        assert result.output_width == 1080
        assert result.output_height == 1920

    def test_source_dimensions_stored(self) -> None:
        """Source width/height are stored on the result."""
        info = _source_info(width=1280, height=720)
        result = compute_reframe(info, faces=[], settings=_default_settings())
        assert result.source_width == 1280
        assert result.source_height == 720

    def test_keyframes_sorted_by_time(self, sample_faces: list[FaceDetection]) -> None:
        """Keyframes are sorted chronologically even if faces are not."""
        shuffled = list(reversed(sample_faces))
        info = _source_info()
        result = compute_reframe(info, faces=shuffled, settings=_default_settings())

        for i in range(len(result.keyframes) - 1):
            assert result.keyframes[i].timestamp <= result.keyframes[i + 1].timestamp, (
                f"Keyframe timestamps not sorted at index {i}"
            )

    def test_all_x_within_bounds(
        self, sample_faces: list[FaceDetection], sample_source_info: SourceInfo, settings: Settings
    ) -> None:
        """All keyframe X values are clamped within [0, source_width - crop_w]."""
        result = compute_reframe(sample_source_info, faces=sample_faces, settings=settings)
        crop_w = result.keyframes[0].w
        max_x = sample_source_info.width - crop_w

        for kf in result.keyframes:
            assert 0 <= kf.x <= max_x, (
                f"Keyframe at t={kf.timestamp} has x={kf.x} outside [0, {max_x}]"
            )
