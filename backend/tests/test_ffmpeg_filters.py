"""Tests for FFmpeg filter string generation."""

from __future__ import annotations

import pytest

from reels_pipeline.models import CropKeyframe, ReframeResult
from reels_pipeline.ffmpeg.filters import (
    build_reframe_chain,
    crop_filter,
    scale_filter,
)


# ── scale_filter ──────────────────────────────────────────────────────────────


class TestScaleFilter:
    """Tests for scale_filter()."""

    def test_format(self) -> None:
        """scale_filter produces 'scale=W:H' format."""
        result = scale_filter(1080, 1920)
        assert result == "scale=1080:1920"

    @pytest.mark.parametrize(
        "width,height,expected",
        [
            (1080, 1920, "scale=1080:1920"),
            (720, 1280, "scale=720:1280"),
            (1920, 1080, "scale=1920:1080"),
        ],
    )
    def test_various_dimensions(self, width: int, height: int, expected: str) -> None:
        assert scale_filter(width, height) == expected


# ── crop_filter ───────────────────────────────────────────────────────────────


class TestCropFilter:
    """Tests for crop_filter()."""

    def test_single_keyframe_static(self) -> None:
        """One keyframe produces a static crop=W:H:X:Y expression."""
        reframe = ReframeResult(
            source_width=1920,
            source_height=1080,
            output_width=1080,
            output_height=1920,
            keyframes=[
                CropKeyframe(timestamp=0.0, x=657, y=0, w=606, h=1080),
            ],
        )
        result = crop_filter(reframe)
        assert result == "crop=606:1080:657:0", (
            f"Expected static crop expression, got: {result}"
        )

    def test_no_keyframes_center_crop(self) -> None:
        """No keyframes produces a centred crop using output aspect ratio."""
        reframe = ReframeResult(
            source_width=1920,
            source_height=1080,
            output_width=1080,
            output_height=1920,
            keyframes=[],
        )
        result = crop_filter(reframe)
        # Should be crop=W:H:X:Y where W/H has 9:16 aspect
        assert result.startswith("crop="), f"Expected crop=..., got: {result}"
        parts = result.replace("crop=", "").split(":")
        assert len(parts) == 4, f"Expected 4 crop parameters, got: {parts}"
        # The centred crop width should be ~607 for 1080 height at 9:16
        w = int(parts[0])
        h = int(parts[1])
        assert h == 1080, f"Expected crop height=1080, got {h}"
        assert 600 <= w <= 610, f"Expected crop width ~606, got {w}"

    def test_multiple_keyframes_piecewise(self) -> None:
        """Multiple keyframes produce a piecewise if(lt(...)) expression."""
        reframe = ReframeResult(
            source_width=1920,
            source_height=1080,
            output_width=1080,
            output_height=1920,
            keyframes=[
                CropKeyframe(timestamp=0.0, x=400, y=0, w=606, h=1080),
                CropKeyframe(timestamp=2.0, x=600, y=0, w=606, h=1080),
                CropKeyframe(timestamp=4.0, x=500, y=0, w=606, h=1080),
            ],
        )
        result = crop_filter(reframe)
        assert "if(lt(" in result, (
            f"Expected piecewise if(lt(...)) expression, got: {result}"
        )
        assert result.startswith("crop="), f"Expected crop=..., got: {result}"

    def test_two_keyframes_contains_threshold(self) -> None:
        """Two keyframes produce an expression referencing the second keyframe's timestamp."""
        reframe = ReframeResult(
            source_width=1920,
            source_height=1080,
            output_width=1080,
            output_height=1920,
            keyframes=[
                CropKeyframe(timestamp=0.0, x=300, y=0, w=606, h=1080),
                CropKeyframe(timestamp=3.0, x=700, y=0, w=606, h=1080),
            ],
        )
        result = crop_filter(reframe)
        # The expression should reference t and the threshold 3.0
        assert "t" in result, "Expression should reference time variable 't'"
        assert "3.0" in result, "Expression should contain the threshold timestamp 3.0"


# ── build_reframe_chain ──────────────────────────────────────────────────────


class TestBuildReframeChain:
    """Tests for build_reframe_chain()."""

    def test_combines_crop_and_scale(self) -> None:
        """Chain includes both crop and scale separated by comma."""
        reframe = ReframeResult(
            source_width=1920,
            source_height=1080,
            output_width=1080,
            output_height=1920,
            keyframes=[
                CropKeyframe(timestamp=0.0, x=657, y=0, w=606, h=1080),
            ],
        )
        result = build_reframe_chain(reframe)
        assert "crop=" in result, f"Expected crop in chain, got: {result}"
        assert "scale=" in result, f"Expected scale in chain, got: {result}"
        assert "," in result, f"Expected comma separator, got: {result}"
        # Scale should match output dimensions
        assert "scale=1080:1920" in result, (
            f"Expected scale=1080:1920, got: {result}"
        )

    def test_crop_before_scale(self) -> None:
        """Crop comes before scale in the filter chain."""
        reframe = ReframeResult(
            source_width=1920,
            source_height=1080,
            output_width=1080,
            output_height=1920,
            keyframes=[
                CropKeyframe(timestamp=0.0, x=657, y=0, w=606, h=1080),
            ],
        )
        result = build_reframe_chain(reframe)
        crop_pos = result.index("crop=")
        scale_pos = result.index("scale=")
        assert crop_pos < scale_pos, (
            f"crop should come before scale: {result}"
        )

    def test_chain_with_no_keyframes(self) -> None:
        """Chain works even without keyframes (uses centred fallback)."""
        reframe = ReframeResult(
            source_width=1920,
            source_height=1080,
            output_width=1080,
            output_height=1920,
            keyframes=[],
        )
        result = build_reframe_chain(reframe)
        assert "crop=" in result
        assert "scale=1080:1920" in result

    @pytest.mark.parametrize(
        "out_w,out_h",
        [(1080, 1920), (720, 1280), (540, 960)],
    )
    def test_chain_scale_matches_output(self, out_w: int, out_h: int) -> None:
        """Scale dimensions match the output width/height on the ReframeResult."""
        reframe = ReframeResult(
            source_width=1920,
            source_height=1080,
            output_width=out_w,
            output_height=out_h,
            keyframes=[
                CropKeyframe(timestamp=0.0, x=657, y=0, w=606, h=1080),
            ],
        )
        result = build_reframe_chain(reframe)
        expected_scale = f"scale={out_w}:{out_h}"
        assert expected_scale in result, (
            f"Expected '{expected_scale}' in chain, got: {result}"
        )
