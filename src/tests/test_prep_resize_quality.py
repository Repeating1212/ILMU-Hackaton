"""Tests for ResizeNormalizePreprocessor and QualityCheckPreprocessor."""

from __future__ import annotations

import numpy as np

from app.core.interfaces import PipelineContext
from app.preprocessors.quality import QualityCheckPreprocessor
from app.preprocessors.resize import ResizeNormalizePreprocessor
from tests.conftest import make_blurry_img, make_glare_img


def test_resize_normalize_downscales_upscales_and_preserves_within_bounds(
    mykad_rgb: np.ndarray,
) -> None:
    """resize_normalize preserves aspect ratio on downscale/upscale and skips in-bounds images."""
    prep = ResizeNormalizePreprocessor(max_side=1600, min_side=0)

    # Oversized 2400x1200 -> 1600x800
    oversized = np.zeros((1200, 2400, 3), dtype=np.uint8)
    ctx_large = PipelineContext(
        filename="large.png",
        original_rgb=oversized.copy(),
        current_rgb=oversized.copy(),
    )
    out_large = prep.process(ctx_large)
    assert out_large.current_rgb.shape == (800, 1600, 3)
    assert out_large.metadata["resized"] is True
    assert out_large.metadata["width"] == 1600
    assert out_large.metadata["height"] == 800
    assert np.array_equal(out_large.original_rgb, oversized)

    # In-bounds 640x400 -> unchanged
    ctx_ok = PipelineContext(
        filename="ok.png",
        original_rgb=mykad_rgb.copy(),
        current_rgb=mykad_rgb.copy(),
    )
    out_ok = prep.process(ctx_ok)
    assert out_ok.current_rgb.shape == mykad_rgb.shape
    assert out_ok.metadata["resized"] is False
    assert out_ok.metadata["resize_scale"] == 1.0

    # Upscale tiny 100x50 when min_side=200 -> 400x200
    upscale_prep = ResizeNormalizePreprocessor(max_side=1600, min_side=200)
    tiny = np.full((50, 100, 3), 128, dtype=np.uint8)
    ctx_tiny = PipelineContext(
        filename="tiny.png",
        original_rgb=tiny.copy(),
        current_rgb=tiny.copy(),
    )
    out_tiny = upscale_prep.process(ctx_tiny)
    assert out_tiny.current_rgb.shape == (200, 400, 3)
    assert out_tiny.metadata["resized"] is True
    assert out_tiny.metadata["resize_scale"] == 4.0


def test_quality_check_measures_blur_darkness_glare_without_modifying_pixels(
    mykad_rgb: np.ndarray,
) -> None:
    """quality_check detects blur, darkness, and glare without mutating current_rgb."""
    prep = QualityCheckPreprocessor(
        blur_threshold=80.0,
        dark_threshold=55.0,
        glare_pixel_threshold=240,
        glare_ratio_threshold=0.04,
    )

    sharp_ctx = PipelineContext(
        filename="sharp.png",
        original_rgb=mykad_rgb.copy(),
        current_rgb=mykad_rgb.copy(),
    )
    sharp_out = prep.process(sharp_ctx)
    assert np.array_equal(sharp_out.current_rgb, mykad_rgb)
    assert np.array_equal(sharp_out.original_rgb, mykad_rgb)
    assert sharp_out.metadata["is_blurry"] is False
    assert sharp_out.metadata["is_dark"] is False
    assert sharp_out.needs_review is False

    # Blurry image
    blurry = make_blurry_img(mykad_rgb, ksize=15)
    blur_ctx = PipelineContext(
        filename="blurry.png",
        original_rgb=blurry.copy(),
        current_rgb=blurry.copy(),
    )
    blur_out = prep.process(blur_ctx)
    assert blur_out.metadata["blur_score"] < sharp_out.metadata["blur_score"]
    assert blur_out.metadata["is_blurry"] is True
    assert "blurry" in blur_out.metadata["quality_flags"]

    # Dark image
    dark = np.full((200, 300, 3), 20, dtype=np.uint8)
    dark_ctx = PipelineContext(
        filename="dark.png",
        original_rgb=dark.copy(),
        current_rgb=dark.copy(),
    )
    dark_out = prep.process(dark_ctx)
    assert dark_out.metadata["brightness"] < 55.0
    assert dark_out.metadata["is_dark"] is True
    assert "too_dark" in dark_out.metadata["quality_flags"]

    # Glare image
    glared = make_glare_img(mykad_rgb, intensity=0.95)
    glare_ctx = PipelineContext(
        filename="glare.png",
        original_rgb=glared.copy(),
        current_rgb=glared.copy(),
    )
    glare_out = prep.process(glare_ctx)
    assert glare_out.metadata["is_overexposed"] is True
    assert "high_glare" in glare_out.metadata["quality_flags"]

    # Optional flag_needs_review=True propagates to ctx.needs_review
    strict_prep = QualityCheckPreprocessor(blur_threshold=1e6, flag_needs_review=True)
    flagged = strict_prep.process(
        PipelineContext(
            filename="strict.png",
            original_rgb=mykad_rgb.copy(),
            current_rgb=mykad_rgb.copy(),
        )
    )
    assert flagged.needs_review is True
