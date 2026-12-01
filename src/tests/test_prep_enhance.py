"""Tests for Denoise, IlluminationGlareFix, and ClaheContrast preprocessors."""

from __future__ import annotations

import numpy as np

from app.core.interfaces import PipelineContext
from app.preprocessors.contrast import ClaheContrastPreprocessor
from app.preprocessors.denoise import DenoisePreprocessor
from app.preprocessors.illumination import IlluminationGlareFixPreprocessor
from tests.conftest import make_glare_img


def test_denoise_reduces_noise_across_methods_with_fallback(mykad_rgb: np.ndarray) -> None:
    """denoise reduces pixel noise for bilateral, median, and nlmeans and falls back safely."""
    rng = np.random.default_rng(42)
    noise = rng.normal(0.0, 18.0, size=mykad_rgb.shape)
    noisy = np.clip(mykad_rgb.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    noisy_mse = float(np.mean((noisy.astype(np.float32) - mykad_rgb.astype(np.float32)) ** 2))

    for method in ("bilateral", "median", "nlmeans"):
        prep = DenoisePreprocessor(method=method)
        ctx = PipelineContext(
            filename=f"noisy_{method}.png",
            original_rgb=noisy.copy(),
            current_rgb=noisy.copy(),
        )
        out = prep.process(ctx)
        assert out.metadata["denoise_applied"] is True
        assert out.metadata["denoise_method"] == method
        assert out.current_rgb.shape == noisy.shape
        assert out.current_rgb.dtype == np.uint8
        assert np.array_equal(out.original_rgb, noisy)

        denoised_mse = float(
            np.mean((out.current_rgb.astype(np.float32) - mykad_rgb.astype(np.float32)) ** 2)
        )
        assert denoised_mse < noisy_mse

    # Unknown method falls back to bilateral
    fallback_out = DenoisePreprocessor(method="unknown_algo").process(
        PipelineContext(filename="fb.png", original_rgb=noisy.copy(), current_rgb=noisy.copy())
    )
    assert fallback_out.metadata["denoise_method"] == "bilateral"


def test_illumination_glare_fix_reduces_glare_and_preserves_colors_and_white_paper(
    mykad_rgb: np.ndarray,
    receipt_rgb: np.ndarray,
) -> None:
    """illumination_glare_fix reduces glare hotspots on cards without darkening white paper."""
    prep = IlluminationGlareFixPreprocessor()

    glared = make_glare_img(mykad_rgb, intensity=0.85)
    glare_ctx = PipelineContext(
        filename="glared_mykad.png",
        original_rgb=glared.copy(),
        current_rgb=glared.copy(),
    )
    glare_out = prep.process(glare_ctx)
    assert glare_out.metadata["glare_fix_applied"] is True
    assert glare_out.metadata["glare_pixels_after"] < glare_out.metadata["glare_pixels_before"]
    # MyKad blue color cue preserved
    assert float(glare_out.current_rgb[:, :, 2].mean()) > float(glare_out.current_rgb[:, :, 0].mean()) + 15.0
    assert np.array_equal(glare_out.original_rgb, glared)

    # White receipt paper stays bright for downstream classifier cues
    receipt_ctx = PipelineContext(
        filename="receipt.png",
        original_rgb=receipt_rgb.copy(),
        current_rgb=receipt_rgb.copy(),
    )
    receipt_out = prep.process(receipt_ctx)
    assert float(receipt_out.current_rgb.mean()) > 215.0

    # Tiny image safe fallback
    tiny = np.full((8, 8, 3), 255, dtype=np.uint8)
    tiny_out = prep.process(
        PipelineContext(filename="tiny.png", original_rgb=tiny.copy(), current_rgb=tiny.copy())
    )
    assert tiny_out.metadata["glare_fix_applied"] is False


def test_clahe_contrast_boosts_low_contrast_and_preserves_color_cues(
    mykad_rgb: np.ndarray,
    passport_rgb: np.ndarray,
) -> None:
    """clahe_contrast increases contrast on washed-out inputs and preserves RGB color cues."""
    prep = ClaheContrastPreprocessor(clip_limit=2.0, tile_grid_size=8)

    # Washed-out low-contrast version of mykad
    low_contrast = np.clip(mykad_rgb.astype(np.float32) * 0.25 + 95.0, 0, 255).astype(np.uint8)
    lc_ctx = PipelineContext(
        filename="low_contrast.png",
        original_rgb=low_contrast.copy(),
        current_rgb=low_contrast.copy(),
    )
    lc_out = prep.process(lc_ctx)
    assert lc_out.metadata["clahe_applied"] is True
    assert float(lc_out.current_rgb.std()) > float(low_contrast.std())
    assert np.array_equal(lc_out.original_rgb, low_contrast)

    # Passport maroon top header cue preserved
    pass_out = prep.process(
        PipelineContext(
            filename="passport.png",
            original_rgb=passport_rgb.copy(),
            current_rgb=passport_rgb.copy(),
        )
    )
    top_h = int(pass_out.current_rgb.shape[0] * 0.22)
    assert float(pass_out.current_rgb[:top_h, :, 0].mean()) > float(
        pass_out.current_rgb[:top_h, :, 2].mean()
    ) + 30.0
