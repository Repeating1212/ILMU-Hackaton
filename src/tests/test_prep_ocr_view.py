"""Tests for OcrBinarizePreprocessor multi-view isolation and binary outputs."""

from __future__ import annotations

import numpy as np

from app.core.interfaces import PipelineContext
from app.preprocessors.ocr_view import OcrBinarizePreprocessor


def test_ocr_binarize_creates_binary_view_without_modifying_color_views(
    receipt_rgb: np.ndarray,
) -> None:
    """ocr_binarize populates 2D {0, 255} views['ocr'] and never mutates current_rgb/original_rgb."""
    before_current = receipt_rgb.copy()
    before_original = receipt_rgb.copy()

    for method in ("adaptive_gaussian", "adaptive_mean", "otsu"):
        prep = OcrBinarizePreprocessor(method=method)
        ctx = PipelineContext(
            filename=f"receipt_{method}.png",
            original_rgb=before_original.copy(),
            current_rgb=before_current.copy(),
        )
        out = prep.process(ctx)

        assert out.metadata["ocr_view_created"] is True
        assert out.metadata["ocr_binarize_method"] == method
        assert "ocr" in out.views

        ocr_view = out.views["ocr"]
        assert ocr_view.ndim == 2
        assert ocr_view.shape == receipt_rgb.shape[:2]
        assert ocr_view.dtype == np.uint8
        assert set(np.unique(ocr_view).tolist()).issubset({0, 255})

        # Multi-view isolation invariant
        assert np.array_equal(out.current_rgb, before_current)
        assert np.array_equal(out.original_rgb, before_original)


def test_ocr_binarize_handles_tiny_images_and_invalid_method_safely() -> None:
    """Tiny images and unknown method names degrade safely without crashing."""
    tiny = np.full((2, 2, 3), 120, dtype=np.uint8)
    tiny_out = OcrBinarizePreprocessor().process(
        PipelineContext(filename="tiny.png", original_rgb=tiny.copy(), current_rgb=tiny.copy())
    )
    assert tiny_out.metadata["ocr_view_created"] is False

    small = np.full((12, 12, 3), 200, dtype=np.uint8)
    small[:6, :, :] = 30
    fallback_out = OcrBinarizePreprocessor(method="invalid_algo").process(
        PipelineContext(filename="small.png", original_rgb=small.copy(), current_rgb=small.copy())
    )
    assert fallback_out.metadata["ocr_view_created"] is True
    assert fallback_out.metadata["ocr_binarize_method"] == "adaptive_gaussian"
