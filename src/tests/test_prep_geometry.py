"""Tests for DocumentCropPreprocessor and DeskewPreprocessor."""

from __future__ import annotations

import numpy as np

from app.core.interfaces import PipelineContext
from app.preprocessors.crop import DocumentCropPreprocessor
from app.preprocessors.deskew import DeskewPreprocessor, estimate_skew_angle
from tests.conftest import make_tilted_doc_img


def test_document_crop_extracts_tilted_card_and_handles_safe_fallbacks(
    mykad_rgb: np.ndarray,
) -> None:
    """document_crop crops a tilted card on dark background and skips un-croppable inputs safely."""
    cropper = DocumentCropPreprocessor()

    tilted = make_tilted_doc_img(mykad_rgb, angle_deg=8.0)
    ctx = PipelineContext(
        filename="tilted_mykad.png",
        original_rgb=tilted.copy(),
        current_rgb=tilted.copy(),
    )
    out = cropper.process(ctx)
    assert out.metadata["doc_cropped"] is True
    assert out.metadata["doc_crop_reason"] == "cropped"
    assert out.current_rgb.shape[0] < tilted.shape[0]
    assert out.current_rgb.shape[1] < tilted.shape[1]
    assert abs(out.current_rgb.shape[1] - mykad_rgb.shape[1]) <= 30
    assert abs(out.current_rgb.shape[0] - mykad_rgb.shape[0]) <= 30
    assert float(out.current_rgb[:, :, 2].mean()) > float(out.current_rgb[:, :, 0].mean())
    assert np.array_equal(out.original_rgb, tilted)

    # Already tightly framed image -> skipped safely
    framed_ctx = PipelineContext(
        filename="framed.png",
        original_rgb=mykad_rgb.copy(),
        current_rgb=mykad_rgb.copy(),
    )
    framed_out = cropper.process(framed_ctx)
    assert framed_out.metadata["doc_cropped"] is False
    assert framed_out.current_rgb.shape == mykad_rgb.shape

    # Flat uniform image & tiny image -> never crash
    flat = np.full((240, 320, 3), 128, dtype=np.uint8)
    flat_out = cropper.process(
        PipelineContext(filename="flat.png", original_rgb=flat.copy(), current_rgb=flat.copy())
    )
    assert flat_out.metadata["doc_cropped"] is False

    tiny = np.full((20, 20, 3), 200, dtype=np.uint8)
    tiny_out = cropper.process(
        PipelineContext(filename="tiny.png", original_rgb=tiny.copy(), current_rgb=tiny.copy())
    )
    assert tiny_out.metadata["doc_cropped"] is False


def test_deskew_straightens_positive_and_negative_tilts_and_skips_upright(
    mykad_rgb: np.ndarray,
) -> None:
    """deskew reduces tilt for both +8 deg and -7 deg captures and skips upright/blank inputs."""
    deskewer = DeskewPreprocessor(min_angle=0.5, max_angle=20.0)

    for tilt_deg in (8.0, -7.0):
        tilted = make_tilted_doc_img(mykad_rgb, angle_deg=tilt_deg)
        before_angle = estimate_skew_angle(tilted, max_angle=20.0)
        assert before_angle is not None

        ctx = PipelineContext(
            filename=f"tilt_{tilt_deg}.png",
            original_rgb=tilted.copy(),
            current_rgb=tilted.copy(),
        )
        out = deskewer.process(ctx)
        assert out.metadata["deskew_applied"] is True
        assert abs(out.metadata["deskew_angle_deg"]) >= 4.0
        assert np.array_equal(out.original_rgb, tilted)

        after_angle = estimate_skew_angle(out.current_rgb, max_angle=20.0)
        assert after_angle is None or abs(after_angle) < 2.0

    # Upright image -> skipped
    upright_out = deskewer.process(
        PipelineContext(
            filename="upright.png",
            original_rgb=mykad_rgb.copy(),
            current_rgb=mykad_rgb.copy(),
        )
    )
    assert upright_out.metadata["deskew_applied"] is False

    # Uniform blank image -> safe no-op
    blank = np.full((200, 300, 3), 240, dtype=np.uint8)
    blank_out = deskewer.process(
        PipelineContext(filename="blank.png", original_rgb=blank.copy(), current_rgb=blank.copy())
    )
    assert blank_out.metadata["deskew_applied"] is False
