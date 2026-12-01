"""Tests for EXIF metadata extraction and ExifOrientPreprocessor."""

from __future__ import annotations

from io import BytesIO

import numpy as np
from PIL import Image, ImageOps

from app.core.image_io import decode_image_with_metadata
from app.core.interfaces import PipelineContext
from app.preprocessors.orientation import ExifOrientPreprocessor
from tests.conftest import make_rotated_exif_jpeg_bytes, rgb_to_png_bytes


def test_decode_image_with_metadata_extracts_exif_orientation(mykad_rgb: np.ndarray) -> None:
    """decode_image_with_metadata extracts EXIF orientation from JPEG and defaults PNG to 1."""
    for orientation in (3, 6, 8):
        jpeg_bytes = make_rotated_exif_jpeg_bytes(mykad_rgb, orientation=orientation)
        arr, meta = decode_image_with_metadata(jpeg_bytes)
        assert arr.ndim == 3 and arr.shape[2] == 3
        assert meta["exif_orientation"] == orientation

    png_arr, png_meta = decode_image_with_metadata(rgb_to_png_bytes(mykad_rgb))
    assert png_arr.shape == mykad_rgb.shape
    assert png_meta["exif_orientation"] == 1


def test_exif_orient_matches_pillow_for_all_orientations_and_is_idempotent(
    mykad_rgb: np.ndarray,
) -> None:
    """ExifOrientPreprocessor matches PIL.ImageOps.exif_transpose for orientations 1..8."""
    prep = ExifOrientPreprocessor()
    snapshot = mykad_rgb.copy()

    for orientation in range(1, 9):
        pil_src = Image.fromarray(mykad_rgb, mode="RGB")
        exif = pil_src.getexif()
        exif[274] = orientation
        buf = BytesIO()
        pil_src.save(buf, format="PNG", exif=exif)
        buf.seek(0)
        with Image.open(buf) as loaded:
            expected = np.asarray(ImageOps.exif_transpose(loaded), dtype=np.uint8)

        ctx = PipelineContext(
            filename=f"orient_{orientation}.png",
            original_rgb=mykad_rgb.copy(),
            current_rgb=mykad_rgb.copy(),
            metadata={"exif_orientation": orientation},
        )
        out_ctx = prep.process(ctx)
        assert np.array_equal(out_ctx.current_rgb, expected)
        assert np.array_equal(out_ctx.original_rgb, snapshot)
        assert out_ctx.metadata["exif_oriented"] is (orientation != 1)
        assert out_ctx.metadata["exif_orientation_applied"] is True
        assert out_ctx.metadata["width"] == expected.shape[1]
        assert out_ctx.metadata["height"] == expected.shape[0]

        # Idempotent on second pass
        after_first = out_ctx.current_rgb.copy()
        out_ctx = prep.process(out_ctx)
        assert np.array_equal(out_ctx.current_rgb, after_first)


def test_exif_orient_handles_invalid_orientation_safely(mykad_rgb: np.ndarray) -> None:
    """Missing or invalid EXIF orientation tags safely no-op without crashing."""
    prep = ExifOrientPreprocessor()
    for bad_val in (0, 99, None, "invalid"):
        ctx = PipelineContext(
            filename="bad_exif.png",
            original_rgb=mykad_rgb.copy(),
            current_rgb=mykad_rgb.copy(),
            metadata={"exif_orientation": bad_val} if bad_val is not None else {},
        )
        out = prep.process(ctx)
        assert np.array_equal(out.current_rgb, mykad_rgb)
        assert out.metadata["exif_oriented"] is False
