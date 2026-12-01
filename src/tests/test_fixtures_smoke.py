"""Smoke tests for synthetic HR document fixtures and image variant helpers."""

from __future__ import annotations

from io import BytesIO

import cv2
import numpy as np
from PIL import Image, ImageOps

from tests.conftest import (
    make_bank_statement_img,
    make_blurry_img,
    make_glare_img,
    make_mc_img,
    make_mykad_img,
    make_passport_img,
    make_receipt_img,
    make_rotated_exif_jpeg_bytes,
    make_tilted_doc_img,
    rgb_to_png_bytes,
)


def test_synthetic_document_generators_return_valid_rgb_arrays(
    mykad_rgb: np.ndarray,
    passport_rgb: np.ndarray,
    receipt_rgb: np.ndarray,
    mc_rgb: np.ndarray,
    bank_statement_rgb: np.ndarray,
) -> None:
    """All synthetic document generators produce valid (H, W, 3) uint8 RGB images."""
    for arr in (
        mykad_rgb,
        passport_rgb,
        receipt_rgb,
        mc_rgb,
        bank_statement_rgb,
        make_mykad_img(),
        make_passport_img(),
        make_receipt_img(),
        make_mc_img(),
        make_bank_statement_img(),
    ):
        assert isinstance(arr, np.ndarray)
        assert arr.ndim == 3
        assert arr.shape[0] > 0 and arr.shape[1] > 0 and arr.shape[2] == 3
        assert arr.dtype == np.uint8

    # Distinct visual/color cues preserved
    assert float(mykad_rgb[:, :, 2].mean()) > float(mykad_rgb[:, :, 0].mean())
    header_h = int(passport_rgb.shape[0] * 0.22)
    assert float(passport_rgb[:header_h, :, 0].mean()) > float(passport_rgb[:header_h, :, 2].mean())
    assert float(receipt_rgb.mean()) > 200.0


def test_image_variant_helpers_produce_valid_outputs(mykad_rgb: np.ndarray) -> None:
    """Image distortion and encoding helpers return valid outputs with expected properties."""
    # Blur decreases Laplacian sharpness variance
    blurry = make_blurry_img(mykad_rgb, ksize=15)
    assert blurry.shape == mykad_rgb.shape
    assert blurry.dtype == np.uint8
    orig_var = cv2.Laplacian(cv2.cvtColor(mykad_rgb, cv2.COLOR_RGB2GRAY), cv2.CV_64F).var()
    blur_var = cv2.Laplacian(cv2.cvtColor(blurry, cv2.COLOR_RGB2GRAY), cv2.CV_64F).var()
    assert blur_var < orig_var

    # Glare increases mean brightness and reaches bright peak
    glared = make_glare_img(mykad_rgb, intensity=0.85)
    assert glared.shape == mykad_rgb.shape
    assert glared.dtype == np.uint8
    assert float(glared.mean()) > float(mykad_rgb.mean())
    assert int(glared.max()) >= 245

    # Tilted image adds dark canvas padding and keeps valid 3-channel uint8 RGB
    tilted = make_tilted_doc_img(mykad_rgb, angle_deg=8.0)
    assert tilted.ndim == 3 and tilted.shape[2] == 3
    assert tilted.dtype == np.uint8
    assert tilted.shape[0] > mykad_rgb.shape[0]
    assert tilted.shape[1] > mykad_rgb.shape[1]

    # PNG round-trip
    png_bytes = rgb_to_png_bytes(mykad_rgb)
    assert png_bytes.startswith(b"\x89PNG")
    with Image.open(BytesIO(png_bytes)) as decoded_png:
        assert decoded_png.mode == "RGB"
        assert decoded_png.size == (mykad_rgb.shape[1], mykad_rgb.shape[0])

    # EXIF-rotated JPEG bytes
    jpeg_bytes = make_rotated_exif_jpeg_bytes(mykad_rgb, orientation=6)
    assert jpeg_bytes.startswith(b"\xff\xd8")
    with Image.open(BytesIO(jpeg_bytes)) as exif_img:
        assert exif_img.getexif().get(274) == 6
        transposed = ImageOps.exif_transpose(exif_img)
        assert transposed.size == (mykad_rgb.shape[1], mykad_rgb.shape[0])
