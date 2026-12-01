"""Tests for the self-contained 100% synthetic demo sample catalog."""

from __future__ import annotations

import cv2
import pytest

from app.core.demo_samples import DemoModeError, get_demo_sample, list_demo_samples
from app.core.image_io import decode_image_with_metadata


def test_demo_samples_catalog_decodes_and_covers_all_hr_types() -> None:
    """All 6 synthetic demo samples decode cleanly with expected EXIF, blur, and thumbnails."""
    samples = list_demo_samples()
    assert len(samples) == 6

    expected_tags = {s.expected_tag for s in samples}
    assert {
        "IC_MyKad",
        "Passport",
        "Receipt",
        "Medical_Certificate",
        "Bank_Statement",
    }.issubset(expected_tags)

    for sample in samples:
        assert sample.preview_thumbnail_b64.startswith("data:image/jpeg;base64,")
        arr, meta = decode_image_with_metadata(sample.raw_bytes)
        assert arr.ndim == 3 and arr.shape[2] == 3

        if sample.sample_id == "sample_passport_rotated":
            assert meta["exif_orientation"] == 6
        if sample.sample_id == "sample_blurry_review":
            assert sample.expected_needs_review is True
            blur_var = cv2.Laplacian(cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY), cv2.CV_64F).var()
            assert blur_var < 80.0


def test_get_demo_sample_raises_404_on_unknown_id() -> None:
    """Unknown demo sample ID raises DemoModeError with status_code 404."""
    with pytest.raises(DemoModeError) as exc_info:
        get_demo_sample("does_not_exist")
    assert exc_info.value.code == "DEMO_SAMPLE_NOT_FOUND"
    assert exc_info.value.status_code == 404
