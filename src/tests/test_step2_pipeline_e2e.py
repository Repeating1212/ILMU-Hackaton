"""End-to-end tests for the full 9-step Step 2 OpenCV preprocessor pipeline."""

from __future__ import annotations

import numpy as np
from fastapi.testclient import TestClient

import app.classifiers  # noqa: F401
import app.postprocessors  # noqa: F401
import app.preprocessors  # noqa: F401
from app.core.config_loader import load_pipeline_config, load_tags_config
from app.core.orchestrator import PipelineOrchestrator
from app.main import create_app
from tests.conftest import (
    make_blurry_img,
    make_glare_img,
    make_rotated_exif_jpeg_bytes,
    make_tilted_doc_img,
)


def test_full_step2_pipeline_preserves_multiview_and_classifies_all_synthetic_docs(
    mykad_rgb: np.ndarray,
    passport_rgb: np.ndarray,
    receipt_rgb: np.ndarray,
    mc_rgb: np.ndarray,
) -> None:
    """All 9 OpenCV preprocessors execute cleanly on all 4 synthetic HR document types."""
    orchestrator = PipelineOrchestrator(load_pipeline_config(), load_tags_config())

    cases = [
        ("mykad.png", mykad_rgb, "IC_MyKad"),
        ("passport.png", passport_rgb, "Passport"),
        ("receipt.png", receipt_rgb, "Receipt"),
        ("mc.png", mc_rgb, "Medical_Certificate"),
    ]

    for filename, img, expected_tag in cases:
        snapshot = img.copy()
        ctx = orchestrator.run(filename, img, debug=True)

        assert np.array_equal(ctx.original_rgb, snapshot)
        assert ctx.current_rgb.ndim == 3 and ctx.current_rgb.shape[2] == 3
        assert ctx.current_rgb.dtype == np.uint8

        assert "ocr" in ctx.views
        ocr_view = ctx.views["ocr"]
        assert ocr_view.ndim == 2
        assert ocr_view.shape == ctx.current_rgb.shape[:2]
        assert ocr_view.dtype == np.uint8
        assert set(np.unique(ocr_view).tolist()).issubset({0, 255})

        assert ctx.primary_tag == expected_tag
        assert len(ctx.traces) == 12  # 9 preprocessors + 1 classifier + 2 postprocessors
        prep_traces = [t for t in ctx.traces if t.stage == "preprocessor"]
        assert len(prep_traces) == 9
        assert all(
            t.debug_image_b64 is not None
            and t.debug_image_b64.startswith("data:image/jpeg;base64,")
            for t in prep_traces
        )


def test_full_step2_pipeline_handles_degraded_and_blank_images_safely(
    mykad_rgb: np.ndarray,
) -> None:
    """Degraded (tilted, glared, blurry) and blank images run cleanly without crashing."""
    orchestrator = PipelineOrchestrator(load_pipeline_config(), load_tags_config())

    tilted = make_tilted_doc_img(mykad_rgb, angle_deg=8.0)
    tilted_ctx = orchestrator.run("tilted_mykad.png", tilted, debug=False)
    assert tilted_ctx.metadata["doc_cropped"] is True
    assert tilted_ctx.primary_tag == "IC_MyKad"

    glared = make_glare_img(mykad_rgb, intensity=0.85)
    glared_ctx = orchestrator.run("glared_mykad.png", glared, debug=False)
    assert glared_ctx.metadata["glare_fix_applied"] is True
    assert glared_ctx.metadata["glare_pixels_after"] < glared_ctx.metadata["glare_pixels_before"]
    assert glared_ctx.primary_tag == "IC_MyKad"

    blurry = make_blurry_img(mykad_rgb, ksize=15)
    blurry_ctx = orchestrator.run("blurry_mykad.png", blurry, debug=False)
    assert blurry_ctx.metadata["is_blurry"] is True
    assert "blurry" in blurry_ctx.metadata["quality_flags"]

    blank = np.full((200, 300, 3), 240, dtype=np.uint8)
    blank_ctx = orchestrator.run("blank.png", blank, debug=False)
    assert blank_ctx.current_rgb.shape == blank.shape
    assert "ocr" in blank_ctx.views


def test_api_step2_components_and_exif_rotated_classify_e2e(mykad_rgb: np.ndarray) -> None:
    """FastAPI exposes all 10 preprocessors and classifies EXIF-rotated JPEG uploads end-to-end."""
    client = TestClient(create_app())

    comp_resp = client.get("/api/pipeline/components")
    assert comp_resp.status_code == 200
    avail_preps = set(comp_resp.json()["available_preprocessors"])
    assert {
        "passthrough",
        "exif_orient",
        "resize_normalize",
        "quality_check",
        "document_crop",
        "deskew",
        "denoise",
        "illumination_glare_fix",
        "clahe_contrast",
        "ocr_binarize",
    }.issubset(avail_preps)

    exif_jpeg = make_rotated_exif_jpeg_bytes(mykad_rgb, orientation=6)
    resp = client.post(
        "/api/classify?debug=true",
        files={"file": ("rotated_mykad.jpg", exif_jpeg, "image/jpeg")},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["metadata"]["exif_oriented"] is True
    assert body["metadata"]["width"] > body["metadata"]["height"]
    assert body["primary_tag"] == "IC_MyKad"

    prep_traces = [t for t in body["traces"] if t["stage"] == "preprocessor"]
    assert len(prep_traces) == 9
    assert all(
        t["debug_image_b64"] is not None
        and t["debug_image_b64"].startswith("data:image/jpeg;base64,")
        for t in prep_traces
    )
