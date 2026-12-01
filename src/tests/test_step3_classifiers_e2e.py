"""End-to-end tests for Step 3 offline classifiers (RapidOCR + OpenCLIP + Hybrid Ensemble)."""

from __future__ import annotations

import numpy as np
import pytest
from fastapi.testclient import TestClient

import app.classifiers  # noqa: F401
import app.postprocessors  # noqa: F401
import app.preprocessors  # noqa: F401
from app.core.config_loader import load_pipeline_config, load_tags_config
from app.core.orchestrator import PipelineOrchestrator
from app.main import create_app
from tests.conftest import rgb_to_png_bytes


@pytest.mark.slow
def test_full_step3_offline_hybrid_pipeline_classifies_all_five_hr_documents(
    mykad_rgb: np.ndarray,
    passport_rgb: np.ndarray,
    receipt_rgb: np.ndarray,
    mc_rgb: np.ndarray,
    bank_statement_rgb: np.ndarray,
) -> None:
    """9-step OpenCV pipeline + real offline hybrid_ensemble classifies all 5 HR doc types."""
    orchestrator = PipelineOrchestrator(load_pipeline_config(), load_tags_config())

    cases = [
        ("mykad.png", mykad_rgb, "IC_MyKad"),
        ("passport.png", passport_rgb, "Passport"),
        ("receipt.png", receipt_rgb, "Receipt"),
        ("mc.png", mc_rgb, "Medical_Certificate"),
        ("bank.png", bank_statement_rgb, "Bank_Statement"),
    ]

    for filename, img, expected_tag in cases:
        ctx = orchestrator.run(filename, img, debug=False)
        assert ctx.metadata["ocr_available"] is True
        assert ctx.metadata["clip_available"] is True
        assert len(ctx.metadata["ocr_text"].strip()) > 10
        assert ctx.primary_tag == expected_tag
        assert ctx.predictions[0].confidence > 0.5
        assert len(ctx.predictions[0].reasons) >= 2
        # PDPA invariant: raw NRIC string must never leak into reasons
        assert "990101-14-5555" not in " ".join(ctx.predictions[0].reasons)


@pytest.mark.slow
def test_pipeline_override_switches_between_registered_classifiers(
    receipt_rgb: np.ndarray,
    mykad_rgb: np.ndarray,
) -> None:
    """Per-request pipeline_override dynamically swaps Stage 2 classifiers cleanly."""
    orchestrator = PipelineOrchestrator(load_pipeline_config(), load_tags_config())

    ocr_ctx = orchestrator.run(
        "receipt.png",
        receipt_rgb,
        pipeline_override={"classifier": {"name": "ocr_keyword", "params": {}}},
    )
    assert ocr_ctx.primary_tag == "Receipt"
    assert ocr_ctx.predictions[0].source == "ocr_keyword"

    clip_ctx = orchestrator.run(
        "mykad.png",
        mykad_rgb,
        pipeline_override={
            "classifier": {
                "name": "clip_zeroshot",
                "params": {
                    "model_name": "ViT-B-32",
                    "pretrained": "laion2b_s34b_b79k",
                    "local_files_only": True,
                },
            }
        },
    )
    assert clip_ctx.metadata["clip_available"] is True
    assert clip_ctx.predictions[0].source == "clip_zeroshot"

    stub_ctx = orchestrator.run(
        "mykad.png",
        mykad_rgb,
        pipeline_override={"classifier": {"name": "stub_classifier", "params": {}}},
    )
    assert stub_ctx.primary_tag == "IC_MyKad"
    assert stub_ctx.predictions[0].source == "stub_classifier"


@pytest.mark.slow
def test_api_step3_components_and_hybrid_classify_e2e(
    mykad_rgb: np.ndarray,
    receipt_rgb: np.ndarray,
) -> None:
    """FastAPI exposes all 5 classifiers and /api/classify uses hybrid_ensemble end-to-end."""
    client = TestClient(create_app())

    comp_resp = client.get("/api/pipeline/components")
    assert comp_resp.status_code == 200
    comp_data = comp_resp.json()
    assert comp_data["classifier"]["name"] == "hybrid_ensemble"
    assert {
        "stub_classifier",
        "ocr_keyword",
        "clip_zeroshot",
        "hybrid_ensemble",
        "ollama_vlm",
    }.issubset(set(comp_data["available_classifiers"]))

    for fname, img, expected_tag in (
        ("mykad.png", mykad_rgb, "IC_MyKad"),
        ("receipt.png", receipt_rgb, "Receipt"),
    ):
        resp = client.post(
            "/api/classify",
            files={"file": (fname, rgb_to_png_bytes(img), "image/png")},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["primary_tag"] == expected_tag
        assert body["metadata"]["ocr_available"] is True
        assert body["metadata"]["clip_available"] is True
        assert body["predictions"][0]["source"] == "hybrid_ensemble"
