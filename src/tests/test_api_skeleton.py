"""API skeleton integration tests using FastAPI TestClient."""

from __future__ import annotations

import json

import numpy as np
from fastapi.testclient import TestClient

from app.main import create_app
from tests.conftest import rgb_to_png_bytes


def test_health_and_pipeline_components_endpoints() -> None:
    """Health and pipeline inspection endpoints return expected Step 1 metadata."""
    client = TestClient(create_app())

    health_resp = client.get("/api/health")
    assert health_resp.status_code == 200
    health_data = health_resp.json()
    assert health_data["status"] == "ok"
    assert health_data["mode"] == "local_offline"
    assert health_data["offline_verified"] is True
    assert health_data["loaded_classifier"] == "hybrid_ensemble"
    assert health_data["available_tags_count"] >= 5

    comp_resp = client.get("/api/pipeline/components")
    assert comp_resp.status_code == 200
    comp_data = comp_resp.json()
    assert "passthrough" in comp_data["available_preprocessors"]
    assert "stub_classifier" in comp_data["available_classifiers"]
    assert "hybrid_ensemble" in comp_data["available_classifiers"]
    assert "tag_selector" in comp_data["available_postprocessors"]
    assert "confidence_gate" in comp_data["available_postprocessors"]
    assert comp_data["classifier"]["name"] == "hybrid_ensemble"


def test_classify_endpoint_success_cors_and_debug_thumbnail(mykad_rgb: np.ndarray) -> None:
    """POST /api/classify returns valid ClassifyResponse, CORS headers, and optional debug thumbnails."""
    client = TestClient(create_app())
    png_bytes = rgb_to_png_bytes(mykad_rgb)

    resp = client.post(
        "/api/classify",
        files={"file": ("mykad.png", png_bytes, "image/png")},
        headers={"Origin": "http://localhost:3000"},
    )
    assert resp.status_code == 200
    assert resp.headers.get("access-control-allow-origin") == "http://localhost:3000"

    body = resp.json()
    for required_key in (
        "image_id",
        "filename",
        "primary_tag",
        "final_tags",
        "needs_review",
        "predictions",
        "metadata",
        "traces",
    ):
        assert required_key in body

    assert body["filename"] == "mykad.png"
    assert body["primary_tag"] == "IC_MyKad"
    assert body["final_tags"] == ["IC_MyKad"]
    assert body["needs_review"] is False
    assert all(trace["debug_image_b64"] is None for trace in body["traces"])

    # Debug mode returns base64 JPEG thumbnail on preprocessor trace
    debug_resp = client.post(
        "/api/classify?debug=true",
        files={"file": ("mykad.png", png_bytes, "image/png")},
    )
    assert debug_resp.status_code == 200
    debug_body = debug_resp.json()
    prep_traces = [t for t in debug_body["traces"] if t["stage"] == "preprocessor"]
    assert len(prep_traces) >= 1
    assert prep_traces[0]["debug_image_b64"].startswith("data:image/jpeg;base64,")


def test_classify_endpoint_error_envelopes(mykad_rgb: np.ndarray) -> None:
    """Invalid image bytes and malformed/unknown overrides return HTTP 400 ApiErrorEnvelope."""
    client = TestClient(create_app())

    bad_img_resp = client.post(
        "/api/classify",
        files={"file": ("broken.png", b"not-an-image", "image/png")},
    )
    assert bad_img_resp.status_code == 400
    assert bad_img_resp.json()["error"]["code"] == "INVALID_IMAGE"

    png_bytes = rgb_to_png_bytes(mykad_rgb)
    unknown_prep_resp = client.post(
        "/api/classify",
        files={"file": ("mykad.png", png_bytes, "image/png")},
        data={
            "pipeline_override": json.dumps(
                {"preprocessors": [{"name": "nonexistent_prep", "enabled": True}]}
            )
        },
    )
    assert unknown_prep_resp.status_code == 400
    assert unknown_prep_resp.json()["error"]["code"] == "UNKNOWN_PREPROCESSOR"

    bad_json_resp = client.post(
        "/api/classify",
        files={"file": ("mykad.png", png_bytes, "image/png")},
        data={"pipeline_override": "{not-valid-json"},
    )
    assert bad_json_resp.status_code == 400
    assert bad_json_resp.json()["error"]["code"] == "INVALID_PIPELINE_OVERRIDE"
