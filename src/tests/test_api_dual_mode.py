"""Dual-mode API integration tests (local_offline guards + demo_sandbox 2-click workflow)."""

from __future__ import annotations

import json
import shutil
import zipfile
from io import BytesIO
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.core.config_loader import DEFAULT_TAGS_CONFIG_PATH
from app.main import create_app
from tests.conftest import rgb_to_png_bytes


def test_local_offline_blocks_demo_routes_and_enforces_size_limits(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mykad_rgb: np.ndarray,
) -> None:
    """local_offline returns 403 on all /api/demo/* routes and enforces upload/batch caps."""
    tmp_tags = tmp_path / "tags.yaml"
    shutil.copy2(DEFAULT_TAGS_CONFIG_PATH, tmp_tags)
    monkeypatch.setenv("MAX_UPLOAD_MB", "1")
    monkeypatch.setenv("MAX_BATCH_FILES", "2")

    client = TestClient(create_app(tags_cfg_path=tmp_tags, app_mode="local_offline"))

    health = client.get("/api/health").json()
    assert health["mode"] == "local_offline"
    assert health["offline_verified"] is True
    assert health["demo_samples_enabled"] is False
    assert health["persist_tag_changes"] is True
    assert health["max_upload_mb"] == 1
    assert health["max_batch_files"] == 2

    # All demo endpoints return 403 DEMO_MODE_DISABLED
    for method, url in (
        ("GET", "/api/demo/samples"),
        ("GET", "/api/demo/samples/sample_mykad_tilted/image"),
        ("POST", "/api/demo/classify/sample_mykad_tilted"),
        ("POST", "/api/demo/classify-all"),
    ):
        resp = client.request(method, url)
        assert resp.status_code == 403
        assert resp.json()["error"]["code"] == "DEMO_MODE_DISABLED"

    # Oversized upload (> 1 MB) rejected with 413 FILE_TOO_LARGE
    huge_payload = b"\x89PNG" + b"0" * (1024 * 1024 + 32)
    too_big = client.post(
        "/api/classify",
        files={"file": ("huge.png", huge_payload, "image/png")},
    )
    assert too_big.status_code == 413
    assert too_big.json()["error"]["code"] == "FILE_TOO_LARGE"

    # Batch exceeding max_batch_files=2 rejected with 400 BATCH_TOO_LARGE
    png_bytes = rgb_to_png_bytes(mykad_rgb)
    too_many = client.post(
        "/api/classify/batch",
        files=[
            ("files", ("1.png", png_bytes, "image/png")),
            ("files", ("2.png", png_bytes, "image/png")),
            ("files", ("3.png", png_bytes, "image/png")),
        ],
    )
    assert too_many.status_code == 400
    assert too_many.json()["error"]["code"] == "BATCH_TOO_LARGE"


def test_demo_sandbox_workflow_samples_ephemeral_tags_and_export(tmp_path: Path) -> None:
    """demo_sandbox serves synthetic samples, runs full AI pipeline, and keeps tag edits ephemeral."""
    tmp_tags = tmp_path / "tags.yaml"
    shutil.copy2(DEFAULT_TAGS_CONFIG_PATH, tmp_tags)
    original_yaml_text = tmp_tags.read_text(encoding="utf-8")

    client = TestClient(create_app(tags_cfg_path=tmp_tags, app_mode="demo_sandbox"))

    health = client.get("/api/health").json()
    assert health["mode"] == "demo_sandbox"
    assert health["offline_verified"] is False
    assert health["demo_samples_enabled"] is True
    assert health["persist_tag_changes"] is False

    list_resp = client.get("/api/demo/samples")
    assert list_resp.status_code == 200
    samples = list_resp.json()["samples"]
    assert len(samples) == 6
    assert all(s["preview_thumbnail_b64"].startswith("data:image/jpeg;base64,") for s in samples)

    img_resp = client.get("/api/demo/samples/sample_passport_rotated/image")
    assert img_resp.status_code == 200
    assert img_resp.headers["content-type"].startswith("image/jpeg")

    missing_resp = client.get("/api/demo/samples/nonexistent/image")
    assert missing_resp.status_code == 404
    assert missing_resp.json()["error"]["code"] == "DEMO_SAMPLE_NOT_FOUND"

    # Single demo classify with debug=true (stub override for fast EXIF trace check)
    stub_override = json.dumps({"classifier": {"name": "stub_classifier", "params": {}}})
    rot_resp = client.post(
        "/api/demo/classify/sample_passport_rotated?debug=true",
        data={"pipeline_override": stub_override},
    )
    assert rot_resp.status_code == 200
    rot_body = rot_resp.json()
    assert rot_body["metadata"]["exif_oriented"] is True
    assert rot_body["primary_tag"] == "Passport"
    prep_traces = [t for t in rot_body["traces"] if t["stage"] == "preprocessor"]
    assert len(prep_traces) == 9
    assert all(t["debug_image_b64"].startswith("data:image/jpeg;base64,") for t in prep_traces)

    # Real hybrid_ensemble check on tilted/glared MyKad and blurry Needs_Review sample
    real_mykad = client.post("/api/demo/classify/sample_mykad_tilted")
    assert real_mykad.status_code == 200
    assert real_mykad.json()["primary_tag"] == "IC_MyKad"

    real_blurry = client.post("/api/demo/classify/sample_blurry_review")
    assert real_blurry.status_code == 200
    assert real_blurry.json()["needs_review"] is True

    # One-click classify-all + ZIP export (2-click judge flow)
    all_resp = client.post(
        "/api/demo/classify-all",
        data={"pipeline_override": stub_override},
    )
    assert all_resp.status_code == 200
    all_body = all_resp.json()
    assert all_body["total"] == 6
    assert all_body["succeeded"] == 6
    assert all_body["needs_review_count"] >= 1

    export_items = [
        {
            "image_id": r["image_id"],
            "filename": r["filename"],
            "predicted_tag": r["primary_tag"],
            "final_tag": r["primary_tag"],
            "confidence": r["predictions"][0]["confidence"],
            "needs_review": r["needs_review"],
            "manual_override": False,
            "review_reasons": r["metadata"].get("review_reasons", []),
        }
        for r in all_body["results"]
    ]
    zip_resp = client.post(
        "/api/export",
        json={"format": "zip_folders", "items": export_items, "clear_after_export": True},
    )
    assert zip_resp.status_code == 200
    with zipfile.ZipFile(BytesIO(zip_resp.content), "r") as zf:
        assert "summary.csv" in zf.namelist()
        assert any(name.startswith("Needs_Review/") for name in zf.namelist())

    # Ephemeral tag edits in demo_sandbox do NOT overwrite server tags.yaml
    put_resp = client.put(
        "/api/tags/Demo_Ephemeral_Tag",
        json={"display_name": "Demo Ephemeral Tag", "keywords": ["DEMO"]},
    )
    assert put_resp.status_code == 200
    assert "Demo_Ephemeral_Tag" in client.get("/api/tags").json()["tags"]
    assert tmp_tags.read_text(encoding="utf-8") == original_yaml_text
