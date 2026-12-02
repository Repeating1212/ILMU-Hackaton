"""FastAPI frontend static serving and full-stack demo UI workflow integration tests."""

from __future__ import annotations

import zipfile
from io import BytesIO

from fastapi.testclient import TestClient

from app.main import create_app


def test_root_serves_frontend_html_in_both_modes() -> None:
    """GET / serves self-hosted index.html cleanly in both local_offline and demo_sandbox."""
    for mode in ("local_offline", "demo_sandbox"):
        app = create_app(app_mode=mode)
        with TestClient(app) as client:
            resp = client.get("/")
            assert resp.status_code == 200
            assert resp.headers["content-type"].startswith("text/html")
            body = resp.text
            assert "/assets/styles.css" in body
            assert "/assets/js/main.js" in body


def test_static_assets_served_with_correct_content_types() -> None:
    """CSS and ES module scripts under /assets/* are served with proper MIME content types."""
    app = create_app(app_mode="local_offline")
    with TestClient(app) as client:
        css_resp = client.get("/assets/styles.css")
        assert css_resp.status_code == 200
        assert "text/css" in css_resp.headers["content-type"]

        for js_path in ("/assets/js/main.js", "/assets/js/api.js", "/assets/js/inspector.js"):
            js_resp = client.get(js_path)
            assert js_resp.status_code == 200
            assert "javascript" in js_resp.headers["content-type"].lower()


def test_frontend_does_not_shadow_api_or_docs() -> None:
    """API routes, Swagger docs, OpenAPI JSON, and API 404 JSON stay unshadowed."""
    app = create_app(app_mode="local_offline")
    with TestClient(app) as client:
        assert client.get("/api/health").status_code == 200
        assert client.get("/api/pipeline/components").status_code == 200
        assert client.get("/api/tags").status_code == 200
        assert client.get("/docs").status_code == 200
        assert client.get("/openapi.json").status_code == 200

        missing_api = client.get("/api/nonexistent-endpoint")
        assert missing_api.status_code == 404
        assert missing_api.headers["content-type"].startswith("application/json")


def test_end_to_end_demo_ui_workflow_with_debug_inspector_and_export() -> None:
    """Simulate the full Demo Sandbox UI lifecycle: health -> samples -> debug classify -> export -> purge."""
    app = create_app(app_mode="demo_sandbox")
    with TestClient(app) as client:
        health = client.get("/api/health").json()
        assert health["mode"] == "demo_sandbox"
        assert health["demo_samples_enabled"] is True

        samples = client.get("/api/demo/samples").json()
        assert samples["count"] == 6

        classify_resp = client.post("/api/demo/classify/sample_mykad_tilted?debug=true")
        assert classify_resp.status_code == 200
        classified = classify_resp.json()
        assert classified["primary_tag"] == "IC_MyKad"
        prep_traces = [t for t in classified["traces"] if t["stage"] == "preprocessor"]
        assert len(prep_traces) >= 1
        assert all(
            t["debug_image_b64"] and t["debug_image_b64"].startswith("data:image/jpeg;base64,")
            for t in prep_traces
        )

        top_conf = classified["predictions"][0]["confidence"] if classified["predictions"] else 0.0
        export_resp = client.post(
            "/api/export",
            json={
                "format": "zip_folders",
                "items": [
                    {
                        "image_id": classified["image_id"],
                        "filename": classified["filename"],
                        "final_tag": classified["primary_tag"],
                        "predicted_tag": classified["primary_tag"],
                        "confidence": top_conf,
                        "needs_review": classified["needs_review"],
                        "manual_override": False,
                        "review_reasons": classified["metadata"].get("review_reasons", []),
                    }
                ],
                "separate_review_folder": True,
                "clear_after_export": True,
            },
        )
        assert export_resp.status_code == 200
        assert export_resp.headers["content-type"] == "application/zip"
        assert "attachment;" in export_resp.headers.get("content-disposition", "")

        with zipfile.ZipFile(BytesIO(export_resp.content)) as zf:
            names = zf.namelist()
            assert "summary.csv" in names
            assert any(name.endswith(classified["filename"]) for name in names)

        clear_resp = client.delete("/api/session/clear")
        assert clear_resp.status_code == 200
        assert clear_resp.json()["cleared_count"] == 0
