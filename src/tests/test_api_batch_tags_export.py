"""API integration tests for batch classification, dynamic tag CRUD, and zero-retention export."""

from __future__ import annotations

import csv
import json
import shutil
import zipfile
from io import BytesIO, StringIO
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from app.core.config_loader import DEFAULT_TAGS_CONFIG_PATH
from app.main import create_app
from tests.conftest import (
    make_blurry_img,
    make_rotated_exif_jpeg_bytes,
    rgb_to_png_bytes,
)


def _isolated_client(tmp_path: Path) -> tuple[TestClient, Path]:
    tmp_tags = tmp_path / "tags.yaml"
    shutil.copy2(DEFAULT_TAGS_CONFIG_PATH, tmp_tags)
    return TestClient(create_app(tags_cfg_path=tmp_tags)), tmp_tags


def test_batch_classify_isolates_invalid_files_and_flags_blurry_review(
    tmp_path: Path,
    mykad_rgb: np.ndarray,
    receipt_rgb: np.ndarray,
) -> None:
    """POST /api/classify/batch processes valid/blurry images and isolates bad files cleanly."""
    client, _ = _isolated_client(tmp_path)
    stub_override = json.dumps({"classifier": {"name": "stub_classifier", "params": {}}})

    blurry = make_blurry_img(mykad_rgb, ksize=19)
    files = [
        ("files", ("mykad.png", rgb_to_png_bytes(mykad_rgb), "image/png")),
        ("files", ("receipt.png", rgb_to_png_bytes(receipt_rgb), "image/png")),
        ("files", ("blurry_mykad.png", rgb_to_png_bytes(blurry), "image/png")),
        ("files", ("corrupt.png", b"not-an-image", "image/png")),
    ]
    resp = client.post(
        "/api/classify/batch",
        files=files,
        data={"pipeline_override": stub_override},
    )
    assert resp.status_code == 200
    body = resp.json()

    assert body["total"] == 4
    assert body["succeeded"] == 3
    assert body["failed"] == 1
    assert body["needs_review_count"] >= 1
    assert body["errors"][0]["filename"] == "corrupt.png"
    assert body["errors"][0]["code"] == "INVALID_IMAGE"

    blurry_res = next(r for r in body["results"] if r["filename"] == "blurry_mykad.png")
    assert blurry_res["needs_review"] is True
    assert "severe_blur" in blurry_res["metadata"]["review_reasons"]


def test_tags_crud_validation_persistence_and_last_tag_guard(tmp_path: Path) -> None:
    """GET/PUT/DELETE /api/tags validates inputs, persists YAML, and protects the last tag."""
    client, tmp_tags = _isolated_client(tmp_path)

    list_resp = client.get("/api/tags")
    assert list_resp.status_code == 200
    initial_tags = list_resp.json()["tags"]
    assert len(initial_tags) == 5

    # Upsert custom tag Offer_Letter
    put_resp = client.put(
        "/api/tags/Offer_Letter",
        json={
            "display_name": "Employment Offer Letter",
            "visual_prompts": ["a formal job offer letter"],
            "keywords": ["OFFER LETTER", "SALARY"],
            "regex_patterns": [r"\bOFFER\s+OF\s+EMPLOYMENT\b"],
        },
    )
    assert put_resp.status_code == 200
    assert put_resp.json()["created"] is True
    assert client.get("/api/health").json()["available_tags_count"] == 6
    assert "Offer_Letter" in tmp_tags.read_text(encoding="utf-8")

    # Invalid tag_id and invalid regex return HTTP 400 ApiErrorEnvelope
    bad_id = client.put(
        "/api/tags/bad tag!",
        json={"display_name": "Bad"},
    )
    assert bad_id.status_code == 400
    assert bad_id.json()["error"]["code"] == "INVALID_TAG_ID"

    bad_rx = client.put(
        "/api/tags/Bad_Regex",
        json={"display_name": "Bad Regex", "regex_patterns": ["[unclosed"]},
    )
    assert bad_rx.status_code == 400
    assert bad_rx.json()["error"]["code"] == "INVALID_REGEX_PATTERN"

    # Delete custom tag -> 200, second delete -> 404
    del_resp = client.delete("/api/tags/Offer_Letter")
    assert del_resp.status_code == 200
    assert del_resp.json()["remaining_count"] == 5

    missing_del = client.delete("/api/tags/Offer_Letter")
    assert missing_del.status_code == 404
    assert missing_del.json()["error"]["code"] == "TAG_NOT_FOUND"

    # Delete until 1 remains -> last tag deletion rejected with 400 CANNOT_DELETE_LAST_TAG
    remaining_ids = list(client.get("/api/tags").json()["tags"].keys())
    for tid in remaining_ids[:-1]:
        assert client.delete(f"/api/tags/{tid}").status_code == 200

    last_del = client.delete(f"/api/tags/{remaining_ids[-1]}")
    assert last_del.status_code == 400
    assert last_del.json()["error"]["code"] == "CANNOT_DELETE_LAST_TAG"


def test_export_formats_manual_overrides_and_zero_retention_cleanup(
    tmp_path: Path,
    mykad_rgb: np.ndarray,
    receipt_rgb: np.ndarray,
) -> None:
    """POST /api/export builds ZIP/CSV/EXIF-ZIP, honors overrides, and purges RAM bytes."""
    client, _ = _isolated_client(tmp_path)
    stub_override = json.dumps({"classifier": {"name": "stub_classifier", "params": {}}})

    blurry_receipt = make_blurry_img(receipt_rgb, ksize=19)
    batch_resp = client.post(
        "/api/classify/batch",
        files=[
            ("files", ("mykad.jpg", make_rotated_exif_jpeg_bytes(mykad_rgb, 1), "image/jpeg")),
            ("files", ("receipt.png", rgb_to_png_bytes(receipt_rgb), "image/png")),
            ("files", ("blurry_doc.png", rgb_to_png_bytes(blurry_receipt), "image/png")),
        ],
        data={"pipeline_override": stub_override},
    )
    assert batch_resp.status_code == 200
    results = batch_resp.json()["results"]

    # 1. CSV export (keeps stored bytes when clear_after_export=False)
    export_items = [
        {
            "image_id": results[0]["image_id"],
            "filename": results[0]["filename"],
            "predicted_tag": results[0]["primary_tag"],
            "final_tag": "Passport",
            "confidence": results[0]["predictions"][0]["confidence"],
            "needs_review": results[0]["needs_review"],
            "manual_override": True,  # HR manual override
            "review_reasons": [],
        },
        {
            "image_id": results[1]["image_id"],
            "filename": results[1]["filename"],
            "predicted_tag": results[1]["primary_tag"],
            "final_tag": results[1]["primary_tag"],
            "confidence": results[1]["predictions"][0]["confidence"],
            "needs_review": results[1]["needs_review"],
            "manual_override": False,
            "review_reasons": [],
        },
        {
            "image_id": results[2]["image_id"],
            "filename": results[2]["filename"],
            "predicted_tag": results[2]["primary_tag"],
            "final_tag": results[2]["primary_tag"],
            "confidence": results[2]["predictions"][0]["confidence"],
            "needs_review": True,
            "manual_override": False,
            "review_reasons": ["severe_blur"],
        },
    ]

    csv_resp = client.post(
        "/api/export",
        json={"format": "csv", "items": export_items, "clear_after_export": False},
    )
    assert csv_resp.status_code == 200
    csv_rows = list(csv.DictReader(StringIO(csv_resp.content.decode("utf-8-sig"))))
    assert len(csv_rows) == 3
    assert csv_rows[0]["final_tag"] == "Passport"
    assert csv_rows[0]["manual_override"] == "true"

    # 2. EXIF-ZIP export (clear_after_export=False first so we can verify zip_folders next)
    exif_resp = client.post(
        "/api/export",
        json={"format": "exif_zip", "items": export_items, "clear_after_export": False},
    )
    assert exif_resp.status_code == 200
    with zipfile.ZipFile(BytesIO(exif_resp.content), "r") as zf:
        names = set(zf.namelist())
        assert "Passport/mykad.jpg" in names
        assert "Receipt/receipt.png" in names
        assert "Needs_Review/blurry_doc.png" in names
        assert "summary.csv" in names
        with Image.open(BytesIO(zf.read("Passport/mykad.jpg"))) as j_img:
            assert j_img.getexif().get(270) == "HR_TAG:Passport"
        with Image.open(BytesIO(zf.read("Receipt/receipt.png"))) as p_img:
            assert p_img.info.get("HR_Tag") == "Receipt"

    # 3. zip_folders with default clear_after_export=True purges exported bytes
    zip_resp = client.post(
        "/api/export",
        json={"format": "zip_folders", "items": export_items, "clear_after_export": True},
    )
    assert zip_resp.status_code == 200

    # Re-exporting the purged image_ids must return 404 DOCUMENT_NOT_FOUND
    purged_resp = client.post(
        "/api/export",
        json={"format": "zip_folders", "items": export_items},
    )
    assert purged_resp.status_code == 404
    assert purged_resp.json()["error"]["code"] == "DOCUMENT_NOT_FOUND"

    # 4. Classify + DELETE /api/session/clear
    single = client.post(
        "/api/classify",
        files={"file": ("single.png", rgb_to_png_bytes(mykad_rgb), "image/png")},
        data={"pipeline_override": stub_override},
    )
    assert single.status_code == 200
    clear_resp = client.delete("/api/session/clear")
    assert clear_resp.status_code == 200
    assert clear_resp.json()["cleared_count"] == 1
