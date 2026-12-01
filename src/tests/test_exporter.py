"""Tests for EphemeralDocumentStore, path sanitization, and ZIP/CSV/EXIF exporters."""

from __future__ import annotations

import csv
import time
import zipfile
from io import BytesIO, StringIO

import numpy as np
from PIL import Image

from app.core.exporter import (
    EphemeralDocumentStore,
    ExportItem,
    build_csv_export,
    build_exif_zip_export,
    build_zip_folders_export,
    sanitize_path_segment,
)
from tests.conftest import make_rotated_exif_jpeg_bytes, rgb_to_png_bytes


def test_ephemeral_store_lru_ttl_and_clear() -> None:
    """EphemeralDocumentStore enforces max_items LRU eviction, TTL expiry, and clear."""
    store = EphemeralDocumentStore(max_items=2, ttl_seconds=0.05)
    store.put("id1", "a.png", b"111")
    store.put("id2", "b.png", b"222")
    assert len(store) == 2

    # Access id1 so id2 becomes LRU, then insert id3 -> id2 evicted
    assert store.get("id1") is not None
    store.put("id3", "c.png", b"333")
    assert store.get("id2") is None
    assert store.get("id1") is not None
    assert store.get("id3") is not None

    # TTL expiry
    time.sleep(0.08)
    assert store.get("id1") is None
    assert len(store) == 0

    store.put("id4", "d.png", b"444")
    assert store.clear() == 1
    assert len(store) == 0


def test_sanitize_and_csv_and_zip_folders_export(mykad_rgb: np.ndarray) -> None:
    """Exporters sanitize paths, respect manual overrides, dedupe names, and build valid archives."""
    assert sanitize_path_segment("../../etc/passwd") == "passwd"
    assert sanitize_path_segment("My:Bad*Tag?") == "My_Bad_Tag"
    assert sanitize_path_segment("   ") == "Unclassified"

    png_bytes = rgb_to_png_bytes(mykad_rgb)
    items = [
        ExportItem(
            image_id="img1",
            filename="doc.png",
            predicted_tag="Receipt",
            final_tag="IC_MyKad",
            confidence=0.91,
            needs_review=True,
            manual_override=True,  # Human verified override -> goes into IC_MyKad/, not Needs_Review/
            review_reasons=["ambiguous_margin"],
            raw_bytes=png_bytes,
        ),
        ExportItem(
            image_id="img2",
            filename="doc.png",
            predicted_tag="IC_MyKad",
            final_tag="IC_MyKad",
            confidence=0.95,
            needs_review=False,
            manual_override=False,
            raw_bytes=png_bytes,
        ),
        ExportItem(
            image_id="img3",
            filename="blurry.png",
            predicted_tag="Receipt",
            final_tag="Receipt",
            confidence=0.41,
            needs_review=True,
            manual_override=False,  # Unreviewed -> Needs_Review/
            review_reasons=["low_confidence", "severe_blur"],
            raw_bytes=png_bytes,
        ),
    ]

    csv_bytes = build_csv_export(items)
    rows = list(csv.DictReader(StringIO(csv_bytes.decode("utf-8-sig"))))
    assert len(rows) == 3
    assert rows[0]["final_tag"] == "IC_MyKad"
    assert rows[0]["manual_override"] == "true"
    assert rows[2]["review_reasons"] == "low_confidence;severe_blur"

    zip_bytes = build_zip_folders_export(items, separate_review_folder=True)
    with zipfile.ZipFile(BytesIO(zip_bytes), "r") as zf:
        names = set(zf.namelist())
        assert "IC_MyKad/doc.png" in names
        assert "IC_MyKad/doc_2.png" in names
        assert "Needs_Review/blurry.png" in names
        assert "summary.csv" in names


def test_exif_zip_export_embeds_metadata_into_jpeg_and_png(
    mykad_rgb: np.ndarray,
    receipt_rgb: np.ndarray,
) -> None:
    """exif_zip embeds HR tag metadata into both JPEG EXIF and PNG text chunks."""
    jpeg_bytes = make_rotated_exif_jpeg_bytes(mykad_rgb, orientation=1)
    png_bytes = rgb_to_png_bytes(receipt_rgb)

    items = [
        ExportItem(
            image_id="j1",
            filename="mykad.jpg",
            final_tag="IC_MyKad",
            confidence=0.98,
            raw_bytes=jpeg_bytes,
        ),
        ExportItem(
            image_id="p1",
            filename="receipt.png",
            final_tag="Receipt",
            confidence=0.96,
            raw_bytes=png_bytes,
        ),
    ]

    exif_zip = build_exif_zip_export(items)
    with zipfile.ZipFile(BytesIO(exif_zip), "r") as zf:
        with Image.open(BytesIO(zf.read("IC_MyKad/mykad.jpg"))) as j_img:
            assert j_img.getexif().get(270) == "HR_TAG:IC_MyKad"
        with Image.open(BytesIO(zf.read("Receipt/receipt.png"))) as p_img:
            assert p_img.info.get("HR_Tag") == "Receipt"
