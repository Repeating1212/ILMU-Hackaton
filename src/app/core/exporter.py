"""Zero-retention in-memory document store and HR export builders (ZIP, CSV, EXIF-ZIP)."""

from __future__ import annotations

import csv
import re
import time
import zipfile
from collections import OrderedDict
from dataclasses import dataclass, field
from io import BytesIO, StringIO
from pathlib import Path
from typing import Any

from PIL import Image
from PIL.PngImagePlugin import PngInfo

_FORBIDDEN_PATH_CHARS = re.compile(r'[<>:"/\\|?*\x00-\x1f]+')


class ExportError(Exception):
    """Raised when an export request references missing documents or invalid parameters."""

    def __init__(
        self,
        code: str,
        message: str,
        status_code: int = 400,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code
        self.details: dict[str, Any] = dict(details or {})


@dataclass
class StoredDocument:
    """Ephemeral in-memory image bytes awaiting optional HR export."""

    image_id: str
    filename: str
    raw_bytes: bytes
    created_at: float


class EphemeralDocumentStore:
    """Bounded-capacity, TTL-expiring RAM-only store for zero-retention privacy."""

    def __init__(self, max_items: int = 100, ttl_seconds: float = 900.0) -> None:
        self.max_items = max(1, int(max_items))
        self.ttl_seconds = max(0.0, float(ttl_seconds))
        self._items: OrderedDict[str, StoredDocument] = OrderedDict()

    def _prune_expired(self, now: float | None = None) -> None:
        if self.ttl_seconds <= 0.0:
            return
        current = time.monotonic() if now is None else now
        expired_keys = [
            key
            for key, doc in self._items.items()
            if (current - doc.created_at) > self.ttl_seconds
        ]
        for key in expired_keys:
            self._items.pop(key, None)

    def put(self, image_id: str, filename: str, raw_bytes: bytes) -> None:
        """Insert or refresh an uploaded document in RAM, enforcing TTL and LRU limits."""
        now = time.monotonic()
        self._prune_expired(now)
        if image_id in self._items:
            self._items.pop(image_id, None)
        while len(self._items) >= self.max_items:
            self._items.popitem(last=False)
        self._items[image_id] = StoredDocument(
            image_id=image_id,
            filename=filename,
            raw_bytes=raw_bytes,
            created_at=now,
        )

    def get(self, image_id: str) -> StoredDocument | None:
        """Retrieve a stored document if present and unexpired."""
        self._prune_expired()
        doc = self._items.get(image_id)
        if doc is not None:
            self._items.move_to_end(image_id)
        return doc

    def delete(self, image_id: str) -> bool:
        """Remove a single document from RAM."""
        return self._items.pop(image_id, None) is not None

    def delete_many(self, image_ids: list[str]) -> int:
        """Remove multiple documents from RAM and return count deleted."""
        removed = 0
        for image_id in image_ids:
            if self._items.pop(image_id, None) is not None:
                removed += 1
        return removed

    def clear(self) -> int:
        """Purge all stored documents immediately and return count cleared."""
        count = len(self._items)
        self._items.clear()
        return count

    def __len__(self) -> int:
        self._prune_expired()
        return len(self._items)


@dataclass
class ExportItem:
    """Normalized HR export record combining classification metadata and optional raw bytes."""

    filename: str
    final_tag: str
    predicted_tag: str = ""
    image_id: str = ""
    confidence: float = 0.0
    needs_review: bool = False
    manual_override: bool = False
    review_reasons: list[str] = field(default_factory=list)
    raw_bytes: bytes | None = None


def sanitize_path_segment(name: str, fallback: str = "Unclassified") -> str:
    """Sanitize a folder or filename component against traversal and OS-forbidden characters."""
    cleaned = str(name or "").replace("\x00", "").strip()
    cleaned = Path(cleaned).name if ("/" in cleaned or "\\" in cleaned) else cleaned
    cleaned = cleaned.replace("..", "_")
    cleaned = _FORBIDDEN_PATH_CHARS.sub("_", cleaned)
    cleaned = re.sub(r"\s+", "_", cleaned).strip("._ ")
    return cleaned or fallback


def _sanitize_filename(filename: str) -> str:
    raw_name = Path(str(filename or "document.bin")).name
    stem = sanitize_path_segment(Path(raw_name).stem, fallback="document")
    suffix = Path(raw_name).suffix
    clean_suffix = _FORBIDDEN_PATH_CHARS.sub("", suffix)[:12]
    return f"{stem}{clean_suffix}" if clean_suffix else stem


def _dedupe_arcname(arcname: str, seen: set[str]) -> str:
    if arcname not in seen:
        seen.add(arcname)
        return arcname
    p = Path(arcname)
    parent = p.parent.as_posix()
    stem = p.stem
    suffix = p.suffix
    counter = 2
    while True:
        candidate_name = f"{stem}_{counter}{suffix}"
        candidate = f"{parent}/{candidate_name}" if parent and parent != "." else candidate_name
        if candidate not in seen:
            seen.add(candidate)
            return candidate
        counter += 1


def _resolve_folder_name(item: ExportItem, separate_review_folder: bool) -> str:
    if separate_review_folder and item.needs_review and not item.manual_override:
        return "Needs_Review"
    return sanitize_path_segment(item.final_tag, fallback="Unclassified")


def build_csv_export(items: list[ExportItem]) -> bytes:
    """Build a UTF-8-BOM CSV summary manifest without raw OCR text or PII."""
    sio = StringIO()
    writer = csv.writer(sio)
    writer.writerow(
        [
            "image_id",
            "filename",
            "predicted_tag",
            "final_tag",
            "manual_override",
            "confidence",
            "needs_review",
            "review_reasons",
        ]
    )
    for item in items:
        writer.writerow(
            [
                item.image_id,
                _sanitize_filename(item.filename),
                item.predicted_tag or item.final_tag,
                item.final_tag,
                str(bool(item.manual_override)).lower(),
                f"{float(item.confidence):.4f}",
                str(bool(item.needs_review)).lower(),
                ";".join(item.review_reasons),
            ]
        )
    return sio.getvalue().encode("utf-8-sig")


def _embed_tag_metadata(raw_bytes: bytes, filename: str, final_tag: str) -> bytes:
    """Embed HR tag into JPEG EXIF or PNG tEXt metadata purely in memory."""
    safe_tag = sanitize_path_segment(final_tag, fallback="Unclassified")
    ext = Path(filename).suffix.lower()

    try:
        with Image.open(BytesIO(raw_bytes)) as img:
            fmt = (img.format or "").upper()
            out = BytesIO()
            if fmt == "JPEG" or ext in {".jpg", ".jpeg"}:
                exif = img.getexif()
                exif[270] = f"HR_TAG:{safe_tag}"
                exif[40094] = safe_tag.encode("utf-16le") + b"\x00\x00"
                rgb = img.convert("RGB")
                rgb.save(out, format="JPEG", quality=92, exif=exif)
                return out.getvalue()

            if fmt == "PNG" or ext == ".png":
                pnginfo = PngInfo()
                pnginfo.add_text("HR_Tag", safe_tag)
                pnginfo.add_text("Description", f"HR_TAG:{safe_tag}")
                img.save(out, format="PNG", pnginfo=pnginfo)
                return out.getvalue()
    except Exception:
        return raw_bytes

    return raw_bytes


def build_zip_folders_export(
    items: list[ExportItem],
    separate_review_folder: bool = True,
) -> bytes:
    """Package documents into tag-organized folders plus summary.csv in memory."""
    buf = BytesIO()
    seen_arcnames: set[str] = {"summary.csv"}

    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for item in items:
            if item.raw_bytes is None:
                raise ExportError(
                    code="MISSING_DOCUMENT_BYTES",
                    message=f"Missing raw bytes for '{item.filename}'.",
                    status_code=404,
                    details={"image_id": item.image_id, "filename": item.filename},
                )
            folder = _resolve_folder_name(item, separate_review_folder)
            safe_name = _sanitize_filename(item.filename)
            arcname = _dedupe_arcname(f"{folder}/{safe_name}", seen_arcnames)
            zf.writestr(arcname, item.raw_bytes)

        zf.writestr("summary.csv", build_csv_export(items))

    return buf.getvalue()


def build_exif_zip_export(
    items: list[ExportItem],
    separate_review_folder: bool = True,
) -> bytes:
    """Package EXIF/PNG-tagged documents into folders plus summary.csv in memory."""
    buf = BytesIO()
    seen_arcnames: set[str] = {"summary.csv"}

    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for item in items:
            if item.raw_bytes is None:
                raise ExportError(
                    code="MISSING_DOCUMENT_BYTES",
                    message=f"Missing raw bytes for '{item.filename}'.",
                    status_code=404,
                    details={"image_id": item.image_id, "filename": item.filename},
                )
            folder = _resolve_folder_name(item, separate_review_folder)
            safe_name = _sanitize_filename(item.filename)
            arcname = _dedupe_arcname(f"{folder}/{safe_name}", seen_arcnames)
            tagged_bytes = _embed_tag_metadata(item.raw_bytes, safe_name, item.final_tag)
            zf.writestr(arcname, tagged_bytes)

        zf.writestr("summary.csv", build_csv_export(items))

    return buf.getvalue()
