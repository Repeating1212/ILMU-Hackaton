"""Zero-retention HR export and ephemeral session cleanup endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Request, Response

from app.api.schemas import ExportRequest, SessionClearResponse
from app.core.exporter import (
    ExportError,
    ExportItem,
    build_csv_export,
    build_exif_zip_export,
    build_zip_folders_export,
)

router = APIRouter(prefix="/api", tags=["export"])


@router.post("/export")
def export_documents(body: ExportRequest, request: Request) -> Response:
    """Export classified HR documents in RAM as ZIP folders, CSV, or EXIF-tagged ZIP."""
    if not body.items:
        raise ExportError(
            code="EMPTY_EXPORT_ITEMS",
            message="Export request must include at least one item.",
            status_code=400,
        )

    doc_store = request.app.state.doc_store
    needs_bytes = body.format in {"zip_folders", "exif_zip"}
    export_items: list[ExportItem] = []
    exported_ids: list[str] = []

    for item in body.items:
        raw_bytes: bytes | None = None
        if needs_bytes:
            if not item.image_id:
                raise ExportError(
                    code="DOCUMENT_NOT_FOUND",
                    message=f"Missing image_id for '{item.filename}'.",
                    status_code=404,
                    details={"filename": item.filename},
                )
            stored = doc_store.get(item.image_id)
            if stored is None:
                raise ExportError(
                    code="DOCUMENT_NOT_FOUND",
                    message=f"Document '{item.image_id}' not found or already purged.",
                    status_code=404,
                    details={"image_id": item.image_id, "filename": item.filename},
                )
            raw_bytes = stored.raw_bytes

        if item.image_id:
            exported_ids.append(item.image_id)

        export_items.append(
            ExportItem(
                filename=item.filename,
                final_tag=item.final_tag,
                predicted_tag=item.predicted_tag or item.final_tag,
                image_id=item.image_id,
                confidence=item.confidence,
                needs_review=item.needs_review,
                manual_override=item.manual_override,
                review_reasons=list(item.review_reasons),
                raw_bytes=raw_bytes,
            )
        )

    if body.format == "csv":
        payload = build_csv_export(export_items)
        media_type = "text/csv; charset=utf-8"
        download_name = "hr_classification_summary.csv"
    elif body.format == "exif_zip":
        payload = build_exif_zip_export(
            export_items,
            separate_review_folder=body.separate_review_folder,
        )
        media_type = "application/zip"
        download_name = "hr_documents_exif_tagged.zip"
    else:
        payload = build_zip_folders_export(
            export_items,
            separate_review_folder=body.separate_review_folder,
        )
        media_type = "application/zip"
        download_name = "hr_documents_sorted.zip"

    if body.clear_after_export and exported_ids:
        doc_store.delete_many(exported_ids)

    return Response(
        content=payload,
        media_type=media_type,
        headers={"Content-Disposition": f'attachment; filename="{download_name}"'},
    )


@router.delete("/session/clear", response_model=SessionClearResponse)
def clear_session(request: Request) -> SessionClearResponse:
    """Immediately purge all ephemeral uploaded document bytes from RAM."""
    cleared = request.app.state.doc_store.clear()
    return SessionClearResponse(cleared_count=cleared)
