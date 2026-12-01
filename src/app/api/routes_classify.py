"""Single-document and batch document classification endpoints."""

from __future__ import annotations

import json
from typing import Any

from fastapi import APIRouter, File, Form, Query, Request, UploadFile

from app.api.schemas import (
    BatchClassifyItemError,
    BatchClassifyResponse,
    ClassifyResponse,
    PredictionItem,
    StepTraceItem,
)
from app.core.exporter import ExportError
from app.core.image_io import InvalidImageError, decode_image_with_metadata
from app.core.interfaces import PipelineContext
from app.core.orchestrator import PipelineOverrideError

router = APIRouter(prefix="/api", tags=["classify"])


def _parse_pipeline_override(pipeline_override: str | None) -> dict[str, Any] | None:
    if pipeline_override is None or not pipeline_override.strip():
        return None
    try:
        decoded = json.loads(pipeline_override)
    except json.JSONDecodeError as exc:
        raise PipelineOverrideError(
            code="INVALID_PIPELINE_OVERRIDE",
            message=f"pipeline_override must be valid JSON: {exc.msg}",
            details={"pos": exc.pos},
        ) from exc
    if not isinstance(decoded, dict):
        raise PipelineOverrideError(
            code="INVALID_PIPELINE_OVERRIDE",
            message="pipeline_override JSON must be an object.",
            details={"received_type": type(decoded).__name__},
        )
    return decoded


def _context_to_response(ctx: PipelineContext) -> ClassifyResponse:
    return ClassifyResponse(
        image_id=ctx.image_id,
        filename=ctx.filename,
        primary_tag=ctx.primary_tag,
        final_tags=list(ctx.final_tags),
        needs_review=ctx.needs_review,
        predictions=[
            PredictionItem(
                tag=pred.tag,
                display_name=pred.display_name,
                confidence=pred.confidence,
                source=pred.source,
                reasons=list(pred.reasons),
            )
            for pred in ctx.predictions
        ],
        metadata=dict(ctx.metadata),
        traces=[
            StepTraceItem(
                step_name=trace.step_name,
                stage=trace.stage,
                duration_ms=trace.duration_ms,
                notes=dict(trace.notes),
                debug_image_b64=trace.debug_image_b64,
            )
            for trace in ctx.traces
        ],
    )


@router.post("/classify", response_model=ClassifyResponse)
async def classify_document(
    request: Request,
    file: UploadFile = File(...),
    debug: bool = Query(default=False),
    pipeline_override: str | None = Form(default=None),
) -> ClassifyResponse:
    """Classify a single uploaded document image using the configured 3-stage pipeline."""
    parsed_override = _parse_pipeline_override(pipeline_override)
    policy = request.app.state.runtime_policy

    raw_bytes = await file.read()
    if len(raw_bytes) > policy.max_upload_bytes:
        raise ExportError(
            code="FILE_TOO_LARGE",
            message=f"File exceeds maximum allowed size of {policy.max_upload_mb} MB.",
            status_code=413,
            details={"size_bytes": len(raw_bytes), "max_bytes": policy.max_upload_bytes},
        )
    image_rgb, init_meta = decode_image_with_metadata(raw_bytes)
    filename = file.filename or "upload.png"

    ctx = request.app.state.orchestrator.run(
        filename=filename,
        image_rgb=image_rgb,
        debug=debug,
        pipeline_override=parsed_override,
        initial_metadata=init_meta,
    )
    request.app.state.doc_store.put(ctx.image_id, filename, raw_bytes)
    return _context_to_response(ctx)


@router.post("/classify/batch", response_model=BatchClassifyResponse)
async def classify_batch(
    request: Request,
    files: list[UploadFile] = File(...),
    debug: bool = Query(default=False),
    pipeline_override: str | None = Form(default=None),
) -> BatchClassifyResponse:
    """Classify a batch of uploaded images with per-file error isolation."""
    parsed_override = _parse_pipeline_override(pipeline_override)
    policy = request.app.state.runtime_policy
    if not files:
        raise ExportError(
            code="NO_FILES_PROVIDED",
            message="At least one file is required for batch classification.",
            status_code=400,
        )
    if len(files) > policy.max_batch_files:
        raise ExportError(
            code="BATCH_TOO_LARGE",
            message=f"Batch contains {len(files)} files, exceeding limit of {policy.max_batch_files}.",
            status_code=400,
            details={"count": len(files), "max_batch_files": policy.max_batch_files},
        )

    results: list[ClassifyResponse] = []
    errors: list[BatchClassifyItemError] = []
    needs_review_count = 0

    for idx, upload in enumerate(files, start=1):
        filename = upload.filename or f"upload_{idx}.png"
        try:
            raw_bytes = await upload.read()
            if len(raw_bytes) > policy.max_upload_bytes:
                errors.append(
                    BatchClassifyItemError(
                        filename=filename,
                        code="FILE_TOO_LARGE",
                        message=f"File exceeds maximum allowed size of {policy.max_upload_mb} MB.",
                    )
                )
                continue
            image_rgb, init_meta = decode_image_with_metadata(raw_bytes)
            ctx = request.app.state.orchestrator.run(
                filename=filename,
                image_rgb=image_rgb,
                debug=debug,
                pipeline_override=parsed_override,
                initial_metadata=init_meta,
            )
            request.app.state.doc_store.put(ctx.image_id, filename, raw_bytes)
            if ctx.needs_review:
                needs_review_count += 1
            results.append(_context_to_response(ctx))
        except InvalidImageError as exc:
            errors.append(
                BatchClassifyItemError(
                    filename=filename,
                    code="INVALID_IMAGE",
                    message=str(exc),
                )
            )

    return BatchClassifyResponse(
        total=len(files),
        succeeded=len(results),
        failed=len(errors),
        needs_review_count=needs_review_count,
        results=results,
        errors=errors,
    )
