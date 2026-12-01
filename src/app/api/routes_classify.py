"""Single-document classification endpoint."""

from __future__ import annotations

import json
from typing import Any

from fastapi import APIRouter, File, Form, Query, Request, UploadFile

from app.api.schemas import ClassifyResponse, PredictionItem, StepTraceItem
from app.core.image_io import decode_image_with_metadata
from app.core.orchestrator import PipelineOverrideError

router = APIRouter(prefix="/api", tags=["classify"])


@router.post("/classify", response_model=ClassifyResponse)
async def classify_document(
    request: Request,
    file: UploadFile = File(...),
    debug: bool = Query(default=False),
    pipeline_override: str | None = Form(default=None),
) -> ClassifyResponse:
    """Classify a single uploaded document image using the configured 3-stage pipeline."""
    parsed_override: dict[str, Any] | None = None
    if pipeline_override is not None and pipeline_override.strip():
        try:
            decoded_override = json.loads(pipeline_override)
        except json.JSONDecodeError as exc:
            raise PipelineOverrideError(
                code="INVALID_PIPELINE_OVERRIDE",
                message=f"pipeline_override must be valid JSON: {exc.msg}",
                details={"pos": exc.pos},
            ) from exc

        if not isinstance(decoded_override, dict):
            raise PipelineOverrideError(
                code="INVALID_PIPELINE_OVERRIDE",
                message="pipeline_override JSON must be an object.",
                details={"received_type": type(decoded_override).__name__},
            )
        parsed_override = decoded_override

    raw_bytes = await file.read()
    image_rgb, init_meta = decode_image_with_metadata(raw_bytes)
    filename = file.filename or "upload.png"

    ctx = request.app.state.orchestrator.run(
        filename=filename,
        image_rgb=image_rgb,
        debug=debug,
        pipeline_override=parsed_override,
        initial_metadata=init_meta,
    )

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
