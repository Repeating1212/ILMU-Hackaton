"""Synthetic demo sandbox endpoints (enabled strictly when APP_MODE=demo_sandbox)."""

from __future__ import annotations

from fastapi import APIRouter, Form, Query, Request, Response

from app.api.routes_classify import _context_to_response, _parse_pipeline_override
from app.api.schemas import (
    BatchClassifyResponse,
    ClassifyResponse,
    DemoSampleItem,
    DemoSamplesListResponse,
)
from app.core.demo_samples import DemoModeError, get_demo_sample, list_demo_samples
from app.core.image_io import decode_image_with_metadata

router = APIRouter(prefix="/api/demo", tags=["demo"])


def _require_demo_mode(request: Request) -> None:
    if request.app.state.app_mode != "demo_sandbox":
        raise DemoModeError(
            code="DEMO_MODE_DISABLED",
            message="Demo sample endpoints are disabled in local_offline mode.",
            status_code=403,
            details={"mode": request.app.state.app_mode},
        )


@router.get("/samples", response_model=DemoSamplesListResponse)
def get_demo_samples(request: Request) -> DemoSamplesListResponse:
    """List preloaded 100% synthetic HR demo samples for public sandbox evaluation."""
    _require_demo_mode(request)
    entries = list_demo_samples()
    return DemoSamplesListResponse(
        mode=request.app.state.app_mode,
        count=len(entries),
        samples=[
            DemoSampleItem(
                sample_id=e.sample_id,
                title=e.title,
                description=e.description,
                filename=e.filename,
                content_type=e.content_type,
                expected_tag=e.expected_tag,
                expected_needs_review=e.expected_needs_review,
                challenge_tags=list(e.challenge_tags),
                preview_thumbnail_b64=e.preview_thumbnail_b64,
            )
            for e in entries
        ],
    )


@router.get("/samples/{sample_id}/image")
def get_demo_sample_image(sample_id: str, request: Request) -> Response:
    """Return raw image bytes for a single synthetic demo sample."""
    _require_demo_mode(request)
    entry = get_demo_sample(sample_id)
    return Response(content=entry.raw_bytes, media_type=entry.content_type)


@router.post("/classify/{sample_id}", response_model=ClassifyResponse)
def classify_demo_sample(
    sample_id: str,
    request: Request,
    debug: bool = Query(default=False),
    pipeline_override: str | None = Form(default=None),
) -> ClassifyResponse:
    """Run the full 3-stage pipeline on a synthetic demo sample."""
    _require_demo_mode(request)
    parsed_override = _parse_pipeline_override(pipeline_override)
    entry = get_demo_sample(sample_id)

    image_rgb, init_meta = decode_image_with_metadata(entry.raw_bytes)
    ctx = request.app.state.orchestrator.run(
        filename=entry.filename,
        image_rgb=image_rgb,
        debug=debug,
        pipeline_override=parsed_override,
        initial_metadata=init_meta,
    )
    request.app.state.doc_store.put(ctx.image_id, entry.filename, entry.raw_bytes)
    return _context_to_response(ctx)


@router.post("/classify-all", response_model=BatchClassifyResponse)
def classify_all_demo_samples(
    request: Request,
    debug: bool = Query(default=False),
    pipeline_override: str | None = Form(default=None),
) -> BatchClassifyResponse:
    """Run the 3-stage pipeline across all 6 synthetic demo samples in one click."""
    _require_demo_mode(request)
    parsed_override = _parse_pipeline_override(pipeline_override)
    entries = list_demo_samples()

    results: list[ClassifyResponse] = []
    needs_review_count = 0
    for entry in entries:
        image_rgb, init_meta = decode_image_with_metadata(entry.raw_bytes)
        ctx = request.app.state.orchestrator.run(
            filename=entry.filename,
            image_rgb=image_rgb,
            debug=debug,
            pipeline_override=parsed_override,
            initial_metadata=init_meta,
        )
        request.app.state.doc_store.put(ctx.image_id, entry.filename, entry.raw_bytes)
        if ctx.needs_review:
            needs_review_count += 1
        results.append(_context_to_response(ctx))

    return BatchClassifyResponse(
        total=len(entries),
        succeeded=len(results),
        failed=0,
        needs_review_count=needs_review_count,
        results=results,
        errors=[],
    )
