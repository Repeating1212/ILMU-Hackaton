"""Health check endpoint."""

from __future__ import annotations

from fastapi import APIRouter, Request

from app.api.schemas import HealthResponse

router = APIRouter(prefix="/api", tags=["health"])


@router.get("/health", response_model=HealthResponse)
def get_health(request: Request) -> HealthResponse:
    """Return runtime mode, offline guarantee flag, policy limits, classifier, and tag count."""
    policy = request.app.state.runtime_policy
    pipeline_cfg = request.app.state.pipeline_cfg
    tags_cfg = request.app.state.tags_cfg
    return HealthResponse(
        status="ok",
        mode=policy.mode,
        offline_verified=policy.offline_verified,
        loaded_classifier=pipeline_cfg.classifier.name,
        available_tags_count=len(tags_cfg.tags),
        demo_samples_enabled=policy.demo_samples_enabled,
        persist_tag_changes=policy.persist_tag_changes,
        max_upload_mb=policy.max_upload_mb,
        max_batch_files=policy.max_batch_files,
    )
