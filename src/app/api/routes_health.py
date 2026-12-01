"""Health check endpoint."""

from __future__ import annotations

from fastapi import APIRouter, Request

from app.api.schemas import HealthResponse

router = APIRouter(prefix="/api", tags=["health"])


@router.get("/health", response_model=HealthResponse)
def get_health(request: Request) -> HealthResponse:
    """Return runtime mode, offline guarantee flag, loaded classifier, and tag count."""
    app_mode = request.app.state.app_mode
    pipeline_cfg = request.app.state.pipeline_cfg
    tags_cfg = request.app.state.tags_cfg
    return HealthResponse(
        status="ok",
        mode=app_mode,
        offline_verified=(app_mode == "local_offline"),
        loaded_classifier=pipeline_cfg.classifier.name,
        available_tags_count=len(tags_cfg.tags),
    )
