"""Pipeline inspection endpoint exposing active config and registered plugins."""

from __future__ import annotations

from fastapi import APIRouter, Request

from app.api.schemas import PipelineComponentsResponse
from app.core.interfaces import list_registered_components

router = APIRouter(prefix="/api/pipeline", tags=["pipeline"])


@router.get("/components", response_model=PipelineComponentsResponse)
def get_pipeline_components(request: Request) -> PipelineComponentsResponse:
    """Return current pipeline configuration and all registered stage components."""
    pipeline_cfg = request.app.state.pipeline_cfg
    registered = list_registered_components()
    return PipelineComponentsResponse(
        preprocessors=pipeline_cfg.preprocessors,
        classifier=pipeline_cfg.classifier,
        postprocessors=pipeline_cfg.postprocessors,
        available_preprocessors=registered["preprocessors"],
        available_classifiers=registered["classifiers"],
        available_postprocessors=registered["postprocessors"],
    )
