"""FastAPI application factory, CORS configuration, and exception handlers."""

from __future__ import annotations

import os
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.classifiers import register_all_classifiers
from app.preprocessors import register_all_preprocessors
from app.api.routes_classify import router as classify_router
from app.api.routes_health import router as health_router
from app.api.routes_pipeline import router as pipeline_router
from app.api.schemas import ApiErrorDetail, ApiErrorEnvelope
from app.core.config_loader import load_pipeline_config, load_tags_config
from app.core.image_io import InvalidImageError
from app.core.orchestrator import PipelineOrchestrator, PipelineOverrideError

_DEFAULT_CORS_ORIGINS = [
    "http://localhost:3000",
    "http://localhost:5173",
    "http://127.0.0.1:3000",
    "http://127.0.0.1:5173",
]


def _resolve_app_mode() -> str:
    raw = os.getenv("APP_MODE", "local_offline").strip()
    if raw in {"local_offline", "demo_sandbox"}:
        return raw
    return "local_offline"


def create_app(
    pipeline_cfg_path: str | Path | None = None,
    tags_cfg_path: str | Path | None = None,
) -> FastAPI:
    """Create and configure the FastAPI application instance."""
    register_all_preprocessors()
    register_all_classifiers()
    app_instance = FastAPI(
        title="HR Local Offline Document Classifier",
        version="0.1.0",
    )

    cors_origins = list(_DEFAULT_CORS_ORIGINS)
    extra_origin = os.getenv("FRONTEND_ORIGIN", "").strip()
    if extra_origin and extra_origin not in cors_origins:
        cors_origins.append(extra_origin)

    app_instance.add_middleware(
        CORSMiddleware,
        allow_origins=cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    pipeline_cfg = load_pipeline_config(pipeline_cfg_path)
    tags_cfg = load_tags_config(tags_cfg_path)
    orchestrator = PipelineOrchestrator(pipeline_cfg, tags_cfg)

    app_instance.state.app_mode = _resolve_app_mode()
    app_instance.state.pipeline_cfg = pipeline_cfg
    app_instance.state.tags_cfg = tags_cfg
    app_instance.state.orchestrator = orchestrator

    @app_instance.exception_handler(InvalidImageError)
    async def handle_invalid_image(_request: Request, exc: InvalidImageError) -> JSONResponse:
        envelope = ApiErrorEnvelope(
            error=ApiErrorDetail(
                code="INVALID_IMAGE",
                message=str(exc),
                details={},
            )
        )
        return JSONResponse(status_code=400, content=envelope.model_dump())

    @app_instance.exception_handler(PipelineOverrideError)
    async def handle_pipeline_override(
        _request: Request,
        exc: PipelineOverrideError,
    ) -> JSONResponse:
        envelope = ApiErrorEnvelope(
            error=ApiErrorDetail(
                code=exc.code,
                message=exc.message,
                details=exc.details,
            )
        )
        return JSONResponse(status_code=400, content=envelope.model_dump())

    app_instance.include_router(health_router)
    app_instance.include_router(pipeline_router)
    app_instance.include_router(classify_router)

    return app_instance


app = create_app()
