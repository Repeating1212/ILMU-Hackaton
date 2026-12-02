"""FastAPI application factory, CORS configuration, dual-mode policy, and handlers."""

from __future__ import annotations

import mimetypes
import os
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from app.api.routes_classify import router as classify_router
from app.api.routes_demo import router as demo_router
from app.api.routes_export import router as export_router
from app.api.routes_health import router as health_router
from app.api.routes_pipeline import router as pipeline_router
from app.api.routes_tags import TagManagementError, router as tags_router
from app.api.schemas import ApiErrorDetail, ApiErrorEnvelope
from app.classifiers import register_all_classifiers
from app.core.config_loader import (
    DEFAULT_TAGS_CONFIG_PATH,
    load_pipeline_config,
    load_tags_config,
)
from app.core.demo_samples import DemoModeError
from app.core.exporter import EphemeralDocumentStore, ExportError
from app.core.image_io import InvalidImageError
from app.core.orchestrator import PipelineOrchestrator, PipelineOverrideError
from app.core.runtime_mode import apply_offline_environment, build_runtime_policy
from app.postprocessors import register_all_postprocessors
from app.preprocessors import register_all_preprocessors

_DEFAULT_CORS_ORIGINS = [
    "http://localhost:3000",
    "http://localhost:5173",
    "http://127.0.0.1:3000",
    "http://127.0.0.1:5173",
]

DEFAULT_FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"

# Defensively ensure Windows registries serve ES modules and CSS with standards-compliant MIME types.
mimetypes.add_type("application/javascript", ".js")
mimetypes.add_type("text/css", ".css")
mimetypes.add_type("image/svg+xml", ".svg")


def create_app(
    pipeline_cfg_path: str | Path | None = None,
    tags_cfg_path: str | Path | None = None,
    app_mode: str | None = None,
    frontend_dir: str | Path | None = None,
) -> FastAPI:
    """Create and configure the FastAPI application instance."""
    register_all_preprocessors()
    register_all_classifiers()
    register_all_postprocessors()

    policy = build_runtime_policy(app_mode)
    apply_offline_environment(policy)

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

    resolved_tags_path = (
        Path(tags_cfg_path) if tags_cfg_path is not None else DEFAULT_TAGS_CONFIG_PATH
    )
    pipeline_cfg = load_pipeline_config(pipeline_cfg_path)
    tags_cfg = load_tags_config(resolved_tags_path)
    orchestrator = PipelineOrchestrator(pipeline_cfg, tags_cfg)

    app_instance.state.runtime_policy = policy
    app_instance.state.app_mode = policy.mode
    app_instance.state.pipeline_cfg = pipeline_cfg
    app_instance.state.tags_cfg = tags_cfg
    app_instance.state.tags_cfg_path = resolved_tags_path
    app_instance.state.orchestrator = orchestrator
    app_instance.state.doc_store = EphemeralDocumentStore()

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

    @app_instance.exception_handler(ExportError)
    async def handle_export_error(_request: Request, exc: ExportError) -> JSONResponse:
        envelope = ApiErrorEnvelope(
            error=ApiErrorDetail(
                code=exc.code,
                message=exc.message,
                details=exc.details,
            )
        )
        return JSONResponse(status_code=exc.status_code, content=envelope.model_dump())

    @app_instance.exception_handler(TagManagementError)
    async def handle_tag_error(
        _request: Request,
        exc: TagManagementError,
    ) -> JSONResponse:
        envelope = ApiErrorEnvelope(
            error=ApiErrorDetail(
                code=exc.code,
                message=exc.message,
                details=exc.details,
            )
        )
        return JSONResponse(status_code=exc.status_code, content=envelope.model_dump())

    @app_instance.exception_handler(DemoModeError)
    async def handle_demo_error(_request: Request, exc: DemoModeError) -> JSONResponse:
        envelope = ApiErrorEnvelope(
            error=ApiErrorDetail(
                code=exc.code,
                message=exc.message,
                details=exc.details,
            )
        )
        return JSONResponse(status_code=exc.status_code, content=envelope.model_dump())

    app_instance.include_router(health_router)
    app_instance.include_router(pipeline_router)
    app_instance.include_router(classify_router)
    app_instance.include_router(tags_router)
    app_instance.include_router(export_router)
    app_instance.include_router(demo_router)

    resolved_frontend_dir = (
        Path(frontend_dir) if frontend_dir is not None else DEFAULT_FRONTEND_DIR
    )
    app_instance.state.frontend_dir = resolved_frontend_dir
    assets_dir = resolved_frontend_dir / "assets"
    index_html_path = resolved_frontend_dir / "index.html"

    if assets_dir.is_dir():
        app_instance.mount(
            "/assets",
            StaticFiles(directory=str(assets_dir)),
            name="frontend-assets",
        )

    if index_html_path.is_file():
        @app_instance.get("/", include_in_schema=False)
        async def serve_frontend_index() -> FileResponse:
            """Serve the self-hosted zero-build frontend index page."""
            return FileResponse(
                index_html_path,
                media_type="text/html; charset=utf-8",
                headers={"Cache-Control": "no-cache"},
            )

    return app_instance


app = create_app()
