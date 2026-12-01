"""Dynamic HR tag configuration CRUD endpoints (GET, PUT, DELETE /api/tags)."""

from __future__ import annotations

import re
from typing import Any

from fastapi import APIRouter, Request

from app.api.schemas import (
    TagConfigSchema,
    TagDeleteResponse,
    TagResponse,
    TagsListResponse,
)
from app.core.config_loader import TagDefinition, save_tags_config
from app.core.orchestrator import PipelineOrchestrator

router = APIRouter(prefix="/api", tags=["tags"])

_TAG_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_\-]{0,63}$")


class TagManagementError(Exception):
    """Raised when tag ID, regex validation, or deletion constraints fail."""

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


@router.get("/tags", response_model=TagsListResponse)
def list_tags(request: Request) -> TagsListResponse:
    """Return all configured HR document tags."""
    tags_cfg = request.app.state.tags_cfg
    return TagsListResponse(
        tags={
            tag_id: TagConfigSchema(**tag_def.model_dump())
            for tag_id, tag_def in tags_cfg.tags.items()
        }
    )


@router.put("/tags/{tag_id}", response_model=TagResponse)
def upsert_tag(tag_id: str, body: TagConfigSchema, request: Request) -> TagResponse:
    """Create or update an HR tag, validate regexes, persist YAML, and refresh orchestrator."""
    if not _TAG_ID_PATTERN.match(tag_id):
        raise TagManagementError(
            code="INVALID_TAG_ID",
            message="tag_id must match ^[A-Za-z0-9][A-Za-z0-9_\\-]{0,63}$.",
            status_code=400,
            details={"tag_id": tag_id},
        )

    for idx, pattern in enumerate(body.regex_patterns):
        try:
            re.compile(pattern)
        except re.error as exc:
            raise TagManagementError(
                code="INVALID_REGEX_PATTERN",
                message=f"Invalid regex at index {idx}: {exc}",
                status_code=400,
                details={"index": idx, "pattern": pattern},
            ) from exc

    tags_cfg = request.app.state.tags_cfg
    created = tag_id not in tags_cfg.tags
    tags_cfg.tags[tag_id] = TagDefinition(**body.model_dump())

    if request.app.state.runtime_policy.persist_tag_changes:
        save_tags_config(request.app.state.tags_cfg_path, tags_cfg)
    request.app.state.orchestrator = PipelineOrchestrator(
        request.app.state.pipeline_cfg,
        tags_cfg,
    )
    return TagResponse(tag_id=tag_id, config=body, created=created)


@router.delete("/tags/{tag_id}", response_model=TagDeleteResponse)
def delete_tag(tag_id: str, request: Request) -> TagDeleteResponse:
    """Delete an HR tag (blocking deletion of the last tag) and refresh orchestrator."""
    tags_cfg = request.app.state.tags_cfg
    if tag_id not in tags_cfg.tags:
        raise TagManagementError(
            code="TAG_NOT_FOUND",
            message=f"Tag '{tag_id}' not found.",
            status_code=404,
            details={"tag_id": tag_id},
        )
    if len(tags_cfg.tags) <= 1:
        raise TagManagementError(
            code="CANNOT_DELETE_LAST_TAG",
            message="Cannot delete the last remaining HR tag.",
            status_code=400,
            details={"tag_id": tag_id},
        )

    del tags_cfg.tags[tag_id]
    if request.app.state.runtime_policy.persist_tag_changes:
        save_tags_config(request.app.state.tags_cfg_path, tags_cfg)
    request.app.state.orchestrator = PipelineOrchestrator(
        request.app.state.pipeline_cfg,
        tags_cfg,
    )
    return TagDeleteResponse(
        deleted_tag_id=tag_id,
        remaining_count=len(tags_cfg.tags),
    )
