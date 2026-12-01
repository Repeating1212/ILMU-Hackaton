"""Pydantic API request, response, and error envelope schemas."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from app.core.config_loader import ClassifierConfig, StepConfig


class HealthResponse(BaseModel):
    """Health and execution-mode status returned by GET /api/health."""

    status: Literal["ok"] = "ok"
    mode: Literal["local_offline", "demo_sandbox"]
    offline_verified: bool
    loaded_classifier: str
    available_tags_count: int
    demo_samples_enabled: bool = False
    persist_tag_changes: bool = True
    max_upload_mb: int = 15
    max_batch_files: int = 50


class DemoSampleItem(BaseModel):
    """Metadata and preview thumbnail for one synthetic demo sample."""

    sample_id: str
    title: str
    description: str
    filename: str
    content_type: str
    expected_tag: str
    expected_needs_review: bool
    challenge_tags: list[str] = Field(default_factory=list)
    preview_thumbnail_b64: str


class DemoSamplesListResponse(BaseModel):
    """Response payload returned by GET /api/demo/samples."""

    mode: Literal["local_offline", "demo_sandbox"]
    count: int
    samples: list[DemoSampleItem] = Field(default_factory=list)


class PredictionItem(BaseModel):
    """Serialized prediction entry returned in ClassifyResponse."""

    tag: str
    display_name: str = ""
    confidence: float
    source: str
    reasons: list[str] = Field(default_factory=list)


class StepTraceItem(BaseModel):
    """Serialized execution trace for a single pipeline stage step."""

    step_name: str
    stage: str
    duration_ms: float
    notes: dict[str, Any] = Field(default_factory=dict)
    debug_image_b64: str | None = None


class ClassifyResponse(BaseModel):
    """Response payload returned by POST /api/classify."""

    image_id: str
    filename: str
    primary_tag: str
    final_tags: list[str] = Field(default_factory=list)
    needs_review: bool
    predictions: list[PredictionItem] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
    traces: list[StepTraceItem] = Field(default_factory=list)


class BatchClassifyItemError(BaseModel):
    """Per-file error entry returned inside BatchClassifyResponse."""

    filename: str
    code: str
    message: str


class BatchClassifyResponse(BaseModel):
    """Response payload returned by POST /api/classify/batch."""

    total: int
    succeeded: int
    failed: int
    needs_review_count: int
    results: list[ClassifyResponse] = Field(default_factory=list)
    errors: list[BatchClassifyItemError] = Field(default_factory=list)


class PipelineComponentsResponse(BaseModel):
    """Active pipeline config plus all registered plugin names."""

    preprocessors: list[StepConfig] = Field(default_factory=list)
    classifier: ClassifierConfig
    postprocessors: list[StepConfig] = Field(default_factory=list)
    available_preprocessors: list[str] = Field(default_factory=list)
    available_classifiers: list[str] = Field(default_factory=list)
    available_postprocessors: list[str] = Field(default_factory=list)


class TagConfigSchema(BaseModel):
    """API schema representing a single HR tag configuration."""

    display_name: str = Field(..., min_length=1)
    visual_prompts: list[str] = Field(default_factory=list)
    keywords: list[str] = Field(default_factory=list)
    regex_patterns: list[str] = Field(default_factory=list)


class TagsListResponse(BaseModel):
    """Response payload returned by GET /api/tags."""

    tags: dict[str, TagConfigSchema] = Field(default_factory=dict)


class TagResponse(BaseModel):
    """Response payload returned by PUT /api/tags/{tag_id}."""

    tag_id: str
    config: TagConfigSchema
    created: bool


class TagDeleteResponse(BaseModel):
    """Response payload returned by DELETE /api/tags/{tag_id}."""

    deleted_tag_id: str
    remaining_count: int


class ExportItemRequest(BaseModel):
    """Single item entry sent to POST /api/export."""

    image_id: str = ""
    filename: str = Field(..., min_length=1)
    final_tag: str = Field(..., min_length=1)
    predicted_tag: str = ""
    confidence: float = 0.0
    needs_review: bool = False
    manual_override: bool = False
    review_reasons: list[str] = Field(default_factory=list)


class ExportRequest(BaseModel):
    """Request payload for POST /api/export."""

    format: Literal["zip_folders", "csv", "exif_zip"] = "zip_folders"
    items: list[ExportItemRequest] = Field(default_factory=list)
    separate_review_folder: bool = True
    clear_after_export: bool = True


class SessionClearResponse(BaseModel):
    """Response payload returned by DELETE /api/session/clear."""

    cleared_count: int


class ApiErrorDetail(BaseModel):
    """Structured error body inside ApiErrorEnvelope."""

    code: str
    message: str
    details: dict[str, Any] = Field(default_factory=dict)


class ApiErrorEnvelope(BaseModel):
    """Locked top-level API error wrapper."""

    error: ApiErrorDetail
