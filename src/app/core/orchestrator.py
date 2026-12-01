"""3-stage pipeline orchestrator, live override resolution, and debug thumbnail tracer."""

from __future__ import annotations

import base64
import time
from io import BytesIO
from typing import Any

import numpy as np
from PIL import Image
from pydantic import ValidationError

from app.core.config_loader import (
    PipelineConfig,
    TagsFileConfig,
    validate_pipeline_components,
)
from app.core.interfaces import (
    CLASSIFIER_REGISTRY,
    POSTPROCESSOR_REGISTRY,
    PREPROCESSOR_REGISTRY,
    BaseClassifier,
    PipelineContext,
    StepTrace,
)


class PipelineOverrideError(Exception):
    """Raised when a per-request pipeline_override is malformed or names an unknown plugin."""

    def __init__(
        self,
        code: str,
        message: str,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.details: dict[str, Any] = dict(details or {})


def encode_debug_thumbnail(img: np.ndarray, max_side: int = 480) -> str:
    """Encode an RGB or 2D grayscale image as a resized base64 JPEG data URL."""
    if not isinstance(img, np.ndarray) or img.size == 0:
        raise ValueError("Cannot encode empty image array.")

    arr = np.asarray(img, dtype=np.uint8)
    if arr.ndim == 2:
        pil_img = Image.fromarray(arr, mode="L").convert("RGB")
    elif arr.ndim == 3 and arr.shape[2] == 3:
        pil_img = Image.fromarray(arr, mode="RGB")
    elif arr.ndim == 3 and arr.shape[2] == 1:
        pil_img = Image.fromarray(arr[:, :, 0], mode="L").convert("RGB")
    else:
        raise ValueError(f"Unsupported image shape for debug thumbnail: {arr.shape}")

    width, height = pil_img.size
    longest = max(width, height)
    if max_side > 0 and longest > max_side:
        scale = max_side / float(longest)
        new_size = (max(1, int(round(width * scale))), max(1, int(round(height * scale))))
        pil_img = pil_img.resize(new_size, Image.Resampling.LANCZOS)

    buf = BytesIO()
    pil_img.save(buf, format="JPEG", quality=80)
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


class PipelineOrchestrator:
    """Executes Stage 1 preprocessors, Stage 2 classifier, and Stage 3 post-processors."""

    def __init__(self, pipeline_cfg: PipelineConfig, tags_cfg: TagsFileConfig) -> None:
        validate_pipeline_components(pipeline_cfg)
        self.pipeline_cfg = pipeline_cfg
        self.tags_cfg = tags_cfg
        self._default_classifier: BaseClassifier = self._build_classifier(pipeline_cfg)

    def _build_classifier(self, cfg: PipelineConfig) -> BaseClassifier:
        clf_cls = CLASSIFIER_REGISTRY[cfg.classifier.name]
        return clf_cls(self.tags_cfg, **cfg.classifier.params)

    def _resolve_pipeline_config(
        self,
        pipeline_override: dict[str, Any] | None,
    ) -> PipelineConfig:
        if pipeline_override is None:
            return self.pipeline_cfg
        if not isinstance(pipeline_override, dict):
            raise PipelineOverrideError(
                code="INVALID_PIPELINE_OVERRIDE",
                message="pipeline_override must be a JSON object.",
                details={"received_type": type(pipeline_override).__name__},
            )

        merged = self.pipeline_cfg.model_dump(mode="python")
        merged.update(pipeline_override)

        try:
            resolved = PipelineConfig.model_validate(merged)
        except ValidationError as exc:
            raise PipelineOverrideError(
                code="INVALID_PIPELINE_OVERRIDE",
                message="Invalid pipeline_override schema.",
                details={"errors": exc.errors()},
            ) from exc

        for step in resolved.preprocessors:
            if step.enabled and step.name not in PREPROCESSOR_REGISTRY:
                raise PipelineOverrideError(
                    code="UNKNOWN_PREPROCESSOR",
                    message=f"Unknown preprocessor '{step.name}' in pipeline_override.",
                    details={"step_name": step.name},
                )

        if resolved.classifier.name not in CLASSIFIER_REGISTRY:
            raise PipelineOverrideError(
                code="UNKNOWN_CLASSIFIER",
                message=f"Unknown classifier '{resolved.classifier.name}' in pipeline_override.",
                details={"classifier_name": resolved.classifier.name},
            )

        for step in resolved.postprocessors:
            if step.enabled and step.name not in POSTPROCESSOR_REGISTRY:
                raise PipelineOverrideError(
                    code="UNKNOWN_POSTPROCESSOR",
                    message=f"Unknown postprocessor '{step.name}' in pipeline_override.",
                    details={"step_name": step.name},
                )

        return resolved

    def run(
        self,
        filename: str,
        image_rgb: np.ndarray,
        debug: bool = False,
        pipeline_override: dict[str, Any] | None = None,
        initial_metadata: dict[str, Any] | None = None,
    ) -> PipelineContext:
        """Run the full 3-stage pipeline on a single RGB image and return its context."""
        cfg = self._resolve_pipeline_config(pipeline_override)

        height, width = int(image_rgb.shape[0]), int(image_rgb.shape[1])
        metadata = {**(initial_metadata or {}), "width": width, "height": height}
        ctx = PipelineContext(
            filename=filename,
            original_rgb=image_rgb.copy(),
            current_rgb=image_rgb.copy(),
            metadata=metadata,
            debug=debug,
        )

        # Stage 1: Preprocessors
        for step in cfg.preprocessors:
            if not step.enabled:
                continue
            prep_cls = PREPROCESSOR_REGISTRY[step.name]
            prep = prep_cls(**step.params)
            t0 = time.perf_counter()
            ctx = prep.process(ctx)
            duration_ms = round((time.perf_counter() - t0) * 1000.0, 3)

            debug_b64: str | None = None
            if debug:
                thumb_src = (
                    ctx.views["ocr"]
                    if step.name == "ocr_binarize" and "ocr" in ctx.views
                    else ctx.current_rgb
                )
                debug_b64 = encode_debug_thumbnail(thumb_src)

            ctx.traces.append(
                StepTrace(
                    step_name=step.name,
                    stage="preprocessor",
                    duration_ms=duration_ms,
                    notes={"params": dict(step.params)},
                    debug_image_b64=debug_b64,
                )
            )

        # Stage 2: Classifier
        if cfg.classifier == self.pipeline_cfg.classifier:
            classifier = self._default_classifier
        else:
            classifier = self._build_classifier(cfg)

        t0 = time.perf_counter()
        predictions = classifier.classify(ctx)
        duration_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        for pred in predictions:
            if not pred.display_name and pred.tag in self.tags_cfg.tags:
                pred.display_name = self.tags_cfg.tags[pred.tag].display_name
        predictions.sort(key=lambda item: item.confidence, reverse=True)
        ctx.predictions = predictions

        ctx.traces.append(
            StepTrace(
                step_name=cfg.classifier.name,
                stage="classifier",
                duration_ms=duration_ms,
                notes={"predictions_count": len(predictions)},
                debug_image_b64=None,
            )
        )

        # Stage 3: Post-processors
        for step in cfg.postprocessors:
            if not step.enabled:
                continue
            post_cls = POSTPROCESSOR_REGISTRY[step.name]
            post = post_cls(**step.params)
            t0 = time.perf_counter()
            ctx = post.process(ctx)
            duration_ms = round((time.perf_counter() - t0) * 1000.0, 3)

            ctx.traces.append(
                StepTrace(
                    step_name=step.name,
                    stage="postprocessor",
                    duration_ms=duration_ms,
                    notes={"params": dict(step.params)},
                    debug_image_b64=None,
                )
            )

        if ctx.predictions:
            if not ctx.primary_tag:
                ctx.primary_tag = ctx.predictions[0].tag
            if not ctx.final_tags:
                ctx.final_tags = [ctx.primary_tag]

        return ctx
