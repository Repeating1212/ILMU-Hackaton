"""Tests for PipelineContext multi-view isolation and plugin registration decorators."""

from __future__ import annotations

import numpy as np
import pytest

from app.core.interfaces import (
    CLASSIFIER_REGISTRY,
    POSTPROCESSOR_REGISTRY,
    PREPROCESSOR_REGISTRY,
    BaseClassifier,
    BasePostprocessor,
    BasePreprocessor,
    PipelineContext,
    Prediction,
    StepTrace,
    list_registered_components,
    register_classifier,
    register_postprocessor,
    register_preprocessor,
)


def test_pipeline_context_preserves_original_rgb_and_defaults(mykad_rgb: np.ndarray) -> None:
    """Mutating current_rgb or views['ocr'] never mutates original_rgb, and defaults stay isolated."""
    snapshot = mykad_rgb.copy()
    ctx = PipelineContext(
        filename="sample_mykad.png",
        original_rgb=mykad_rgb,
        current_rgb=mykad_rgb.copy(),
    )

    # Mutate current_rgb and populate an auxiliary OCR view
    ctx.current_rgb[0, 0] = 255 - ctx.current_rgb[0, 0]
    ctx.views["ocr"] = np.zeros(mykad_rgb.shape[:2], dtype=np.uint8)

    assert np.array_equal(ctx.original_rgb, snapshot)
    assert not np.array_equal(ctx.current_rgb, ctx.original_rgb)
    assert ctx.views["ocr"].ndim == 2

    # Passing the exact same array object still isolates original_rgb via __post_init__
    aliased_ctx = PipelineContext(
        filename="aliased.png",
        original_rgb=mykad_rgb,
        current_rgb=mykad_rgb,
    )
    aliased_ctx.current_rgb[0, 0] = 0
    assert np.array_equal(aliased_ctx.original_rgb, snapshot)

    # Default fields and mutable default isolation
    pred_a = Prediction(tag="IC_MyKad", confidence=0.9, source="unit")
    pred_b = Prediction(tag="Passport", confidence=0.1, source="unit")
    pred_a.reasons.append("matched")
    assert pred_b.reasons == []
    assert pred_a.display_name == ""

    trace_a = StepTrace(step_name="step_a", stage="preprocessor", duration_ms=1.2)
    trace_b = StepTrace(step_name="step_b", stage="classifier", duration_ms=2.3)
    trace_a.notes["k"] = "v"
    assert trace_b.notes == {}
    assert trace_a.debug_image_b64 is None

    assert ctx.image_id
    assert ctx.image_id != aliased_ctx.image_id
    assert ctx.metadata == {}
    assert ctx.predictions == []
    assert ctx.final_tags == []
    assert ctx.primary_tag == ""
    assert ctx.needs_review is False
    assert ctx.traces == []
    assert ctx.debug is False


def test_register_decorators_populate_registries_and_validate_names() -> None:
    """Registration decorators populate registries, set cls.name, and enforce validation rules."""
    temp_names = ("_test_prep", "_test_clf", "_test_post")

    try:
        @register_preprocessor("_test_prep")
        class TempPreprocessor(BasePreprocessor):
            def process(self, ctx: PipelineContext) -> PipelineContext:
                return ctx

        @register_classifier("_test_clf")
        class TempClassifier(BaseClassifier):
            def classify(self, ctx: PipelineContext) -> list[Prediction]:
                return []

        @register_postprocessor("_test_post")
        class TempPostprocessor(BasePostprocessor):
            def process(self, ctx: PipelineContext) -> PipelineContext:
                return ctx

        assert PREPROCESSOR_REGISTRY["_test_prep"] is TempPreprocessor
        assert CLASSIFIER_REGISTRY["_test_clf"] is TempClassifier
        assert POSTPROCESSOR_REGISTRY["_test_post"] is TempPostprocessor
        assert TempPreprocessor.name == "_test_prep"
        assert TempClassifier.name == "_test_clf"
        assert TempPostprocessor.name == "_test_post"

        listed = list_registered_components()
        assert "_test_prep" in listed["preprocessors"]
        assert "_test_clf" in listed["classifiers"]
        assert "_test_post" in listed["postprocessors"]

        # Duplicate registration without allow_override raises ValueError
        with pytest.raises(ValueError, match="already registered"):
            @register_preprocessor("_test_prep")
            class DuplicatePreprocessor(BasePreprocessor):
                def process(self, ctx: PipelineContext) -> PipelineContext:
                    return ctx

        with pytest.raises(ValueError, match="already registered"):
            @register_classifier("_test_clf")
            class DuplicateClassifier(BaseClassifier):
                def classify(self, ctx: PipelineContext) -> list[Prediction]:
                    return []

        with pytest.raises(ValueError, match="already registered"):
            @register_postprocessor("_test_post")
            class DuplicatePostprocessor(BasePostprocessor):
                def process(self, ctx: PipelineContext) -> PipelineContext:
                    return ctx

        # allow_override=True replaces the registered class
        @register_preprocessor("_test_prep", allow_override=True)
        class OverridePreprocessor(BasePreprocessor):
            def process(self, ctx: PipelineContext) -> PipelineContext:
                return ctx

        assert PREPROCESSOR_REGISTRY["_test_prep"] is OverridePreprocessor

        # Empty or whitespace names raise ValueError
        for bad_name in ("", "   "):
            with pytest.raises(ValueError, match="non-empty"):
                register_preprocessor(bad_name)
            with pytest.raises(ValueError, match="non-empty"):
                register_classifier(bad_name)
            with pytest.raises(ValueError, match="non-empty"):
                register_postprocessor(bad_name)

        # Wrong base class raises TypeError
        with pytest.raises(TypeError, match="BasePreprocessor"):
            @register_preprocessor("_test_wrong_base")
            class NotAPreprocessor:
                pass
    finally:
        PREPROCESSOR_REGISTRY.pop(temp_names[0], None)
        PREPROCESSOR_REGISTRY.pop("_test_wrong_base", None)
        CLASSIFIER_REGISTRY.pop(temp_names[1], None)
        POSTPROCESSOR_REGISTRY.pop(temp_names[2], None)
