"""Tests for PipelineOrchestrator execution order, overrides, and debug thumbnails."""

from __future__ import annotations

import numpy as np
import pytest

import app.classifiers.stub  # noqa: F401
from app.core.config_loader import (
    ClassifierConfig,
    PipelineConfig,
    StepConfig,
    load_tags_config,
)
from app.core.interfaces import (
    PREPROCESSOR_REGISTRY,
    BasePreprocessor,
    PipelineContext,
    register_preprocessor,
)
from app.core.orchestrator import (
    PipelineOrchestrator,
    PipelineOverrideError,
    encode_debug_thumbnail,
)


def test_orchestrator_runs_enabled_steps_and_supports_debug_override(
    mykad_rgb: np.ndarray,
) -> None:
    """Orchestrator respects enabled flags, records timings, and honors debug/overrides."""
    try:
        @register_preprocessor("_test_prep_a")
        class PrepA(BasePreprocessor):
            def process(self, ctx: PipelineContext) -> PipelineContext:
                ctx.metadata.setdefault("executed", []).append("a")
                return ctx

        @register_preprocessor("_test_prep_b")
        class PrepB(BasePreprocessor):
            def process(self, ctx: PipelineContext) -> PipelineContext:
                ctx.metadata.setdefault("executed", []).append("b")
                return ctx

        pipeline_cfg = PipelineConfig(
            preprocessors=[
                StepConfig(name="_test_prep_a", enabled=True),
                StepConfig(name="_test_prep_b", enabled=False),
            ],
            classifier=ClassifierConfig(name="stub_classifier"),
            postprocessors=[],
        )
        tags_cfg = load_tags_config()
        orchestrator = PipelineOrchestrator(pipeline_cfg, tags_cfg)

        # Default run with debug=False
        ctx = orchestrator.run("mykad.png", mykad_rgb, debug=False)
        assert ctx.metadata["width"] == mykad_rgb.shape[1]
        assert ctx.metadata["height"] == mykad_rgb.shape[0]
        assert ctx.metadata["executed"] == ["a"]
        assert ctx.primary_tag == "IC_MyKad"
        assert ctx.final_tags == ["IC_MyKad"]
        assert [t.step_name for t in ctx.traces] == ["_test_prep_a", "stub_classifier"]
        assert all(t.duration_ms >= 0.0 for t in ctx.traces)
        assert all(t.debug_image_b64 is None for t in ctx.traces)

        # Debug run with pipeline_override enabling _test_prep_b
        override = {
            "preprocessors": [
                {"name": "_test_prep_a", "enabled": True},
                {"name": "_test_prep_b", "enabled": True},
            ]
        }
        debug_ctx = orchestrator.run(
            "mykad.png",
            mykad_rgb,
            debug=True,
            pipeline_override=override,
        )
        assert debug_ctx.metadata["executed"] == ["a", "b"]
        assert [t.step_name for t in debug_ctx.traces] == [
            "_test_prep_a",
            "_test_prep_b",
            "stub_classifier",
        ]
        prep_traces = [t for t in debug_ctx.traces if t.stage == "preprocessor"]
        assert len(prep_traces) == 2
        assert all(
            t.debug_image_b64 is not None
            and t.debug_image_b64.startswith("data:image/jpeg;base64,")
            for t in prep_traces
        )
    finally:
        PREPROCESSOR_REGISTRY.pop("_test_prep_a", None)
        PREPROCESSOR_REGISTRY.pop("_test_prep_b", None)


def test_orchestrator_raises_on_unknown_override_and_encodes_grayscale(
    mykad_rgb: np.ndarray,
) -> None:
    """Invalid/unknown overrides raise PipelineOverrideError and thumbnails handle grayscale."""
    import app.classifiers  # noqa: F401
    import app.postprocessors  # noqa: F401
    import app.preprocessors  # noqa: F401
    from app.core.config_loader import load_pipeline_config

    orchestrator = PipelineOrchestrator(load_pipeline_config(), load_tags_config())

    with pytest.raises(PipelineOverrideError) as exc_info:
        orchestrator.run(
            "mykad.png",
            mykad_rgb,
            pipeline_override={"preprocessors": [{"name": "ghost_step", "enabled": True}]},
        )
    assert exc_info.value.code == "UNKNOWN_PREPROCESSOR"

    with pytest.raises(PipelineOverrideError) as bad_schema_exc:
        orchestrator.run(
            "mykad.png",
            mykad_rgb,
            pipeline_override={"preprocessors": "not-a-list"},
        )
    assert bad_schema_exc.value.code == "INVALID_PIPELINE_OVERRIDE"

    rgb_thumb = encode_debug_thumbnail(mykad_rgb, max_side=120)
    assert rgb_thumb.startswith("data:image/jpeg;base64,")

    gray = mykad_rgb[:, :, 0]
    gray_thumb = encode_debug_thumbnail(gray, max_side=120)
    assert gray_thumb.startswith("data:image/jpeg;base64,")
