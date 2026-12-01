"""Tests for Stage 3 post-processors: TagSelectorPostprocessor and ConfidenceGatePostprocessor."""

from __future__ import annotations

import numpy as np

from app.core.interfaces import PipelineContext, Prediction
from app.postprocessors.confidence_gate import ConfidenceGatePostprocessor
from app.postprocessors.tag_selector import TagSelectorPostprocessor


def test_tag_selector_handles_single_multi_and_empty_predictions(
    mykad_rgb: np.ndarray,
) -> None:
    """tag_selector assigns primary/final tags cleanly in single, multi, and empty modes."""
    preds = [
        Prediction(tag="Receipt", confidence=0.62, source="hybrid"),
        Prediction(tag="Bank_Statement", confidence=0.50, source="hybrid"),
        Prediction(tag="IC_MyKad", confidence=0.10, source="hybrid"),
    ]

    # Single mode
    single_ctx = PipelineContext(
        filename="receipt.png",
        original_rgb=mykad_rgb.copy(),
        current_rgb=mykad_rgb.copy(),
        predictions=list(preds),
    )
    single_out = TagSelectorPostprocessor(mode="single").process(single_ctx)
    assert single_out.primary_tag == "Receipt"
    assert single_out.final_tags == ["Receipt"]
    assert single_out.metadata["tag_selection_mode"] == "single"

    # Multi mode includes strong secondary prediction
    multi_ctx = PipelineContext(
        filename="receipt.png",
        original_rgb=mykad_rgb.copy(),
        current_rgb=mykad_rgb.copy(),
        predictions=list(preds),
    )
    multi_out = TagSelectorPostprocessor(
        mode="multi",
        max_tags=2,
        secondary_threshold=0.45,
        secondary_ratio=0.70,
    ).process(multi_ctx)
    assert multi_out.primary_tag == "Receipt"
    assert multi_out.final_tags == ["Receipt", "Bank_Statement"]

    # Empty predictions -> fallback_tag + needs_review=True
    empty_ctx = PipelineContext(
        filename="empty.png",
        original_rgb=mykad_rgb.copy(),
        current_rgb=mykad_rgb.copy(),
        predictions=[],
    )
    empty_out = TagSelectorPostprocessor(fallback_tag="Unclassified").process(empty_ctx)
    assert empty_out.primary_tag == "Unclassified"
    assert empty_out.final_tags == ["Unclassified"]
    assert empty_out.needs_review is True


def test_confidence_gate_flags_low_confidence_ambiguous_and_blurry_inputs(
    mykad_rgb: np.ndarray,
) -> None:
    """confidence_gate flags low confidence, narrow margin, and blur while passing clean docs."""
    gate = ConfidenceGatePostprocessor(
        min_confidence=0.50,
        min_margin=0.10,
        flag_on_blur=True,
    )
    snapshot = mykad_rgb.copy()

    # Clean confident prediction -> needs_review remains False
    clean_ctx = PipelineContext(
        filename="clean.png",
        original_rgb=mykad_rgb.copy(),
        current_rgb=mykad_rgb.copy(),
        predictions=[
            Prediction(tag="IC_MyKad", confidence=0.92, source="hybrid"),
            Prediction(tag="Passport", confidence=0.12, source="hybrid"),
        ],
        primary_tag="IC_MyKad",
        metadata={"is_blurry": False},
    )
    clean_out = gate.process(clean_ctx)
    assert clean_out.needs_review is False
    assert clean_out.metadata["review_reasons"] == []
    assert clean_out.metadata["confidence_margin"] == 0.80
    assert np.array_equal(clean_out.original_rgb, snapshot)

    # Low confidence + ambiguous margin + blur -> all flagged while preserving primary_tag
    flagged_ctx = PipelineContext(
        filename="blurry_ambig.png",
        original_rgb=mykad_rgb.copy(),
        current_rgb=mykad_rgb.copy(),
        predictions=[
            Prediction(tag="IC_MyKad", confidence=0.42, source="hybrid"),
            Prediction(tag="Passport", confidence=0.39, source="hybrid"),
        ],
        primary_tag="IC_MyKad",
        metadata={"is_blurry": True},
    )
    flagged_out = gate.process(flagged_ctx)
    assert flagged_out.needs_review is True
    assert flagged_out.primary_tag == "IC_MyKad"
    assert set(flagged_out.metadata["review_reasons"]) == {
        "low_confidence",
        "ambiguous_margin",
        "severe_blur",
    }
