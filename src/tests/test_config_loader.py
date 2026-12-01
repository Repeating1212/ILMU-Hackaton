"""Tests for YAML configuration loading, saving, and registry validation."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

import app.classifiers  # noqa: F401
import app.postprocessors  # noqa: F401
import app.preprocessors  # noqa: F401
from app.core.config_loader import (
    TagDefinition,
    load_pipeline_config,
    load_tags_config,
    save_tags_config,
    validate_pipeline_components,
)


def test_default_yaml_configs_load_and_validate() -> None:
    """Default pipeline.yaml and tags.yaml load cleanly and pass component validation."""
    pipeline_cfg = load_pipeline_config()
    tags_cfg = load_tags_config()

    expected_preprocessors = [
        "exif_orient",
        "resize_normalize",
        "quality_check",
        "document_crop",
        "deskew",
        "denoise",
        "illumination_glare_fix",
        "clahe_contrast",
        "ocr_binarize",
    ]
    assert [step.name for step in pipeline_cfg.preprocessors] == expected_preprocessors
    assert all(step.enabled for step in pipeline_cfg.preprocessors)
    assert pipeline_cfg.classifier.name == "hybrid_ensemble"
    assert [step.name for step in pipeline_cfg.postprocessors] == [
        "tag_selector",
        "confidence_gate",
    ]

    expected_tags = {
        "IC_MyKad",
        "Passport",
        "Receipt",
        "Medical_Certificate",
        "Bank_Statement",
    }
    assert expected_tags.issubset(set(tags_cfg.tags.keys()))
    validate_pipeline_components(pipeline_cfg)


def test_invalid_yaml_and_unknown_component_raise_errors(tmp_path: Path) -> None:
    """Missing required fields raise ValidationError and unknown enabled plugins raise KeyError."""
    bad_pipeline_path = tmp_path / "missing_classifier.yaml"
    bad_pipeline_path.write_text("preprocessors: []\npostprocessors: []\n", encoding="utf-8")

    with pytest.raises(ValidationError):
        load_pipeline_config(bad_pipeline_path)

    unknown_prep_path = tmp_path / "unknown_preprocessor.yaml"
    unknown_prep_path.write_text(
        (
            "preprocessors:\n"
            "  - name: does_not_exist\n"
            "    enabled: true\n"
            "classifier:\n"
            "  name: stub_classifier\n"
        ),
        encoding="utf-8",
    )
    unknown_prep_cfg = load_pipeline_config(unknown_prep_path)
    with pytest.raises(KeyError, match="does_not_exist"):
        validate_pipeline_components(unknown_prep_cfg)

    unknown_clf_path = tmp_path / "unknown_classifier.yaml"
    unknown_clf_path.write_text(
        (
            "preprocessors: []\n"
            "classifier:\n"
            "  name: missing_classifier\n"
        ),
        encoding="utf-8",
    )
    unknown_clf_cfg = load_pipeline_config(unknown_clf_path)
    with pytest.raises(KeyError, match="missing_classifier"):
        validate_pipeline_components(unknown_clf_cfg)

    disabled_unknown_path = tmp_path / "disabled_unknown.yaml"
    disabled_unknown_path.write_text(
        (
            "preprocessors:\n"
            "  - name: disabled_future_step\n"
            "    enabled: false\n"
            "classifier:\n"
            "  name: stub_classifier\n"
        ),
        encoding="utf-8",
    )
    disabled_cfg = load_pipeline_config(disabled_unknown_path)
    validate_pipeline_components(disabled_cfg)


def test_save_and_load_tags_config_roundtrip(tmp_path: Path) -> None:
    """save_tags_config writes YAML that load_tags_config reloads identically."""
    tags_cfg = load_tags_config()
    tags_cfg.tags["Offer_Letter"] = TagDefinition(
        display_name="Employment Offer Letter",
        visual_prompts=["a formal company job offer letter"],
        keywords=["OFFER LETTER", "SALARY", "COMMENCEMENT DATE"],
        regex_patterns=[r"\bOFFER\s+OF\s+EMPLOYMENT\b"],
    )

    out_path = tmp_path / "nested" / "tags_roundtrip.yaml"
    saved_path = save_tags_config(out_path, tags_cfg)
    assert saved_path == out_path
    assert out_path.exists()

    reloaded = load_tags_config(out_path)
    assert reloaded.model_dump() == tags_cfg.model_dump()
