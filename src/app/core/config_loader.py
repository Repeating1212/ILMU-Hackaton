"""YAML configuration schemas, loader/saver helpers, and registry validation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field

from app.core.interfaces import (
    CLASSIFIER_REGISTRY,
    POSTPROCESSOR_REGISTRY,
    PREPROCESSOR_REGISTRY,
)

DEFAULT_CONFIG_DIR = Path(__file__).resolve().parent.parent / "config"
DEFAULT_PIPELINE_CONFIG_PATH = DEFAULT_CONFIG_DIR / "pipeline.yaml"
DEFAULT_TAGS_CONFIG_PATH = DEFAULT_CONFIG_DIR / "tags.yaml"


class StepConfig(BaseModel):
    """Configuration for a single preprocessor or post-processor step."""

    name: str = Field(..., min_length=1)
    enabled: bool = True
    params: dict[str, Any] = Field(default_factory=dict)


class ClassifierConfig(BaseModel):
    """Configuration for the Stage 2 classifier step."""

    name: str = Field(..., min_length=1)
    params: dict[str, Any] = Field(default_factory=dict)


class PipelineConfig(BaseModel):
    """Top-level 3-stage pipeline configuration."""

    preprocessors: list[StepConfig] = Field(default_factory=list)
    classifier: ClassifierConfig
    postprocessors: list[StepConfig] = Field(default_factory=list)


class TagDefinition(BaseModel):
    """Definition for a single HR document tag in tags.yaml."""

    display_name: str = Field(..., min_length=1)
    visual_prompts: list[str] = Field(default_factory=list)
    keywords: list[str] = Field(default_factory=list)
    regex_patterns: list[str] = Field(default_factory=list)


class TagsFileConfig(BaseModel):
    """Root schema for tags.yaml."""

    tags: dict[str, TagDefinition] = Field(default_factory=dict)


def _load_yaml_dict(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        loaded = yaml.safe_load(fh)
    if loaded is None:
        return {}
    if not isinstance(loaded, dict):
        raise ValueError(f"Expected YAML mapping in '{path}', got {type(loaded).__name__}.")
    return loaded


def load_pipeline_config(path: str | Path | None = None) -> PipelineConfig:
    """Load and validate pipeline.yaml into a PipelineConfig model."""
    target = Path(path) if path is not None else DEFAULT_PIPELINE_CONFIG_PATH
    raw = _load_yaml_dict(target)
    return PipelineConfig.model_validate(raw)


def load_tags_config(path: str | Path | None = None) -> TagsFileConfig:
    """Load and validate tags.yaml into a TagsFileConfig model."""
    target = Path(path) if path is not None else DEFAULT_TAGS_CONFIG_PATH
    raw = _load_yaml_dict(target)
    return TagsFileConfig.model_validate(raw)


def save_tags_config(path: str | Path, config: TagsFileConfig) -> Path:
    """Persist a validated TagsFileConfig back to a YAML file."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = config.model_dump(mode="python")
    with target.open("w", encoding="utf-8") as fh:
        yaml.safe_dump(payload, fh, sort_keys=False, allow_unicode=True)
    return target


def validate_pipeline_components(config: PipelineConfig) -> None:
    """Verify all enabled pipeline steps and the classifier exist in stage registries."""
    for step in config.preprocessors:
        if step.enabled and step.name not in PREPROCESSOR_REGISTRY:
            raise KeyError(f"Unknown preprocessor '{step.name}' in pipeline config.")

    if config.classifier.name not in CLASSIFIER_REGISTRY:
        raise KeyError(f"Unknown classifier '{config.classifier.name}' in pipeline config.")

    for step in config.postprocessors:
        if step.enabled and step.name not in POSTPROCESSOR_REGISTRY:
            raise KeyError(f"Unknown postprocessor '{step.name}' in pipeline config.")
