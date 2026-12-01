"""Core pipeline data contracts, abstract stage interfaces, and plugin registries."""

from __future__ import annotations

import uuid
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, TypeVar

import numpy as np


@dataclass
class Prediction:
    """Single tag prediction produced by a classifier or ensemble."""

    tag: str
    confidence: float
    source: str
    reasons: list[str] = field(default_factory=list)
    display_name: str = ""


@dataclass
class StepTrace:
    """Execution timing and optional debug thumbnail for one pipeline step."""

    step_name: str
    stage: str
    duration_ms: float
    notes: dict[str, Any] = field(default_factory=dict)
    debug_image_b64: str | None = None


@dataclass
class PipelineContext:
    """Shared multi-view state passed across preprocessors, classifier, and post-processors."""

    filename: str
    original_rgb: np.ndarray
    current_rgb: np.ndarray
    image_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    views: dict[str, np.ndarray] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    predictions: list[Prediction] = field(default_factory=list)
    final_tags: list[str] = field(default_factory=list)
    primary_tag: str = ""
    needs_review: bool = False
    traces: list[StepTrace] = field(default_factory=list)
    debug: bool = False

    def __post_init__(self) -> None:
        # Prevent accidental in-place edits to current_rgb from mutating original_rgb.
        if self.original_rgb is self.current_rgb:
            self.current_rgb = self.original_rgb.copy()


class BasePreprocessor(ABC):
    """Abstract base class for Stage 1 image preprocessors."""

    name: str = ""

    def __init__(self, **params: Any) -> None:
        self.params: dict[str, Any] = dict(params)

    @abstractmethod
    def process(self, ctx: PipelineContext) -> PipelineContext:
        """Transform ctx (e.g., current_rgb, views, metadata) and return ctx."""


class BaseClassifier(ABC):
    """Abstract base class for Stage 2 document classifiers."""

    name: str = ""

    def __init__(self, tags_config: Any, **params: Any) -> None:
        self.tags_config = tags_config
        self.params: dict[str, Any] = dict(params)

    @abstractmethod
    def classify(self, ctx: PipelineContext) -> list[Prediction]:
        """Classify the document represented in ctx and return ranked predictions."""


class BasePostprocessor(ABC):
    """Abstract base class for Stage 3 post-processors."""

    name: str = ""

    def __init__(self, **params: Any) -> None:
        self.params: dict[str, Any] = dict(params)

    @abstractmethod
    def process(self, ctx: PipelineContext) -> PipelineContext:
        """Refine predictions/tags on ctx (e.g., gating, selection) and return ctx."""


PREPROCESSOR_REGISTRY: dict[str, type[BasePreprocessor]] = {}
CLASSIFIER_REGISTRY: dict[str, type[BaseClassifier]] = {}
POSTPROCESSOR_REGISTRY: dict[str, type[BasePostprocessor]] = {}

TComponent = TypeVar("TComponent")


def _register_component(
    registry: dict[str, type[TComponent]],
    expected_base: type[TComponent],
    name: str,
    allow_override: bool = False,
) -> Callable[[type[TComponent]], type[TComponent]]:
    """Shared decorator builder validating component names, inheritance, and duplicates."""
    if not isinstance(name, str) or not name.strip():
        raise ValueError("Component registration name must be a non-empty string.")
    clean_name = name.strip()

    def decorator(cls: type[TComponent]) -> type[TComponent]:
        if not isinstance(cls, type) or not issubclass(cls, expected_base):
            raise TypeError(
                f"Registered class '{cls}' must inherit from {expected_base.__name__}."
            )
        if clean_name in registry and not allow_override:
            raise ValueError(
                f"Component '{clean_name}' is already registered in {expected_base.__name__} registry."
            )
        cls.name = clean_name  # type: ignore[attr-defined]
        registry[clean_name] = cls
        return cls

    return decorator


def register_preprocessor(
    name: str,
    allow_override: bool = False,
) -> Callable[[type[BasePreprocessor]], type[BasePreprocessor]]:
    """Register a Stage 1 preprocessor class under the given plugin name."""
    return _register_component(PREPROCESSOR_REGISTRY, BasePreprocessor, name, allow_override)


def register_classifier(
    name: str,
    allow_override: bool = False,
) -> Callable[[type[BaseClassifier]], type[BaseClassifier]]:
    """Register a Stage 2 classifier class under the given plugin name."""
    return _register_component(CLASSIFIER_REGISTRY, BaseClassifier, name, allow_override)


def register_postprocessor(
    name: str,
    allow_override: bool = False,
) -> Callable[[type[BasePostprocessor]], type[BasePostprocessor]]:
    """Register a Stage 3 post-processor class under the given plugin name."""
    return _register_component(POSTPROCESSOR_REGISTRY, BasePostprocessor, name, allow_override)


def list_registered_components() -> dict[str, list[str]]:
    """Return sorted registered plugin names for all three pipeline stages."""
    return {
        "preprocessors": sorted(PREPROCESSOR_REGISTRY.keys()),
        "classifiers": sorted(CLASSIFIER_REGISTRY.keys()),
        "postprocessors": sorted(POSTPROCESSOR_REGISTRY.keys()),
    }
