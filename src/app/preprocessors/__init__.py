"""Stage 1 preprocessor package exporting all built-in OpenCV/PIL plugins."""

from __future__ import annotations

from app.preprocessors import (
    contrast,
    crop,
    denoise,
    deskew,
    illumination,
    noop,
    ocr_view,
    orientation,
    quality,
    resize,
)

__all__ = [
    "noop",
    "orientation",
    "resize",
    "quality",
    "crop",
    "deskew",
    "denoise",
    "illumination",
    "contrast",
    "ocr_view",
    "register_all_preprocessors",
]


def register_all_preprocessors() -> None:
    """Ensure all Stage 1 preprocessor modules are imported and registered."""
    _ = (
        noop,
        orientation,
        resize,
        quality,
        crop,
        deskew,
        denoise,
        illumination,
        contrast,
        ocr_view,
    )
