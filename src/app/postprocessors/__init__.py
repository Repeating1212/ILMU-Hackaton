"""Stage 3 post-processor package exporting all built-in plugins."""

from __future__ import annotations

from app.postprocessors import confidence_gate, tag_selector

__all__ = [
    "tag_selector",
    "confidence_gate",
    "register_all_postprocessors",
]


def register_all_postprocessors() -> None:
    """Ensure all Stage 3 post-processor modules are imported and registered."""
    _ = (tag_selector, confidence_gate)
