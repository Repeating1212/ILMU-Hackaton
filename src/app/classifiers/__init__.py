"""Stage 2 classifier package exporting all built-in offline classifier plugins."""

from __future__ import annotations

from app.classifiers import clip_zeroshot, hybrid, ocr_keyword, ollama_vlm, stub

__all__ = [
    "stub",
    "ocr_keyword",
    "clip_zeroshot",
    "hybrid",
    "ollama_vlm",
    "register_all_classifiers",
]


def register_all_classifiers() -> None:
    """Ensure all Stage 2 classifier modules are imported and registered."""
    _ = (
        stub,
        ocr_keyword,
        clip_zeroshot,
        hybrid,
        ollama_vlm,
    )
