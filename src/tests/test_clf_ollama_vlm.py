"""Tests for OllamaVlmClassifier local loopback guard, JSON parsing, and fallbacks."""

from __future__ import annotations

import numpy as np

from app.classifiers.ollama_vlm import OllamaVlmClassifier
from app.core.config_loader import load_tags_config
from app.core.interfaces import PipelineContext


def test_ollama_vlm_parses_local_response_and_blocks_non_local_urls(
    mykad_rgb: np.ndarray,
) -> None:
    """ollama_vlm parses valid fenced JSON from local daemon and blocks external hosts."""
    tags_cfg = load_tags_config()
    captured: list[str] = []

    def mock_http(url: str, payload: dict, timeout_s: float) -> dict:
        captured.append(url)
        return {
            "response": '```json\n{"tag": "IC_MyKad", "confidence": 0.91, "reason": "Blue Malaysian ID layout"}\n```'
        }

    clf = OllamaVlmClassifier(
        tags_cfg,
        base_url="http://127.0.0.1:11434",
        model="llava:7b",
        http_client=mock_http,
    )
    ctx = PipelineContext("mykad.png", mykad_rgb.copy(), mykad_rgb.copy())
    preds = clf.classify(ctx)

    assert captured == ["http://127.0.0.1:11434/api/generate"]
    assert ctx.metadata["ollama_available"] is True
    assert preds[0].tag == "IC_MyKad"
    assert preds[0].confidence == 0.91
    assert "Blue Malaysian ID layout" in preds[0].reasons[0]

    # External URL must be blocked without invoking http_client in local_offline mode
    ext_calls: list[str] = []

    def forbidden_http(url: str, payload: dict, timeout_s: float) -> dict:
        ext_calls.append(url)
        return {}

    ext_clf = OllamaVlmClassifier(
        tags_cfg,
        base_url="https://api.example.com",
        http_client=forbidden_http,
    )
    ext_ctx = PipelineContext("mykad.png", mykad_rgb.copy(), mykad_rgb.copy())
    ext_preds = ext_clf.classify(ext_ctx)

    assert ext_calls == []
    assert ext_ctx.metadata["ollama_available"] is False
    assert all(p.confidence <= 0.20 for p in ext_preds)


def test_ollama_vlm_degrades_safely_on_connection_or_json_errors(
    mykad_rgb: np.ndarray,
) -> None:
    """Connection errors or malformed VLM output return safe fallback predictions."""
    tags_cfg = load_tags_config()

    def failing_http(url: str, payload: dict, timeout_s: float) -> dict:
        raise ConnectionRefusedError("Ollama daemon not running")

    clf = OllamaVlmClassifier(tags_cfg, http_client=failing_http)
    ctx = PipelineContext("mykad.png", mykad_rgb.copy(), mykad_rgb.copy())
    preds = clf.classify(ctx)

    assert ctx.metadata["ollama_available"] is False
    assert len(preds) == len(tags_cfg.tags)
    assert all(p.confidence <= 0.20 for p in preds)

    bad_json_clf = OllamaVlmClassifier(
        tags_cfg,
        http_client=lambda u, p, t: {"response": "not json at all"},
    )
    bad_ctx = PipelineContext("mykad.png", mykad_rgb.copy(), mykad_rgb.copy())
    bad_preds = bad_json_clf.classify(bad_ctx)
    assert bad_ctx.metadata["ollama_available"] is False
    assert all(p.confidence <= 0.20 for p in bad_preds)
