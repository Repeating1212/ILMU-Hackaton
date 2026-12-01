"""Tests for ClipZeroShotClassifier (mocked unit tests + real offline cached CLIP)."""

from __future__ import annotations

import numpy as np
import pytest

from app.classifiers.clip_zeroshot import ClipZeroShotClassifier
from app.core.config_loader import load_tags_config
from app.core.interfaces import PipelineContext


class _MockClipBackend:
    """Mock visual backend verifying color input shape and returning deterministic cosine sims."""

    def __init__(self, sims_by_tag: dict[str, float]) -> None:
        self.sims_by_tag = sims_by_tag
        self.seen_shapes: list[tuple[int, ...]] = []

    def predict_similarities(self, image_rgb: np.ndarray, tags_config) -> dict[str, float]:
        self.seen_shapes.append(image_rgb.shape)
        return dict(self.sims_by_tag)


class _FailingClipBackend:
    def predict_similarities(self, image_rgb: np.ndarray, tags_config) -> dict[str, float]:
        raise FileNotFoundError("Cached model weights missing in offline mode")


def test_clip_zeroshot_uses_current_rgb_and_calibrates_probabilities(
    mykad_rgb: np.ndarray,
) -> None:
    """clip_zeroshot reads color current_rgb (never 2D ocr view) and ranks highest similarity #1."""
    tags_cfg = load_tags_config()
    mock_backend = _MockClipBackend(
        {
            "IC_MyKad": 0.34,
            "Passport": 0.21,
            "Receipt": 0.16,
            "Medical_Certificate": 0.18,
            "Bank_Statement": 0.19,
        }
    )
    clf = ClipZeroShotClassifier(tags_cfg, backend=mock_backend, logit_scale=25.0)
    ctx = PipelineContext(
        filename="mykad.png",
        original_rgb=mykad_rgb.copy(),
        current_rgb=mykad_rgb.copy(),
        views={"ocr": np.zeros(mykad_rgb.shape[:2], dtype=np.uint8)},
    )

    preds = clf.classify(ctx)
    assert ctx.metadata["clip_available"] is True
    assert mock_backend.seen_shapes == [mykad_rgb.shape]
    assert preds[0].tag == "IC_MyKad"
    assert preds[0].confidence > preds[1].confidence
    assert abs(sum(p.confidence for p in preds) - 1.0) < 0.02
    assert "cosine=0.340" in preds[0].reasons[0]


def test_clip_zeroshot_degrades_safely_when_offline_cache_missing(
    mykad_rgb: np.ndarray,
) -> None:
    """Missing cached weights or backend errors degrade gracefully without crashing."""
    tags_cfg = load_tags_config()
    clf = ClipZeroShotClassifier(tags_cfg, backend=_FailingClipBackend())
    ctx = PipelineContext(
        filename="mykad.png",
        original_rgb=mykad_rgb.copy(),
        current_rgb=mykad_rgb.copy(),
    )

    preds = clf.classify(ctx)
    assert ctx.metadata["clip_available"] is False
    assert "clip_error" in ctx.metadata
    assert len(preds) == len(tags_cfg.tags)
    assert all("unavailable offline" in p.reasons[0].lower() for p in preds)


@pytest.mark.slow
def test_real_offline_openclip_inference_runs_with_local_cache(
    mykad_rgb: np.ndarray,
    receipt_rgb: np.ndarray,
) -> None:
    """Real cached ViT-B-32 OpenCLIP runs strictly offline (local_files_only=True)."""
    tags_cfg = load_tags_config()
    clf = ClipZeroShotClassifier(
        tags_cfg,
        model_name="ViT-B-32",
        pretrained="laion2b_s34b_b79k",
        device="cpu",
        local_files_only=True,
    )

    for fname, img in (("mykad.png", mykad_rgb), ("receipt.png", receipt_rgb)):
        ctx = PipelineContext(
            filename=fname,
            original_rgb=img.copy(),
            current_rgb=img.copy(),
        )
        preds = clf.classify(ctx)
        assert ctx.metadata["clip_available"] is True
        assert len(preds) == len(tags_cfg.tags)
        assert abs(sum(p.confidence for p in preds) - 1.0) < 0.02
        assert preds[0].confidence >= preds[-1].confidence
