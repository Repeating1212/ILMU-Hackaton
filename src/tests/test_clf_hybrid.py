"""Tests for HybridEnsembleClassifier weighted fusion and dynamic fallback modes."""

from __future__ import annotations

import numpy as np

from app.classifiers.hybrid import HybridEnsembleClassifier
from app.core.config_loader import load_tags_config
from app.core.interfaces import BaseClassifier, PipelineContext, Prediction


class _StubSubClassifier(BaseClassifier):
    """Controllable mock sub-classifier writing metadata and returning fixed scores."""

    def __init__(
        self,
        tags_config,
        scores: dict[str, float],
        metadata_updates: dict | None = None,
        reasons_map: dict[str, list[str]] | None = None,
    ) -> None:
        super().__init__(tags_config)
        self.scores = scores
        self.metadata_updates = dict(metadata_updates or {})
        self.reasons_map = dict(reasons_map or {})

    def classify(self, ctx: PipelineContext) -> list[Prediction]:
        ctx.metadata.update(self.metadata_updates)
        preds = [
            Prediction(
                tag=tag_key,
                confidence=float(self.scores.get(tag_key, 0.0)),
                source="mock_sub",
                reasons=list(self.reasons_map.get(tag_key, [])),
                display_name=tag_def.display_name,
            )
            for tag_key, tag_def in self.tags_config.tags.items()
        ]
        preds.sort(key=lambda item: item.confidence, reverse=True)
        return preds


def test_hybrid_ensemble_fuses_scores_and_applies_regex_boost(mykad_rgb: np.ndarray) -> None:
    """When both OCR and Visual are active, hybrid fuses scores and applies regex boost."""
    tags_cfg = load_tags_config()
    ocr_mock = _StubSubClassifier(
        tags_cfg,
        scores={"IC_MyKad": 0.90, "Passport": 0.10, "Receipt": 0.0, "Medical_Certificate": 0.0, "Bank_Statement": 0.0},
        metadata_updates={
            "ocr_available": True,
            "ocr_text": "KAD PENGENALAN MYKAD",
            "ocr_regex_hits": {"IC_MyKad": 1},
        },
        reasons_map={"IC_MyKad": ["Matched keywords: KAD PENGENALAN, MYKAD"]},
    )
    vis_mock = _StubSubClassifier(
        tags_cfg,
        scores={"IC_MyKad": 0.65, "Passport": 0.20, "Receipt": 0.05, "Medical_Certificate": 0.05, "Bank_Statement": 0.05},
        metadata_updates={"clip_available": True},
        reasons_map={"IC_MyKad": ["Visual similarity (ViT-B-32): cosine=0.310, prob=0.65"]},
    )

    ensemble = HybridEnsembleClassifier(
        tags_cfg,
        ocr_weight=0.55,
        visual_weight=0.45,
        regex_boost=0.25,
        ocr_classifier=ocr_mock,
        visual_classifier=vis_mock,
    )
    ctx = PipelineContext("mykad.png", mykad_rgb.copy(), mykad_rgb.copy())
    preds = ensemble.classify(ctx)

    assert ctx.metadata["ensemble_weights"] == {"ocr": 0.55, "visual": 0.45}
    assert preds[0].tag == "IC_MyKad"
    # 0.55*0.90 + 0.45*0.65 + 0.25 = 0.495 + 0.2925 + 0.25 = 1.0375 -> capped at 0.99
    assert preds[0].confidence == 0.99
    joined = " ".join(preds[0].reasons)
    assert "regex boost" in joined.lower()
    assert "KAD PENGENALAN" in joined
    assert "ViT-B-32" in joined


def test_hybrid_ensemble_dynamic_fallbacks_when_one_or_both_branches_inactive(
    mykad_rgb: np.ndarray,
) -> None:
    """Ensemble dynamically shifts to 100% Visual, 100% OCR, or low-confidence fallback."""
    tags_cfg = load_tags_config()

    # Case 1: OCR found no text (e.g., blurry image) -> 100% Visual
    no_ocr = _StubSubClassifier(
        tags_cfg,
        scores={k: 0.0 for k in tags_cfg.tags},
        metadata_updates={"ocr_available": True, "ocr_text": "", "ocr_regex_hits": {}},
    )
    vis_ok = _StubSubClassifier(
        tags_cfg,
        scores={"IC_MyKad": 0.72, "Passport": 0.14, "Receipt": 0.05, "Medical_Certificate": 0.05, "Bank_Statement": 0.04},
        metadata_updates={"clip_available": True},
    )
    vis_only = HybridEnsembleClassifier(tags_cfg, ocr_classifier=no_ocr, visual_classifier=vis_ok)
    ctx1 = PipelineContext("blurry.png", mykad_rgb.copy(), mykad_rgb.copy())
    p1 = vis_only.classify(ctx1)
    assert ctx1.metadata["ensemble_weights"] == {"ocr": 0.0, "visual": 1.0}
    assert p1[0].tag == "IC_MyKad"
    assert p1[0].confidence == 0.72

    # Case 2: CLIP unavailable offline -> 100% OCR
    ocr_ok = _StubSubClassifier(
        tags_cfg,
        scores={"Receipt": 0.95, "IC_MyKad": 0.0, "Passport": 0.0, "Medical_Certificate": 0.0, "Bank_Statement": 0.0},
        metadata_updates={"ocr_available": True, "ocr_text": "TAX INVOICE RM 20.67", "ocr_regex_hits": {"Receipt": 1}},
    )
    no_clip = _StubSubClassifier(
        tags_cfg,
        scores={k: 0.2 for k in tags_cfg.tags},
        metadata_updates={"clip_available": False},
    )
    ocr_only = HybridEnsembleClassifier(tags_cfg, regex_boost=0.25, ocr_classifier=ocr_ok, visual_classifier=no_clip)
    ctx2 = PipelineContext("receipt.png", mykad_rgb.copy(), mykad_rgb.copy())
    p2 = ocr_only.classify(ctx2)
    assert ctx2.metadata["ensemble_weights"] == {"ocr": 1.0, "visual": 0.0}
    assert p2[0].tag == "Receipt"

    # Case 3: Neither branch active -> safe uniform low confidence
    both_off = HybridEnsembleClassifier(tags_cfg, ocr_classifier=no_ocr, visual_classifier=no_clip)
    ctx3 = PipelineContext("blank.png", mykad_rgb.copy(), mykad_rgb.copy())
    p3 = both_off.classify(ctx3)
    assert ctx3.metadata["ensemble_weights"] == {"ocr": 0.0, "visual": 0.0}
    assert all(p.confidence <= 0.20 for p in p3)
