"""Hybrid weighted ensemble combining offline RapidOCR rules and OpenCLIP visual scores."""

from __future__ import annotations

from typing import Any

from app.classifiers.clip_zeroshot import ClipZeroShotClassifier
from app.classifiers.ocr_keyword import OcrKeywordClassifier
from app.core.interfaces import BaseClassifier, PipelineContext, Prediction, register_classifier


@register_classifier("hybrid_ensemble")
class HybridEnsembleClassifier(BaseClassifier):
    """Fuse OCR keyword/regex scores with zero-shot visual similarity and dynamic fallbacks."""

    def _get_subclassifiers(self) -> tuple[BaseClassifier, BaseClassifier]:
        ocr_clf = self.params.get("ocr_classifier")
        if ocr_clf is None:
            ocr_params = dict(self.params.get("ocr_params") or {})
            ocr_clf = OcrKeywordClassifier(self.tags_config, **ocr_params)

        visual_clf = self.params.get("visual_classifier")
        if visual_clf is None:
            visual_params = dict(self.params.get("visual_params") or {})
            visual_clf = ClipZeroShotClassifier(self.tags_config, **visual_params)

        return ocr_clf, visual_clf

    def classify(self, ctx: PipelineContext) -> list[Prediction]:
        tags_map = getattr(self.tags_config, "tags", {}) or {}
        if not tags_map:
            return []

        ocr_weight = max(0.0, float(self.params.get("ocr_weight", 0.55)))
        visual_weight = max(0.0, float(self.params.get("visual_weight", 0.45)))
        regex_boost = max(0.0, float(self.params.get("regex_boost", 0.25)))

        ocr_clf, visual_clf = self._get_subclassifiers()

        ocr_preds_map: dict[str, Prediction] = {}
        try:
            for pred in ocr_clf.classify(ctx):
                ocr_preds_map[pred.tag] = pred
        except Exception as exc:
            ctx.metadata["ocr_available"] = False
            ctx.metadata["ocr_error"] = str(exc)

        visual_preds_map: dict[str, Prediction] = {}
        try:
            for pred in visual_clf.classify(ctx):
                visual_preds_map[pred.tag] = pred
        except Exception as exc:
            ctx.metadata["clip_available"] = False
            ctx.metadata["clip_error"] = str(exc)

        max_ocr = max((p.confidence for p in ocr_preds_map.values()), default=0.0)
        max_vis = max((p.confidence for p in visual_preds_map.values()), default=0.0)
        ocr_text = str(ctx.metadata.get("ocr_text", "")).strip()

        ocr_active = bool(ctx.metadata.get("ocr_available", True)) and (
            bool(ocr_text) or max_ocr > 0.0
        )
        visual_active = bool(ctx.metadata.get("clip_available", True)) and max_vis > 0.0

        if ocr_active and visual_active and (ocr_weight + visual_weight) > 0.0:
            total = ocr_weight + visual_weight
            w_ocr = ocr_weight / total
            w_vis = visual_weight / total
        elif ocr_active:
            w_ocr, w_vis = 1.0, 0.0
        elif visual_active:
            w_ocr, w_vis = 0.0, 1.0
        else:
            w_ocr, w_vis = 0.0, 0.0

        ctx.metadata["ensemble_weights"] = {
            "ocr": round(w_ocr, 3),
            "visual": round(w_vis, 3),
        }

        if w_ocr == 0.0 and w_vis == 0.0:
            low_conf = round(min(0.20, 1.0 / len(tags_map)), 4)
            return [
                Prediction(
                    tag=tag_key,
                    confidence=low_conf,
                    source=self.name or "hybrid_ensemble",
                    reasons=["No OCR text or visual signal detected; low-confidence fallback"],
                    display_name=getattr(tag_def, "display_name", "") or tag_key,
                )
                for tag_key, tag_def in tags_map.items()
            ]

        regex_hits_map: dict[str, int] = dict(ctx.metadata.get("ocr_regex_hits") or {})
        predictions: list[Prediction] = []

        for tag_key, tag_def in tags_map.items():
            display_name = getattr(tag_def, "display_name", "") or tag_key
            ocr_pred = ocr_preds_map.get(tag_key)
            vis_pred = visual_preds_map.get(tag_key)

            ocr_score = float(ocr_pred.confidence) if (ocr_active and ocr_pred) else 0.0
            vis_score = float(vis_pred.confidence) if (visual_active and vis_pred) else 0.0
            rx_hits = int(regex_hits_map.get(tag_key, 0)) if ocr_active else 0
            boost = regex_boost if rx_hits > 0 else 0.0

            combined = min(0.99, max(0.0, w_ocr * ocr_score + w_vis * vis_score + boost))
            reasons: list[str] = [
                f"Ensemble (ocr={ocr_score:.2f}*{w_ocr:.2f}, visual={vis_score:.2f}*{w_vis:.2f})"
            ]
            if boost > 0.0:
                reasons.append(f"Deterministic regex boost (+{boost:.2f})")
            if ocr_active and ocr_pred:
                for r in ocr_pred.reasons:
                    if not r.startswith("No OCR "):
                        reasons.append(r)
            if visual_active and vis_pred:
                reasons.extend(vis_pred.reasons[:1])

            predictions.append(
                Prediction(
                    tag=tag_key,
                    confidence=round(combined, 4),
                    source=self.name or "hybrid_ensemble",
                    reasons=reasons,
                    display_name=display_name,
                )
            )

        predictions.sort(key=lambda item: item.confidence, reverse=True)
        return predictions
