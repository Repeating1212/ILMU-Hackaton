"""Deterministic Step 1 stub classifier based on simple RGB color cues."""

from __future__ import annotations

from app.core.interfaces import BaseClassifier, PipelineContext, Prediction, register_classifier


@register_classifier("stub_classifier")
class StubClassifier(BaseClassifier):
    """Baseline Step 1 classifier replaced by offline OCR/VLM ensembles in Step 3."""

    _BASE_REASON = "Sprint 1 stub classifier — replace with Sprint 3 offline engines"

    def _select_heuristic_winner(self, ctx: PipelineContext) -> tuple[str, float, str]:
        img = ctx.current_rgb
        if img.ndim != 3 or img.shape[0] == 0 or img.shape[1] == 0:
            return "Bank_Statement", 0.55, "fallback default heuristic"

        r_mean = float(img[:, :, 0].mean())
        g_mean = float(img[:, :, 1].mean())
        b_mean = float(img[:, :, 2].mean())

        top_h = max(1, int(img.shape[0] * 0.25))
        top_band = img[:top_h, :, :]
        top_r = float(top_band[:, :, 0].mean())
        top_g = float(top_band[:, :, 1].mean())
        top_b = float(top_band[:, :, 2].mean())

        overall_mean = (r_mean + g_mean + b_mean) / 3.0
        channel_spread = max(r_mean, g_mean, b_mean) - min(r_mean, g_mean, b_mean)

        if b_mean > r_mean + 15.0 and b_mean > g_mean:
            return "IC_MyKad", 0.88, "blue card color cue"
        if top_r > top_b + 30.0 and top_r > top_g + 30.0:
            return "Passport", 0.86, "maroon top header color cue"
        if top_g > top_r + 25.0 and top_g > 90.0:
            return "Medical_Certificate", 0.84, "teal/green clinic header cue"
        if overall_mean > 215.0 and channel_spread < 15.0:
            return "Receipt", 0.82, "bright neutral paper cue"
        return "Bank_Statement", 0.65, "default document heuristic"

    def classify(self, ctx: PipelineContext) -> list[Prediction]:
        tags_map = getattr(self.tags_config, "tags", {}) or {}
        if not tags_map:
            return []

        preferred_tag, preferred_conf, cue_note = self._select_heuristic_winner(ctx)
        if preferred_tag not in tags_map:
            preferred_tag = next(iter(tags_map.keys()))

        other_tags = [tag for tag in tags_map if tag != preferred_tag]
        remaining_budget = max(0.0, 1.0 - preferred_conf)
        other_conf = round(remaining_budget / len(other_tags), 4) if other_tags else 0.0

        predictions: list[Prediction] = []
        for tag_key, tag_def in tags_map.items():
            display_name = getattr(tag_def, "display_name", "") or tag_key
            if tag_key == preferred_tag:
                conf = round(preferred_conf, 4)
                reasons = [self._BASE_REASON, f"Heuristic match: {cue_note}"]
            else:
                conf = other_conf
                reasons = [self._BASE_REASON]

            predictions.append(
                Prediction(
                    tag=tag_key,
                    confidence=conf,
                    source=self.name or "stub_classifier",
                    reasons=reasons,
                    display_name=display_name,
                )
            )

        predictions.sort(key=lambda item: item.confidence, reverse=True)
        return predictions
