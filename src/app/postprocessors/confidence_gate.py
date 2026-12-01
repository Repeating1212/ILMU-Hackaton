"""Stage 3 confidence and quality gate post-processor."""

from __future__ import annotations

from app.core.interfaces import BasePostprocessor, PipelineContext, register_postprocessor


@register_postprocessor("confidence_gate")
class ConfidenceGatePostprocessor(BasePostprocessor):
    """Flag low-confidence, ambiguous, or severely degraded captures for HR review."""

    def process(self, ctx: PipelineContext) -> PipelineContext:
        min_confidence = float(self.params.get("min_confidence", 0.50))
        min_margin = float(self.params.get("min_margin", 0.10))
        flag_on_blur = bool(self.params.get("flag_on_blur", True))
        flag_on_dark = bool(self.params.get("flag_on_dark", False))
        review_label = str(self.params.get("review_label", "Needs_Review")).strip() or "Needs_Review"

        review_reasons: list[str] = []
        ranked = sorted(ctx.predictions, key=lambda item: item.confidence, reverse=True)

        if not ranked:
            review_reasons.append("no_predictions")
            margin = 0.0
        else:
            top_conf = float(ranked[0].confidence)
            second_conf = float(ranked[1].confidence) if len(ranked) >= 2 else 0.0
            margin = round(max(0.0, top_conf - second_conf), 4)

            if top_conf < min_confidence:
                review_reasons.append("low_confidence")
            if len(ranked) >= 2 and margin < min_margin:
                review_reasons.append("ambiguous_margin")

        if flag_on_blur and bool(ctx.metadata.get("is_blurry", False)):
            review_reasons.append("severe_blur")
        if flag_on_dark and bool(ctx.metadata.get("is_dark", False)):
            review_reasons.append("too_dark")

        if review_reasons:
            ctx.needs_review = True

        ctx.metadata["confidence_gate_applied"] = True
        ctx.metadata["confidence_margin"] = margin
        ctx.metadata["review_reasons"] = review_reasons
        ctx.metadata["review_label"] = review_label
        return ctx
