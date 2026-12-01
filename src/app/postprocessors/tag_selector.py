"""Stage 3 tag selection post-processor supporting single and multi-tag modes."""

from __future__ import annotations

from app.core.interfaces import BasePostprocessor, PipelineContext, register_postprocessor


@register_postprocessor("tag_selector")
class TagSelectorPostprocessor(BasePostprocessor):
    """Select primary_tag and final_tags from ranked classifier predictions."""

    def process(self, ctx: PipelineContext) -> PipelineContext:
        mode = str(self.params.get("mode", "single")).strip().lower()
        if mode not in {"single", "multi"}:
            mode = "single"

        max_tags = max(1, int(self.params.get("max_tags", 2)))
        secondary_threshold = float(self.params.get("secondary_threshold", 0.45))
        secondary_ratio = float(self.params.get("secondary_ratio", 0.70))
        fallback_tag = str(self.params.get("fallback_tag", "Unclassified")).strip() or "Unclassified"

        ctx.metadata["tag_selection_mode"] = mode

        if not ctx.predictions:
            ctx.primary_tag = fallback_tag
            ctx.final_tags = [fallback_tag]
            ctx.needs_review = True
            return ctx

        ranked = sorted(ctx.predictions, key=lambda item: item.confidence, reverse=True)
        ctx.predictions = ranked
        top = ranked[0]
        ctx.primary_tag = top.tag

        if mode == "single" or max_tags == 1:
            ctx.final_tags = [top.tag]
            return ctx

        selected = [top.tag]
        for candidate in ranked[1:]:
            if len(selected) >= max_tags:
                break
            if candidate.confidence >= secondary_threshold and (
                top.confidence <= 0.0 or candidate.confidence >= top.confidence * secondary_ratio
            ):
                selected.append(candidate.tag)

        ctx.final_tags = selected
        return ctx
