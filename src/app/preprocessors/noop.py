"""Built-in passthrough preprocessor used as the Step 1 baseline stage."""

from __future__ import annotations

from app.core.interfaces import BasePreprocessor, PipelineContext, register_preprocessor


@register_preprocessor("passthrough")
class PassthroughPreprocessor(BasePreprocessor):
    """No-op Stage 1 preprocessor that records execution without altering image buffers."""

    def process(self, ctx: PipelineContext) -> PipelineContext:
        ctx.metadata["passthrough"] = True
        return ctx
