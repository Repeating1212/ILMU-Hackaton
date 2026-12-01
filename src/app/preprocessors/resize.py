"""Aspect-ratio preserving resize normalization preprocessor."""

from __future__ import annotations

import cv2
import numpy as np

from app.core.interfaces import BasePreprocessor, PipelineContext, register_preprocessor


@register_preprocessor("resize_normalize")
class ResizeNormalizePreprocessor(BasePreprocessor):
    """Downscale oversized images or upscale tiny ones while preserving aspect ratio."""

    def process(self, ctx: PipelineContext) -> PipelineContext:
        img = ctx.current_rgb
        if img.ndim != 3 or img.shape[0] == 0 or img.shape[1] == 0:
            ctx.metadata["resized"] = False
            ctx.metadata["resize_scale"] = 1.0
            return ctx

        max_side = int(self.params.get("max_side", 1600))
        min_side = int(self.params.get("min_side", 0))

        h, w = int(img.shape[0]), int(img.shape[1])
        longest = max(h, w)
        shortest = min(h, w)

        scale = 1.0
        interp = cv2.INTER_AREA

        if max_side > 0 and longest > max_side:
            scale = max_side / float(longest)
            interp = cv2.INTER_AREA
        elif min_side > 0 and shortest < min_side:
            scale = min_side / float(shortest)
            interp = cv2.INTER_CUBIC

        if abs(scale - 1.0) < 1e-6:
            ctx.metadata["resized"] = False
            ctx.metadata["resize_scale"] = 1.0
            ctx.metadata["width"] = w
            ctx.metadata["height"] = h
            return ctx

        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))
        resized_img = cv2.resize(img, (new_w, new_h), interpolation=interp)

        ctx.current_rgb = np.ascontiguousarray(resized_img, dtype=np.uint8)
        ctx.metadata["resized"] = True
        ctx.metadata["resize_scale"] = round(scale, 4)
        ctx.metadata["width"] = new_w
        ctx.metadata["height"] = new_h
        return ctx
