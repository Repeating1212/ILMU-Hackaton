"""Non-destructive image quality assessment preprocessor."""

from __future__ import annotations

import cv2
import numpy as np

from app.core.interfaces import BasePreprocessor, PipelineContext, register_preprocessor


@register_preprocessor("quality_check")
class QualityCheckPreprocessor(BasePreprocessor):
    """Measure blur, brightness, and specular glare without modifying pixel buffers."""

    def process(self, ctx: PipelineContext) -> PipelineContext:
        img = ctx.current_rgb
        if img.ndim != 3 or img.shape[0] == 0 or img.shape[1] == 0:
            ctx.metadata["blur_score"] = 0.0
            ctx.metadata["is_blurry"] = True
            ctx.metadata["brightness"] = 0.0
            ctx.metadata["is_dark"] = True
            ctx.metadata["glare_ratio"] = 0.0
            ctx.metadata["is_overexposed"] = False
            ctx.metadata["quality_flags"] = ["empty_image"]
            return ctx

        blur_threshold = float(self.params.get("blur_threshold", 80.0))
        dark_threshold = float(self.params.get("dark_threshold", 55.0))
        glare_pixel_threshold = int(self.params.get("glare_pixel_threshold", 245))
        glare_ratio_threshold = float(self.params.get("glare_ratio_threshold", 0.08))
        flag_needs_review = bool(self.params.get("flag_needs_review", False))

        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        brightness = float(gray.mean())
        glare_ratio = float(np.mean(gray >= glare_pixel_threshold))

        is_blurry = blur_score < blur_threshold
        is_dark = brightness < dark_threshold
        is_overexposed = glare_ratio >= glare_ratio_threshold

        flags: list[str] = []
        if is_blurry:
            flags.append("blurry")
        if is_dark:
            flags.append("too_dark")
        if is_overexposed:
            flags.append("high_glare")

        ctx.metadata["blur_score"] = round(blur_score, 3)
        ctx.metadata["is_blurry"] = is_blurry
        ctx.metadata["brightness"] = round(brightness, 3)
        ctx.metadata["is_dark"] = is_dark
        ctx.metadata["glare_ratio"] = round(glare_ratio, 4)
        ctx.metadata["is_overexposed"] = is_overexposed
        ctx.metadata["quality_flags"] = flags

        if flag_needs_review and flags:
            ctx.needs_review = True

        return ctx
