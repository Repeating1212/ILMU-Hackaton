"""Edge-preserving denoising preprocessor."""

from __future__ import annotations

import cv2
import numpy as np

from app.core.interfaces import BasePreprocessor, PipelineContext, register_preprocessor


@register_preprocessor("denoise")
class DenoisePreprocessor(BasePreprocessor):
    """Apply configurable spatial denoising while preserving document edges and color."""

    def process(self, ctx: PipelineContext) -> PipelineContext:
        img = ctx.current_rgb
        if img.ndim != 3 or img.shape[0] < 8 or img.shape[1] < 8:
            ctx.metadata["denoise_applied"] = False
            ctx.metadata["denoise_method"] = "none"
            return ctx

        raw_method = str(self.params.get("method", "bilateral")).strip().lower()
        method = raw_method if raw_method in {"bilateral", "median", "nlmeans"} else "bilateral"

        if method == "median":
            ksize = max(3, int(self.params.get("median_ksize", 3)))
            if ksize % 2 == 0:
                ksize += 1
            denoised = cv2.medianBlur(img, ksize)
        elif method == "nlmeans":
            h_val = float(self.params.get("h", 6.0))
            denoised = cv2.fastNlMeansDenoisingColored(img, None, h_val, h_val, 7, 21)
        else:
            d = int(self.params.get("d", 5))
            sigma_color = float(self.params.get("sigma_color", 40.0))
            sigma_space = float(self.params.get("sigma_space", 40.0))
            denoised = cv2.bilateralFilter(img, d, sigma_color, sigma_space)

        ctx.current_rgb = np.ascontiguousarray(denoised, dtype=np.uint8)
        ctx.metadata["denoise_applied"] = True
        ctx.metadata["denoise_method"] = method
        return ctx
