"""CIE LAB L-channel CLAHE contrast enhancement preprocessor."""

from __future__ import annotations

import cv2
import numpy as np

from app.core.interfaces import BasePreprocessor, PipelineContext, register_preprocessor


@register_preprocessor("clahe_contrast")
class ClaheContrastPreprocessor(BasePreprocessor):
    """Apply local contrast enhancement on CIE LAB luminance while preserving color cues."""

    def process(self, ctx: PipelineContext) -> PipelineContext:
        img = ctx.current_rgb
        if img.ndim != 3 or img.shape[0] < 16 or img.shape[1] < 16:
            ctx.metadata["clahe_applied"] = False
            return ctx

        clip_limit = float(self.params.get("clip_limit", 2.0))
        tile_grid_size = max(2, int(self.params.get("tile_grid_size", 8)))

        lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)

        clahe = cv2.createCLAHE(
            clipLimit=clip_limit,
            tileGridSize=(tile_grid_size, tile_grid_size),
        )
        l_enhanced = clahe.apply(l_ch)

        merged_lab = cv2.merge([l_enhanced, a_ch, b_ch])
        enhanced_rgb = cv2.cvtColor(merged_lab, cv2.COLOR_LAB2RGB)
        ctx.current_rgb = np.ascontiguousarray(enhanced_rgb, dtype=np.uint8)
        ctx.metadata["clahe_applied"] = True
        return ctx
