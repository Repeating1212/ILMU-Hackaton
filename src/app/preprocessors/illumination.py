"""CIE LAB luminance-only glare suppression and uneven lighting normalization."""

from __future__ import annotations

import cv2
import numpy as np

from app.core.interfaces import BasePreprocessor, PipelineContext, register_preprocessor


@register_preprocessor("illumination_glare_fix")
class IlluminationGlareFixPreprocessor(BasePreprocessor):
    """Suppress localized specular glare and uneven shadows in LAB L-channel only."""

    def process(self, ctx: PipelineContext) -> PipelineContext:
        img = ctx.current_rgb
        if img.ndim != 3 or img.shape[0] < 16 or img.shape[1] < 16:
            ctx.metadata["glare_fix_applied"] = False
            ctx.metadata["glare_pixels_before"] = 0
            ctx.metadata["glare_pixels_after"] = 0
            return ctx

        glare_threshold = int(self.params.get("glare_threshold", 235))
        glare_suppression = float(np.clip(self.params.get("glare_suppression", 0.55), 0.0, 1.0))
        max_glare_area_ratio = float(self.params.get("max_glare_area_ratio", 0.45))
        illumination_strength = float(
            np.clip(self.params.get("illumination_strength", 0.25), 0.0, 1.0)
        )

        lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        l_float = l_ch.astype(np.float32)

        raw_glare = l_ch >= glare_threshold
        glare_pixels_before = int(np.sum(raw_glare))
        glare_ratio = glare_pixels_before / float(l_ch.size)
        modified = False

        # Only suppress localized specular hotspots; skip uniform white paper documents.
        if 0 < glare_ratio <= max_glare_area_ratio and glare_suppression > 0.0:
            non_glare = l_ch[~raw_glare]
            target_l = (
                min(210.0, float(np.percentile(non_glare, 75)))
                if non_glare.size > 0
                else 190.0
            )
            mask = raw_glare.astype(np.float32)
            feather = cv2.GaussianBlur(mask, (31, 31), 0)
            smooth_mask = np.maximum(mask, feather)
            weight = np.clip(glare_suppression * smooth_mask, 0.0, 1.0)
            l_float = l_float * (1.0 - weight) + target_l * weight
            modified = True

        if illumination_strength > 0.0:
            sigma = max(15.0, min(float(img.shape[0]), float(img.shape[1])) / 8.0)
            bg = cv2.GaussianBlur(l_float, (0, 0), sigmaX=sigma)
            if float(bg.std()) > 10.0:
                mean_bg = float(bg.mean())
                norm_l = l_float * (mean_bg / np.maximum(bg, 1.0))
                l_float = l_float * (1.0 - illumination_strength) + np.clip(norm_l, 0.0, 255.0) * illumination_strength
                modified = True

        l_out = np.clip(l_float, 0.0, 255.0).astype(np.uint8)
        glare_pixels_after = int(np.sum(l_out >= glare_threshold))

        if modified:
            merged_lab = cv2.merge([l_out, a_ch, b_ch])
            fixed_rgb = cv2.cvtColor(merged_lab, cv2.COLOR_LAB2RGB)
            ctx.current_rgb = np.ascontiguousarray(fixed_rgb, dtype=np.uint8)

        ctx.metadata["glare_fix_applied"] = modified
        ctx.metadata["glare_pixels_before"] = glare_pixels_before
        ctx.metadata["glare_pixels_after"] = glare_pixels_after
        return ctx
