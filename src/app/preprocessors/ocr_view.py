"""Multi-view OCR binarization preprocessor creating ctx.views['ocr']."""

from __future__ import annotations

import cv2
import numpy as np

from app.core.interfaces import BasePreprocessor, PipelineContext, register_preprocessor


@register_preprocessor("ocr_binarize")
class OcrBinarizePreprocessor(BasePreprocessor):
    """Create a 2D binary OCR branch in ctx.views['ocr'] without altering current_rgb."""

    def process(self, ctx: PipelineContext) -> PipelineContext:
        img = ctx.current_rgb
        if img.ndim != 3 or img.shape[0] < 3 or img.shape[1] < 3:
            ctx.metadata["ocr_view_created"] = False
            ctx.metadata["ocr_binarize_method"] = "none"
            return ctx

        raw_method = str(self.params.get("method", "adaptive_gaussian")).strip().lower()
        method = (
            raw_method
            if raw_method in {"adaptive_gaussian", "adaptive_mean", "otsu"}
            else "adaptive_gaussian"
        )
        block_size = int(self.params.get("block_size", 31))
        c_const = int(self.params.get("c_const", 10))
        blur_ksize = int(self.params.get("blur_ksize", 3))

        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        if blur_ksize >= 3:
            k = blur_ksize if blur_ksize % 2 == 1 else blur_ksize + 1
            if k <= min(gray.shape[0], gray.shape[1]):
                gray = cv2.GaussianBlur(gray, (k, k), 0)

        min_dim = min(int(gray.shape[0]), int(gray.shape[1]))
        effective_block = min(block_size, min_dim if min_dim % 2 == 1 else min_dim - 1)
        if effective_block < 3:
            method = "otsu"
        elif effective_block % 2 == 0:
            effective_block -= 1

        if method == "otsu":
            _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        elif method == "adaptive_mean":
            binary = cv2.adaptiveThreshold(
                gray,
                255,
                cv2.ADAPTIVE_THRESH_MEAN_C,
                cv2.THRESH_BINARY,
                effective_block,
                c_const,
            )
        else:
            binary = cv2.adaptiveThreshold(
                gray,
                255,
                cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                cv2.THRESH_BINARY,
                effective_block,
                c_const,
            )

        ctx.views["ocr"] = np.ascontiguousarray(binary, dtype=np.uint8)
        ctx.metadata["ocr_view_created"] = True
        ctx.metadata["ocr_binarize_method"] = method
        return ctx
