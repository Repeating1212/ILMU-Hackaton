"""EXIF orientation normalization preprocessor."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from app.core.interfaces import BasePreprocessor, PipelineContext, register_preprocessor

_ORIENTATION_TRANSFORMS: dict[int, Callable[[np.ndarray], np.ndarray]] = {
    2: np.fliplr,
    3: lambda arr: np.rot90(arr, 2),
    4: np.flipud,
    5: lambda arr: np.transpose(arr, (1, 0, 2)),
    6: lambda arr: np.rot90(arr, 3),
    7: lambda arr: np.rot90(np.fliplr(arr), 3),
    8: lambda arr: np.rot90(arr, 1),
}


@register_preprocessor("exif_orient")
class ExifOrientPreprocessor(BasePreprocessor):
    """Apply lossless EXIF orientation transpose to ctx.current_rgb once."""

    def process(self, ctx: PipelineContext) -> PipelineContext:
        img = ctx.current_rgb
        if img.ndim != 3 or img.shape[0] == 0 or img.shape[1] == 0:
            return ctx

        if ctx.metadata.get("exif_orientation_applied"):
            ctx.metadata.setdefault("exif_oriented", False)
            return ctx

        raw_orientation = ctx.metadata.get("exif_orientation", 1)
        try:
            orientation = int(raw_orientation)
        except (TypeError, ValueError):
            orientation = 1

        transform = _ORIENTATION_TRANSFORMS.get(orientation)
        if transform is None:
            ctx.metadata["exif_oriented"] = False
            ctx.metadata["exif_orientation_applied"] = True
            ctx.metadata["width"] = int(img.shape[1])
            ctx.metadata["height"] = int(img.shape[0])
            return ctx

        oriented = np.ascontiguousarray(transform(img), dtype=np.uint8)
        ctx.current_rgb = oriented
        ctx.metadata["exif_oriented"] = True
        ctx.metadata["exif_orientation_applied"] = True
        ctx.metadata["width"] = int(oriented.shape[1])
        ctx.metadata["height"] = int(oriented.shape[0])
        return ctx
