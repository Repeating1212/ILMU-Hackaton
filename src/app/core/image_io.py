"""Safe in-memory image decoding and EXIF orientation metadata extraction."""

from __future__ import annotations

from io import BytesIO
from typing import Any

import numpy as np
from PIL import Image, UnidentifiedImageError

_EXIF_ORIENTATION_TAG = 274


class InvalidImageError(Exception):
    """Raised when uploaded bytes are empty, corrupted, or not a supported image."""


def decode_image_with_metadata(raw_bytes: bytes) -> tuple[np.ndarray, dict[str, Any]]:
    """Decode raw bytes to contiguous (H, W, 3) uint8 RGB array and initial EXIF metadata."""
    if not raw_bytes:
        raise InvalidImageError("Uploaded image file is empty.")

    try:
        with Image.open(BytesIO(raw_bytes)) as img:
            img.load()
            orientation = 1
            try:
                raw_orientation = img.getexif().get(_EXIF_ORIENTATION_TAG, 1)
                parsed = int(raw_orientation)
                if 1 <= parsed <= 8:
                    orientation = parsed
            except (TypeError, ValueError):
                orientation = 1

            rgb_img = img.convert("RGB")
            arr = np.asarray(rgb_img, dtype=np.uint8)
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise InvalidImageError(f"Unable to decode image file: {exc}") from exc

    if arr.ndim != 3 or arr.shape[0] == 0 or arr.shape[1] == 0 or arr.shape[2] != 3:
        raise InvalidImageError("Decoded image must be a non-empty 3-channel RGB image.")

    return np.ascontiguousarray(arr), {"exif_orientation": orientation}


def decode_image_bytes(raw_bytes: bytes) -> np.ndarray:
    """Decode raw uploaded bytes into a contiguous (H, W, 3) uint8 RGB NumPy array."""
    image_rgb, _ = decode_image_with_metadata(raw_bytes)
    return image_rgb
