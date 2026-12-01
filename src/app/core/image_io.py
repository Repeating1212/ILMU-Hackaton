"""Safe in-memory image decoding for uploaded document bytes."""

from __future__ import annotations

from io import BytesIO

import numpy as np
from PIL import Image, UnidentifiedImageError


class InvalidImageError(Exception):
    """Raised when uploaded bytes are empty, corrupted, or not a supported image."""


def decode_image_bytes(raw_bytes: bytes) -> np.ndarray:
    """Decode raw uploaded bytes into a contiguous (H, W, 3) uint8 RGB NumPy array."""
    if not raw_bytes:
        raise InvalidImageError("Uploaded image file is empty.")

    try:
        with Image.open(BytesIO(raw_bytes)) as img:
            img.load()
            rgb_img = img.convert("RGB")
            arr = np.asarray(rgb_img, dtype=np.uint8)
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise InvalidImageError(f"Unable to decode image file: {exc}") from exc

    if arr.ndim != 3 or arr.shape[0] == 0 or arr.shape[1] == 0 or arr.shape[2] != 3:
        raise InvalidImageError("Decoded image must be a non-empty 3-channel RGB image.")

    return np.ascontiguousarray(arr)
