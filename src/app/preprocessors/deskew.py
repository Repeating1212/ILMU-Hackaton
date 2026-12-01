"""Skew estimation and rotational deskew preprocessor."""

from __future__ import annotations

import math

import cv2
import numpy as np

from app.core.interfaces import BasePreprocessor, PipelineContext, register_preprocessor


def _weighted_median(values: list[float], weights: list[float]) -> float:
    pairs = sorted(zip(values, weights), key=lambda item: item[0])
    total_w = sum(w for _, w in pairs)
    if total_w <= 0.0:
        return pairs[len(pairs) // 2][0]
    cutoff = total_w * 0.5
    running = 0.0
    for val, w in pairs:
        running += w
        if running >= cutoff:
            return val
    return pairs[-1][0]


def estimate_skew_angle(rgb: np.ndarray, max_angle: float = 20.0) -> float | None:
    """Estimate document tilt angle in degrees using Hough lines with contour fallback."""
    if rgb.ndim != 3 or rgb.shape[0] < 32 or rgb.shape[1] < 32:
        return None

    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    if float(gray.std()) < 4.0:
        return None

    h, w = int(gray.shape[0]), int(gray.shape[1])
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    edges = cv2.Canny(blurred, 50, 150)

    lines = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 180.0,
        threshold=max(30, min(h, w) // 12),
        minLineLength=max(25, w // 10),
        maxLineGap=15,
    )

    angles: list[float] = []
    weights: list[float] = []
    if lines is not None:
        for line in lines[:, 0, :]:
            x1, y1, x2, y2 = int(line[0]), int(line[1]), int(line[2]), int(line[3])
            dx = x2 - x1
            dy = y2 - y1
            if dx < 0:
                dx = -dx
                dy = -dy
            if dx == 0 and dy == 0:
                continue
            deg = math.degrees(math.atan2(float(dy), float(dx)))
            if abs(deg) <= max_angle:
                angles.append(deg)
                weights.append(math.hypot(float(dx), float(dy)))

    if len(angles) >= 3:
        return _weighted_median(angles, weights)

    # Fallback: orientation of largest foreground minAreaRect edge
    _, otsu = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(otsu, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    img_area = float(h * w)
    for cnt in sorted(contours, key=cv2.contourArea, reverse=True)[:3]:
        ratio = float(cv2.contourArea(cnt)) / img_area
        if 0.10 <= ratio <= 0.95:
            box = cv2.boxPoints(cv2.minAreaRect(cnt))
            s = box.sum(axis=1)
            diff = np.diff(box, axis=1).reshape(-1)
            tl = box[np.argmin(s)]
            tr = box[np.argmin(diff)]
            dx = float(tr[0] - tl[0])
            dy = float(tr[1] - tl[1])
            if dx < 0:
                dx = -dx
                dy = -dy
            if dx > 0.0:
                deg = math.degrees(math.atan2(dy, dx))
                if abs(deg) <= max_angle:
                    return deg

    return _weighted_median(angles, weights) if angles else None


def _median_border_color(rgb: np.ndarray) -> tuple[int, int, int]:
    top = rgb[0, :, :]
    bottom = rgb[-1, :, :]
    left = rgb[:, 0, :]
    right = rgb[:, -1, :]
    border_pixels = np.vstack([top, bottom, left, right])
    med = np.median(border_pixels, axis=0)
    return (int(med[0]), int(med[1]), int(med[2]))


@register_preprocessor("deskew")
class DeskewPreprocessor(BasePreprocessor):
    """Correct small document tilt angles while padding borders cleanly."""

    def process(self, ctx: PipelineContext) -> PipelineContext:
        img = ctx.current_rgb
        if img.ndim != 3 or img.shape[0] < 32 or img.shape[1] < 32:
            ctx.metadata["deskew_applied"] = False
            ctx.metadata["deskew_angle_deg"] = 0.0
            return ctx

        min_angle = float(self.params.get("min_angle", 0.5))
        max_angle = float(self.params.get("max_angle", 20.0))

        angle = estimate_skew_angle(img, max_angle=max_angle)
        if angle is None or abs(angle) < min_angle or abs(angle) > max_angle:
            ctx.metadata["deskew_applied"] = False
            ctx.metadata["deskew_angle_deg"] = round(float(angle), 3) if angle is not None else 0.0
            return ctx

        h, w = int(img.shape[0]), int(img.shape[1])
        center = (w / 2.0, h / 2.0)
        rot_mat = cv2.getRotationMatrix2D(center, angle, 1.0)
        border_rgb = _median_border_color(img)

        deskewed = cv2.warpAffine(
            img,
            rot_mat,
            (w, h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=border_rgb,
        )
        ctx.current_rgb = np.ascontiguousarray(deskewed, dtype=np.uint8)
        ctx.metadata["deskew_applied"] = True
        ctx.metadata["deskew_angle_deg"] = round(float(angle), 3)
        return ctx
