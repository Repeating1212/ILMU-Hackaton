"""Automatic document boundary detection and 4-point perspective crop preprocessor."""

from __future__ import annotations

import cv2
import numpy as np

from app.core.interfaces import BasePreprocessor, PipelineContext, register_preprocessor


def _order_quad_points(pts: np.ndarray) -> np.ndarray:
    """Order 4 (x, y) points consistently as [top-left, top-right, bottom-right, bottom-left]."""
    rect = np.zeros((4, 2), dtype=np.float32)
    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1).reshape(-1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect


def _candidate_masks(gray_work: np.ndarray) -> list[np.ndarray]:
    """Generate edge-closed and Otsu foreground masks for robust contour detection."""
    blurred = cv2.GaussianBlur(gray_work, (5, 5), 0)
    edges = cv2.Canny(blurred, 50, 150)
    kernel_dilate = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    kernel_close = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
    edge_mask = cv2.morphologyEx(
        cv2.dilate(edges, kernel_dilate, iterations=1),
        cv2.MORPH_CLOSE,
        kernel_close,
    )

    _, otsu_fg = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    _, otsu_inv = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    otsu_fg = cv2.morphologyEx(otsu_fg, cv2.MORPH_CLOSE, kernel_close)
    otsu_inv = cv2.morphologyEx(otsu_inv, cv2.MORPH_CLOSE, kernel_close)

    return [edge_mask, otsu_fg, otsu_inv]


@register_preprocessor("document_crop")
class DocumentCropPreprocessor(BasePreprocessor):
    """Detect outer document boundary and warp to an upright rectangular crop."""

    def process(self, ctx: PipelineContext) -> PipelineContext:
        img = ctx.current_rgb
        if img.ndim != 3 or img.shape[0] < 32 or img.shape[1] < 32:
            ctx.metadata["doc_cropped"] = False
            ctx.metadata["doc_crop_reason"] = "image_too_small"
            return ctx

        min_area_ratio = float(self.params.get("min_area_ratio", 0.15))
        max_area_ratio = float(self.params.get("max_area_ratio", 0.95))
        min_output_dim = int(self.params.get("min_output_dim", 64))

        orig_h, orig_w = int(img.shape[0]), int(img.shape[1])
        longest = max(orig_h, orig_w)
        work_scale = min(1.0, 800.0 / float(longest))
        work_w = max(1, int(round(orig_w * work_scale)))
        work_h = max(1, int(round(orig_h * work_scale)))

        work_rgb = (
            cv2.resize(img, (work_w, work_h), interpolation=cv2.INTER_AREA)
            if work_scale < 1.0
            else img
        )
        gray_work = cv2.cvtColor(work_rgb, cv2.COLOR_RGB2GRAY)

        if float(gray_work.std()) < 4.0:
            ctx.metadata["doc_cropped"] = False
            ctx.metadata["doc_crop_reason"] = "uniform_image"
            return ctx

        work_area = float(work_w * work_h)
        margin_x = max(4, int(0.02 * work_w))
        margin_y = max(4, int(0.02 * work_h))
        best_quad: np.ndarray | None = None
        best_area = 0.0
        saw_large_area = False

        for mask in _candidate_masks(gray_work):
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            contours = sorted(contours, key=cv2.contourArea, reverse=True)
            for cnt in contours[:5]:
                area = float(cv2.contourArea(cnt))
                area_ratio = area / work_area
                if area_ratio > max_area_ratio:
                    saw_large_area = True
                    continue
                if area_ratio < min_area_ratio:
                    break

                # Skip internal page regions (e.g., white body below a colored header)
                # that hug 3+ outer frame borders while spanning nearly full frame width/height.
                bx, by, bw, bh = cv2.boundingRect(cnt)
                edges_touched = (
                    int(bx <= margin_x)
                    + int(by <= margin_y)
                    + int((bx + bw) >= (work_w - margin_x))
                    + int((by + bh) >= (work_h - margin_y))
                )
                if edges_touched >= 3:
                    saw_large_area = True
                    continue

                peri = float(cv2.arcLength(cnt, True))
                approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)
                candidate_quad: np.ndarray | None = None
                if len(approx) == 4 and cv2.isContourConvex(approx):
                    candidate_quad = approx.reshape(4, 2).astype(np.float32)
                else:
                    hull = cv2.convexHull(cnt)
                    hull_area = max(1.0, float(cv2.contourArea(hull)))
                    if (area / hull_area) >= 0.75:
                        candidate_quad = cv2.boxPoints(cv2.minAreaRect(cnt)).astype(np.float32)

                if candidate_quad is not None and area > best_area:
                    best_area = area
                    best_quad = candidate_quad

        if best_quad is None:
            ctx.metadata["doc_cropped"] = False
            ctx.metadata["doc_crop_reason"] = (
                "already_framed" if saw_large_area else "no_document_contour"
            )
            return ctx

        full_quad = best_quad / float(work_scale)
        rect = _order_quad_points(full_quad)
        tl, tr, br, bl = rect

        width_top = float(np.linalg.norm(tr - tl))
        width_bot = float(np.linalg.norm(br - bl))
        height_left = float(np.linalg.norm(bl - tl))
        height_right = float(np.linalg.norm(br - tr))

        out_w = int(round(max(width_top, width_bot)))
        out_h = int(round(max(height_left, height_right)))

        if out_w < min_output_dim or out_h < min_output_dim:
            ctx.metadata["doc_cropped"] = False
            ctx.metadata["doc_crop_reason"] = "crop_too_small"
            return ctx

        aspect = max(out_w, out_h) / float(max(1, min(out_w, out_h)))
        if aspect > 8.0:
            ctx.metadata["doc_cropped"] = False
            ctx.metadata["doc_crop_reason"] = "degenerate_aspect_ratio"
            return ctx

        dst = np.array(
            [
                [0.0, 0.0],
                [float(out_w - 1), 0.0],
                [float(out_w - 1), float(out_h - 1)],
                [0.0, float(out_h - 1)],
            ],
            dtype=np.float32,
        )
        matrix = cv2.getPerspectiveTransform(rect, dst)
        warped = cv2.warpPerspective(img, matrix, (out_w, out_h), flags=cv2.INTER_LINEAR)

        ctx.current_rgb = np.ascontiguousarray(warped, dtype=np.uint8)
        ctx.metadata["doc_cropped"] = True
        ctx.metadata["doc_crop_reason"] = "cropped"
        ctx.metadata["width"] = out_w
        ctx.metadata["height"] = out_h
        return ctx
