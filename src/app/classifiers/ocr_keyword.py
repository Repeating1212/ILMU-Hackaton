"""Offline RapidOCR + Malaysian HR keyword/regex document classifier."""

from __future__ import annotations

import re
from typing import Any

import numpy as np

from app.core.interfaces import BaseClassifier, PipelineContext, Prediction, register_classifier

_OCR_ENGINE_CACHE: dict[str, Any] = {}


class RapidOcrEngine:
    """Lazy, cached wrapper around rapidocr_onnxruntime.RapidOCR."""

    @staticmethod
    def _get_instance() -> Any:
        cached = _OCR_ENGINE_CACHE.get("default")
        if cached is not None:
            return cached
        from rapidocr_onnxruntime import RapidOCR

        instance = RapidOCR()
        _OCR_ENGINE_CACHE["default"] = instance
        return instance

    def extract(self, img: np.ndarray, min_line_score: float = 0.35) -> tuple[str, list[str], float]:
        """Run CPU OCR on a 2D grayscale or 3D RGB image and return text, lines, avg_conf."""
        if not isinstance(img, np.ndarray) or img.size == 0:
            return "", [], 0.0

        arr = np.asarray(img, dtype=np.uint8)
        if arr.ndim == 3 and arr.shape[2] == 3:
            # RapidOCR expects BGR channel order for 3-channel inputs.
            ocr_input = np.ascontiguousarray(arr[:, :, ::-1])
        elif arr.ndim == 2:
            ocr_input = np.ascontiguousarray(arr)
        else:
            return "", [], 0.0

        engine = self._get_instance()
        raw_result, _ = engine(ocr_input)
        if not raw_result:
            return "", [], 0.0

        lines: list[str] = []
        scores: list[float] = []
        for item in raw_result:
            if not isinstance(item, (list, tuple)) or len(item) < 3:
                continue
            text_val = str(item[1]).strip()
            try:
                score_val = float(item[2])
            except (TypeError, ValueError):
                score_val = 0.0
            if text_val and score_val >= min_line_score:
                lines.append(text_val)
                scores.append(score_val)

        if not lines:
            return "", [], 0.0

        joined = "\n".join(lines)
        avg_conf = round(sum(scores) / float(len(scores)), 4)
        return joined, lines, avg_conf


def _alnum_len(text: str) -> int:
    return sum(1 for ch in text if ch.isalnum())


def score_text_against_tags(
    text: str,
    tags_config: Any,
    regex_weight: float = 0.55,
    keyword_weight: float = 0.45,
) -> tuple[list[tuple[str, str, float, list[str]]], dict[str, int]]:
    """Score extracted OCR text against tags.yaml keywords and regex rules (PDPA-safe)."""
    tags_map = getattr(tags_config, "tags", {}) or {}
    normalized = " ".join(text.split())
    upper_text = normalized.upper()

    scored: list[tuple[str, str, float, list[str]]] = []
    regex_hits_map: dict[str, int] = {}

    for tag_key, tag_def in tags_map.items():
        display_name = getattr(tag_def, "display_name", "") or tag_key
        keywords = list(getattr(tag_def, "keywords", []) or [])
        regex_patterns = list(getattr(tag_def, "regex_patterns", []) or [])

        matched_keywords = [
            kw for kw in keywords if kw.strip() and kw.strip().upper() in upper_text
        ]
        kw_score = min(1.0, len(matched_keywords) / 2.0) if keywords else 0.0

        matched_rule_indices: list[int] = []
        for idx, pattern in enumerate(regex_patterns, start=1):
            try:
                if re.search(pattern, normalized, flags=re.IGNORECASE):
                    matched_rule_indices.append(idx)
            except re.error:
                continue

        regex_hits_map[tag_key] = len(matched_rule_indices)
        rx_score = 1.0 if matched_rule_indices else 0.0

        raw_score = regex_weight * rx_score + keyword_weight * kw_score
        confidence = round(min(0.99, max(0.0, raw_score)), 4)

        reasons: list[str] = []
        if matched_keywords:
            preview = ", ".join(matched_keywords[:3])
            reasons.append(f"Matched keywords: {preview}")
        if matched_rule_indices:
            rule_refs = ", ".join(f"#{i}" for i in matched_rule_indices[:3])
            reasons.append(f"Matched regex rule {rule_refs} for {tag_key}")
        if not reasons:
            reasons.append(f"No OCR keyword or regex hits for {tag_key}")

        scored.append((tag_key, display_name, confidence, reasons))

    return scored, regex_hits_map


@register_classifier("ocr_keyword")
class OcrKeywordClassifier(BaseClassifier):
    """Stage 2 offline classifier combining RapidOCR text extraction and HR rules."""

    def _run_engine(
        self,
        engine: Any,
        img: np.ndarray,
        min_line_score: float,
    ) -> tuple[str, list[str], float]:
        if hasattr(engine, "extract"):
            return engine.extract(img, min_line_score=min_line_score)
        if callable(engine):
            raw = engine(img)
            if isinstance(raw, tuple) and len(raw) == 3:
                return str(raw[0]), list(raw[1]), float(raw[2])
        return "", [], 0.0

    def classify(self, ctx: PipelineContext) -> list[Prediction]:
        tags_map = getattr(self.tags_config, "tags", {}) or {}
        if not tags_map:
            return []

        view_mode = str(self.params.get("view_mode", "ocr_with_color_fallback")).strip().lower()
        min_ocr_chars = int(self.params.get("min_ocr_chars", 25))
        regex_weight = float(self.params.get("regex_weight", 0.55))
        keyword_weight = float(self.params.get("keyword_weight", 0.45))
        min_line_score = float(self.params.get("min_line_score", 0.35))
        engine = self.params.get("ocr_engine") or RapidOcrEngine()

        ocr_text = ""
        ocr_lines: list[str] = []
        ocr_avg_conf = 0.0
        source_view = "none"
        ocr_available = True

        try:
            if view_mode == "ocr" and "ocr" in ctx.views:
                ocr_text, ocr_lines, ocr_avg_conf = self._run_engine(
                    engine,
                    ctx.views["ocr"],
                    min_line_score,
                )
                source_view = "ocr"
            elif view_mode == "current_rgb" or "ocr" not in ctx.views:
                ocr_text, ocr_lines, ocr_avg_conf = self._run_engine(
                    engine,
                    ctx.current_rgb,
                    min_line_score,
                )
                source_view = "current_rgb"
            else:
                # ocr_with_color_fallback: try high-contrast OCR view first, then color fallback.
                ocr_text, ocr_lines, ocr_avg_conf = self._run_engine(
                    engine,
                    ctx.views["ocr"],
                    min_line_score,
                )
                source_view = "ocr"
                if _alnum_len(ocr_text) < min_ocr_chars:
                    color_text, color_lines, color_conf = self._run_engine(
                        engine,
                        ctx.current_rgb,
                        min_line_score,
                    )
                    if _alnum_len(color_text) > _alnum_len(ocr_text):
                        ocr_text = color_text
                        ocr_lines = color_lines
                        ocr_avg_conf = color_conf
                        source_view = "current_rgb"
        except Exception as exc:
            ocr_available = False
            ocr_text = ""
            ocr_lines = []
            ocr_avg_conf = 0.0
            source_view = "none"
            ctx.metadata["ocr_error"] = str(exc)

        ctx.metadata["ocr_available"] = ocr_available
        ctx.metadata["ocr_text"] = ocr_text
        ctx.metadata["ocr_lines"] = ocr_lines
        ctx.metadata["ocr_avg_confidence"] = ocr_avg_conf
        ctx.metadata["ocr_source_view"] = source_view

        scored, regex_hits_map = score_text_against_tags(
            ocr_text,
            self.tags_config,
            regex_weight=regex_weight,
            keyword_weight=keyword_weight,
        )
        ctx.metadata["ocr_regex_hits"] = regex_hits_map

        predictions = [
            Prediction(
                tag=tag_key,
                confidence=conf,
                source=self.name or "ocr_keyword",
                reasons=reasons,
                display_name=display_name,
            )
            for tag_key, display_name, conf, reasons in scored
        ]
        predictions.sort(key=lambda item: item.confidence, reverse=True)
        return predictions
