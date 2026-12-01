"""Optional local-only Ollama Vision-Language Model (VLM) classifier hook."""

from __future__ import annotations

import base64
import json
import os
import re
import urllib.request
from io import BytesIO
from typing import Any
from urllib.parse import urlparse

import numpy as np
from PIL import Image

from app.core.interfaces import BaseClassifier, PipelineContext, Prediction, register_classifier

_LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}


def _is_loopback_url(url: str) -> bool:
    parsed = urlparse(url)
    host = (parsed.hostname or "").strip().lower()
    return parsed.scheme in {"http", "https"} and host in _LOOPBACK_HOSTS


def _encode_image_b64(rgb: np.ndarray, max_side: int = 768) -> str:
    pil_img = Image.fromarray(np.asarray(rgb, dtype=np.uint8), mode="RGB")
    w, h = pil_img.size
    longest = max(w, h)
    if longest > max_side:
        scale = max_side / float(longest)
        pil_img = pil_img.resize(
            (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
            Image.Resampling.LANCZOS,
        )
    buf = BytesIO()
    pil_img.save(buf, format="JPEG", quality=85)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _extract_json_object(raw_text: str) -> dict[str, Any]:
    cleaned = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1)
    else:
        brace_match = re.search(r"(\{.*\})", cleaned, flags=re.DOTALL)
        if brace_match:
            cleaned = brace_match.group(1)
    parsed = json.loads(cleaned)
    if not isinstance(parsed, dict):
        raise ValueError("Ollama JSON output must be an object.")
    return parsed


def _default_post_json(url: str, payload: dict[str, Any], timeout_s: float) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return json.loads(resp.read().decode("utf-8"))


@register_classifier("ollama_vlm")
class OllamaVlmClassifier(BaseClassifier):
    """Optional local Ollama multimodal classifier with strict loopback-only guard."""

    def _fallback_predictions(self, tags_map: dict[str, Any], reason: str) -> list[Prediction]:
        uniform = round(min(0.20, 1.0 / len(tags_map)), 4)
        return [
            Prediction(
                tag=tag_key,
                confidence=uniform,
                source=self.name or "ollama_vlm",
                reasons=[reason],
                display_name=getattr(tag_def, "display_name", "") or tag_key,
            )
            for tag_key, tag_def in tags_map.items()
        ]

    def classify(self, ctx: PipelineContext) -> list[Prediction]:
        tags_map = getattr(self.tags_config, "tags", {}) or {}
        if not tags_map:
            return []

        base_url = str(self.params.get("base_url", "http://127.0.0.1:11434")).strip()
        model = str(self.params.get("model", "llava:7b")).strip()
        timeout_s = float(self.params.get("timeout_s", 15.0))
        http_client = self.params.get("http_client") or _default_post_json

        if os.getenv("APP_MODE", "local_offline").strip() != "demo_sandbox" and not _is_loopback_url(base_url):
            ctx.metadata["ollama_available"] = False
            ctx.metadata["ollama_error"] = "Non-local Ollama endpoint blocked in local_offline mode"
            return self._fallback_predictions(
                tags_map,
                "Blocked non-local Ollama URL in local_offline mode",
            )

        try:
            if ctx.current_rgb.ndim != 3 or ctx.current_rgb.size == 0:
                raise ValueError("Invalid image array for Ollama VLM.")

            tag_list = ", ".join(tags_map.keys())
            prompt = (
                f"Classify this HR document into one of: [{tag_list}]. "
                'Reply strictly with JSON: {"tag": "<tag>", "confidence": 0.0, "reason": "..."}.'
            )
            payload = {
                "model": model,
                "prompt": prompt,
                "images": [_encode_image_b64(ctx.current_rgb)],
                "stream": False,
            }
            endpoint = f"{base_url.rstrip('/')}/api/generate"
            response_data = http_client(endpoint, payload, timeout_s)
            raw_reply = str(response_data.get("response", ""))
            parsed = _extract_json_object(raw_reply)

            predicted_tag = str(parsed.get("tag", "")).strip()
            if predicted_tag not in tags_map:
                raise ValueError(f"Unknown tag '{predicted_tag}' returned by Ollama VLM.")

            conf = float(np.clip(float(parsed.get("confidence", 0.75)), 0.0, 0.99))
            reason_text = str(parsed.get("reason", "Classified via local Ollama VLM")).strip()
            ctx.metadata["ollama_available"] = True
            ctx.metadata["ollama_model"] = model

            other_tags = [t for t in tags_map if t != predicted_tag]
            other_conf = round(max(0.0, 1.0 - conf) / len(other_tags), 4) if other_tags else 0.0

            predictions: list[Prediction] = []
            for tag_key, tag_def in tags_map.items():
                disp = getattr(tag_def, "display_name", "") or tag_key
                is_winner = tag_key == predicted_tag
                predictions.append(
                    Prediction(
                        tag=tag_key,
                        confidence=round(conf, 4) if is_winner else other_conf,
                        source=self.name or "ollama_vlm",
                        reasons=[reason_text] if is_winner else [f"Local Ollama ({model}) non-top candidate"],
                        display_name=disp,
                    )
                )
            predictions.sort(key=lambda item: item.confidence, reverse=True)
            return predictions

        except Exception as exc:
            ctx.metadata["ollama_available"] = False
            ctx.metadata["ollama_error"] = str(exc)
            return self._fallback_predictions(
                tags_map,
                f"Local Ollama VLM unavailable ({type(exc).__name__})",
            )
