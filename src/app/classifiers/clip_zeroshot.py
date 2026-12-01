"""Offline OpenCLIP zero-shot visual document classifier."""

from __future__ import annotations

import math
import os
from contextlib import contextmanager
from typing import Any

import numpy as np
from PIL import Image

from app.core.interfaces import BaseClassifier, PipelineContext, Prediction, register_classifier

_CLIP_MODEL_CACHE: dict[tuple[str, str, str], tuple[Any, Any, Any]] = {}
_TEXT_FEATURE_CACHE: dict[tuple[str, str, tuple[tuple[str, tuple[str, ...]], ...]], Any] = {}


@contextmanager
def _hf_offline_guard(enabled: bool):
    """Temporarily enforce HF_HUB_OFFLINE=1 during model load when local_files_only is True."""
    if not enabled:
        yield
        return
    previous = os.environ.get("HF_HUB_OFFLINE")
    os.environ["HF_HUB_OFFLINE"] = "1"
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop("HF_HUB_OFFLINE", None)
        else:
            os.environ["HF_HUB_OFFLINE"] = previous


def _softmax(logits: list[float]) -> list[float]:
    if not logits:
        return []
    max_val = max(logits)
    exps = [math.exp(val - max_val) for val in logits]
    total = sum(exps)
    if total <= 0.0:
        return [1.0 / len(logits)] * len(logits)
    return [val / total for val in exps]


class OpenClipBackend:
    """Lazy, cached OpenCLIP inference backend supporting strict local-only loading."""

    def __init__(
        self,
        model_name: str = "ViT-B-32",
        pretrained: str = "laion2b_s34b_b79k",
        device: str = "cpu",
        local_files_only: bool = True,
    ) -> None:
        self.model_name = model_name
        self.pretrained = pretrained
        self.device = device
        self.local_files_only = local_files_only

    def _get_model_bundle(self) -> tuple[Any, Any, Any]:
        cache_key = (self.model_name, self.pretrained, self.device)
        cached = _CLIP_MODEL_CACHE.get(cache_key)
        if cached is not None:
            return cached

        import open_clip

        with _hf_offline_guard(self.local_files_only):
            model, _, preprocess = open_clip.create_model_and_transforms(
                self.model_name,
                pretrained=self.pretrained,
                device=self.device,
            )
            tokenizer = open_clip.get_tokenizer(self.model_name)

        model.eval()
        _CLIP_MODEL_CACHE[cache_key] = (model, preprocess, tokenizer)
        return model, preprocess, tokenizer

    def _get_text_features(self, tags_config: Any) -> tuple[list[str], Any]:
        import torch
        import torch.nn.functional as F

        tags_map = getattr(tags_config, "tags", {}) or {}
        tag_keys = list(tags_map.keys())
        prompts_per_tag: list[tuple[str, tuple[str, ...]]] = []
        for tag_key in tag_keys:
            tag_def = tags_map[tag_key]
            raw_prompts = list(getattr(tag_def, "visual_prompts", []) or [])
            clean_prompts = tuple(p.strip() for p in raw_prompts if p and p.strip())
            if not clean_prompts:
                disp = getattr(tag_def, "display_name", "") or tag_key
                clean_prompts = (f"a photo of a {disp}",)
            prompts_per_tag.append((tag_key, clean_prompts))

        cache_key = (self.model_name, self.pretrained, tuple(prompts_per_tag))
        cached_feats = _TEXT_FEATURE_CACHE.get(cache_key)
        if cached_feats is not None:
            return tag_keys, cached_feats

        model, _, tokenizer = self._get_model_bundle()
        prototypes: list[Any] = []
        with torch.inference_mode():
            for _, prompts in prompts_per_tag:
                tokens = tokenizer(list(prompts)).to(self.device)
                text_emb = model.encode_text(tokens)
                text_emb = F.normalize(text_emb, dim=-1)
                mean_emb = text_emb.mean(dim=0, keepdim=True)
                mean_emb = F.normalize(mean_emb, dim=-1)
                prototypes.append(mean_emb.squeeze(0))
            stacked = torch.stack(prototypes, dim=0)

        _TEXT_FEATURE_CACHE[cache_key] = stacked
        return tag_keys, stacked

    def predict_similarities(
        self,
        image_rgb: np.ndarray,
        tags_config: Any,
    ) -> dict[str, float]:
        """Compute cosine similarity between image_rgb and each tag's visual prompt prototype."""
        import torch
        import torch.nn.functional as F

        model, preprocess, _ = self._get_model_bundle()
        tag_keys, text_features = self._get_text_features(tags_config)
        if not tag_keys:
            return {}

        pil_img = Image.fromarray(np.asarray(image_rgb, dtype=np.uint8), mode="RGB")
        image_tensor = preprocess(pil_img).unsqueeze(0).to(self.device)

        with torch.inference_mode():
            img_emb = model.encode_image(image_tensor)
            img_emb = F.normalize(img_emb, dim=-1)
            sims = (img_emb @ text_features.T).squeeze(0).detach().cpu().tolist()

        return {tag_key: float(sim) for tag_key, sim in zip(tag_keys, sims)}


@register_classifier("clip_zeroshot")
class ClipZeroShotClassifier(BaseClassifier):
    """Stage 2 offline zero-shot visual classifier using OpenCLIP embeddings."""

    def _resolve_local_files_only(self) -> bool:
        explicit = self.params.get("local_files_only")
        if explicit is not None:
            return bool(explicit)
        return os.getenv("APP_MODE", "local_offline").strip() != "demo_sandbox"

    def classify(self, ctx: PipelineContext) -> list[Prediction]:
        tags_map = getattr(self.tags_config, "tags", {}) or {}
        if not tags_map:
            return []

        model_name = str(self.params.get("model_name", "ViT-B-32"))
        pretrained = str(self.params.get("pretrained", "laion2b_s34b_b79k"))
        device = str(self.params.get("device", "cpu"))
        logit_scale = float(self.params.get("logit_scale", 25.0))
        local_files_only = self._resolve_local_files_only()

        backend = self.params.get("backend") or OpenClipBackend(
            model_name=model_name,
            pretrained=pretrained,
            device=device,
            local_files_only=local_files_only,
        )

        img = ctx.current_rgb
        ctx.metadata["clip_model"] = f"{model_name}:{pretrained}"

        try:
            if not isinstance(img, np.ndarray) or img.ndim != 3 or img.shape[0] == 0 or img.shape[1] == 0:
                raise ValueError("Invalid color RGB image for OpenCLIP inference.")
            similarities = backend.predict_similarities(img, self.tags_config)
            ordered_tags = list(tags_map.keys())
            raw_sims = [float(similarities.get(tag, 0.0)) for tag in ordered_tags]
            probs = _softmax([sim * logit_scale for sim in raw_sims])

            ctx.metadata["clip_available"] = True
            predictions: list[Prediction] = []
            for tag_key, sim, prob in zip(ordered_tags, raw_sims, probs):
                tag_def = tags_map[tag_key]
                display_name = getattr(tag_def, "display_name", "") or tag_key
                predictions.append(
                    Prediction(
                        tag=tag_key,
                        confidence=round(float(prob), 4),
                        source=self.name or "clip_zeroshot",
                        reasons=[
                            f"Visual similarity ({model_name}): cosine={sim:.3f}, prob={prob:.2f}"
                        ],
                        display_name=display_name,
                    )
                )
            predictions.sort(key=lambda item: item.confidence, reverse=True)
            return predictions

        except Exception as exc:
            ctx.metadata["clip_available"] = False
            ctx.metadata["clip_error"] = str(exc)
            uniform = round(1.0 / len(tags_map), 4)
            return [
                Prediction(
                    tag=tag_key,
                    confidence=uniform,
                    source=self.name or "clip_zeroshot",
                    reasons=[f"OpenCLIP unavailable offline ({type(exc).__name__}); uniform fallback"],
                    display_name=getattr(tag_def, "display_name", "") or tag_key,
                )
                for tag_key, tag_def in tags_map.items()
            ]
