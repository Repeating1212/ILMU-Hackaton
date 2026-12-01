# Step 3 Implementation & Testing Guide (Stage 2: Zero-Training-Data Offline Classifiers)

> **Scope:** Design, implement, and verify Stage 2 offline document classifiers (`S3-T1` → `S3-T5`) inside `src/app/classifiers/`: RapidOCR + Malaysian HR keyword/regex matching (`ocr_keyword`), cached OpenCLIP zero-shot visual classification (`clip_zeroshot`), dynamic weighted fusion (`hybrid_ensemble`), and an optional local-only Ollama VLM hook (`ollama_vlm`).
> **Prerequisites:** Step 1 (`12 passed`) & Step 2 (`27 passed`) complete; `rapidocr-onnxruntime` (`1.2.3`) and `open-clip-torch` (`4.2.2`) installed in `src/.venv`; `ViT-B-32` (`laion2b_s34b_b79k`) verified cached for `HF_HUB_OFFLINE=1` zero-network execution.

---

## 1. Step 3 Goals & Architecture Invariants

1. **Zero Training Images Required:** Combine pre-trained offline OCR (`RapidOCR` ONNX models) + Malaysian HR domain keywords/regexes with pre-trained zero-shot visual embeddings (`OpenCLIP ViT-B-32`, `laion2b_s34b_b79k`).
2. **Strict Offline & PDPA Safety (`APP_MODE=local_offline`):**
   - `local_files_only=True` defaults to `True` in `local_offline` mode (`HF_HUB_OFFLINE=1` enforced during model loading so zero network requests ever occur).
   - `OllamaVlmClassifier` strictly enforces loopback-only endpoints (`127.0.0.1`, `localhost`, `::1`) in `local_offline` mode.
   - **No Raw PII Leakage in Explanations:** `Prediction.reasons` reports generic rule hits (e.g., `"Matched regex rule #1 for IC_MyKad"`, `"Matched keywords: KAD PENGENALAN, MYKAD"`) and **never** echoes raw matched digits such as NRIC or passport numbers.
3. **Multi-View Consumption:**
   - `OcrKeywordClassifier` prioritizes `ctx.views["ocr"]` (created by `ocr_binarize`), falling back to `ctx.current_rgb` when extracted text is shorter than `min_ocr_chars` (`view_mode="ocr_with_color_fallback"`).
   - `ClipZeroShotClassifier` always consumes the cleaned color image `ctx.current_rgb` (never `ctx.views["ocr"]`).
4. **Lazy Loading & Process-Wide Caching:**
   - Models are loaded lazily on first inference and cached in module-level caches (`_OCR_ENGINE_CACHE`, `_CLIP_MODEL_CACHE`, `_TEXT_FEATURE_CACHE`) so FastAPI startup stays instant and repeated requests/tests do not reload weights.
5. **Graceful Fallbacks:**
   - Blank images, unreadable text, missing optional weights/packages, or unreachable Ollama daemons never raise unhandled exceptions; classifiers return calibrated fallback predictions and record availability flags in `ctx.metadata`.

---

## 2. Target File Layout Inside `src/`

```text
src/
├── requirements-ml.txt                  # rapidocr-onnxruntime, open-clip-torch
├── scripts/
│   └── download_models.py               # One-time CLI to verify RapidOCR & cache ViT-B-32 weights
├── app/
│   ├── main.py                          # Updated: calls register_all_classifiers()
│   ├── classifiers/
│   │   ├── __init__.py                  # Updated: imports all 5 classifiers + register_all_classifiers()
│   │   ├── stub.py                      # Existing: @register_classifier("stub_classifier")
│   │   ├── ocr_keyword.py               # S3-T1: @register_classifier("ocr_keyword")
│   │   ├── clip_zeroshot.py             # S3-T2: @register_classifier("clip_zeroshot")
│   │   ├── hybrid.py                    # S3-T3: @register_classifier("hybrid_ensemble")
│   │   └── ollama_vlm.py                # S3-T4: @register_classifier("ollama_vlm")
│   └── config/
│       └── pipeline.yaml                # S3-T5: Stage 2 switched to hybrid_ensemble
└── tests/
    ├── conftest.py                      # Updated: adds make_bank_statement_img() & bank_statement_rgb
    ├── test_fixtures_smoke.py           # Updated: includes bank_statement_rgb smoke check
    ├── test_config_loader.py            # Updated: imports app.classifiers & asserts hybrid_ensemble
    ├── test_orchestrator.py             # Updated: imports app.classifiers alongside app.preprocessors
    ├── test_api_skeleton.py             # Updated: asserts hybrid_ensemble active & stub still registered
    ├── test_clf_ocr_keyword.py          # S3-T1 paired tests (mocked + real RapidOCR offline)
    ├── test_clf_clip_zeroshot.py        # S3-T2 paired tests (mocked + @pytest.mark.slow real CLIP)
    ├── test_clf_hybrid.py               # S3-T3 paired tests (fusion, regex boost & dynamic fallbacks)
    ├── test_clf_ollama_vlm.py           # S3-T4 paired tests (mocked local HTTP + non-local guard)
    └── test_step3_classifiers_e2e.py    # S3-T5 full 9-prep + hybrid_ensemble E2E & API tests
```

---

## 3. Task-by-Task Module Specifications (`S3-T1` → `S3-T5`)

### Task `S3-T1`: `src/app/classifiers/ocr_keyword.py` (`ocr_keyword`)
- **Plugin Name:** `"ocr_keyword"` (`OcrKeywordClassifier(BaseClassifier)`)
- **Params:**
  - `view_mode: str = "ocr_with_color_fallback"` (`"ocr"`, `"current_rgb"`, `"ocr_with_color_fallback"`)
  - `min_ocr_chars: int = 25`
  - `regex_weight: float = 0.55`
  - `keyword_weight: float = 0.45`
  - `min_line_score: float = 0.35`
  - `ocr_engine: Any = None` *(optional injected callable/engine for isolated unit tests)*
- **RapidOCR Engine Wrapper (`RapidOcrEngine`):**
  - Lazily instantiates `rapidocr_onnxruntime.RapidOCR()` once in `_OCR_ENGINE_CACHE`.
  - Accepts either 2D grayscale `(H, W)` or 3D RGB `(H, W, 3)` `uint8` arrays (converting RGB → BGR before passing to `RapidOCR` so color contrast is accurate).
  - Parses `[box, text, score]` tuples safely, filters lines below `min_line_score`, and returns `(joined_text, lines_list, avg_confidence)`.
- **Text Scoring (`score_text_against_tags(text, tags_config, regex_weight, keyword_weight)`):**
  - Normalizes `text` (collapsing multi-whitespace, keeping case-insensitive matching).
  - **Keyword score:** Counts distinct `keywords` present in `text.upper()` (`kw_score = min(1.0, len(matched_kws) / 2.0)`).
  - **Regex score:** Compiles each pattern in `regex_patterns` with `re.IGNORECASE`; if `rx_hits > 0`, `rx_score = min(1.0, 0.85 + 0.15 * (rx_hits - 1))` (with single regex match giving `1.0` when `len(regex_patterns) == 1`, i.e. `rx_score = 1.0` if `rx_hits >= 1` else `0.0`). Using `1.0` for `rx_hits >= 1` ensures a strong deterministic NRIC/MRZ/RM/MC pattern match achieves full `regex_weight`.
  - **Combined score:** `conf = min(0.99, round(regex_weight * rx_score + keyword_weight * kw_score, 4))`.
  - **PDPA-Safe Reasons:** Appends `"Matched keywords: ..."` (up to 3 keywords) and `"Matched regex rule #<idx> for <tag>"` (never raw matched text).
- **Metadata Written:**
  - `ctx.metadata["ocr_available"]` (`bool`)
  - `ctx.metadata["ocr_text"]` (`str`)
  - `ctx.metadata["ocr_lines"]` (`list[str]`)
  - `ctx.metadata["ocr_avg_confidence"]` (`float`)
  - `ctx.metadata["ocr_source_view"]` (`"ocr"`, `"current_rgb"`, or `"none"`)
  - `ctx.metadata["ocr_regex_hits"]` (`dict[str, int]`, per-tag count of regex rules matched)

### Task `S3-T2`: `src/app/classifiers/clip_zeroshot.py` (`clip_zeroshot`)
- **Plugin Name:** `"clip_zeroshot"` (`ClipZeroShotClassifier(BaseClassifier)`)
- **Params:**
  - `model_name: str = "ViT-B-32"`
  - `pretrained: str = "laion2b_s34b_b79k"`
  - `device: str = "cpu"`
  - `logit_scale: float = 25.0`
  - `local_files_only: bool | None = None` *(defaults to `True` when `APP_MODE != "demo_sandbox"`)*
  - `backend: Any = None` *(optional injected backend for isolated fast unit tests)*
- **OpenCLIP Backend (`OpenClipBackend`):**
  - Enforces `HF_HUB_OFFLINE=1` when `local_files_only` is `True`.
  - Caches `(model, preprocess, tokenizer)` in `_CLIP_MODEL_CACHE[(model_name, pretrained, device)]`.
  - Caches normalized per-tag text embeddings in `_TEXT_FEATURE_CACHE` keyed by `(model_name, pretrained, tags_signature)`:
    - For each tag, encodes `tag_def.visual_prompts` (or `[f"a photo of a {tag_def.display_name}"]` if empty), L2-normalizes each prompt embedding, averages across prompts, and L2-normalizes the resulting prototype vector.
  - Encodes `Image.fromarray(ctx.current_rgb, mode="RGB")` inside `torch.inference_mode()`, computes cosine similarities against each tag prototype, multiplies by `logit_scale`, and applies `softmax` to produce calibrated probabilities summing to `1.0`.
- **Safe Fallback:** If `open_clip` or cached weights fail to load (e.g., missing cache offline), sets `ctx.metadata["clip_available"] = False`, `ctx.metadata["clip_error"] = ...`, and returns uniform `1 / N` fallback predictions with explanatory reason without raising.
- **Metadata Written:**
  - `ctx.metadata["clip_available"]` (`bool`)
  - `ctx.metadata["clip_model"]` (`f"{model_name}:{pretrained}"`)

### Task `S3-T3`: `src/app/classifiers/hybrid.py` (`hybrid_ensemble`)
- **Plugin Name:** `"hybrid_ensemble"` (`HybridEnsembleClassifier(BaseClassifier)`)
- **Params:**
  - `ocr_weight: float = 0.55`
  - `visual_weight: float = 0.45`
  - `regex_boost: float = 0.25`
  - `ocr_params: dict[str, Any] = {}`
  - `visual_params: dict[str, Any] = {}`
  - `ocr_classifier: BaseClassifier | None = None` *(optional injection for unit tests)*
  - `visual_classifier: BaseClassifier | None = None` *(optional injection for unit tests)*
- **Fusion & Dynamic Re-Weighting Logic:**
  1. Runs `ocr_classifier.classify(ctx)` and `visual_classifier.classify(ctx)` (safely catching any unexpected exception from either branch and marking that branch inactive).
  2. Checks active status:
     - `ocr_active`: `ctx.metadata.get("ocr_available", True)` AND (`len(ctx.metadata.get("ocr_text", "").strip()) > 0` OR `max(ocr_scores) > 0.0`).
     - `visual_active`: `ctx.metadata.get("clip_available", True)` AND `max(visual_scores) > 0.0`.
  3. Dynamic weights:
     - Both active: `(w_ocr, w_vis)` normalized from `(ocr_weight, visual_weight)`.
     - OCR-only active: `(1.0, 0.0)`.
     - Visual-only active: `(0.0, 1.0)`.
     - Neither active (e.g., blank image & no CLIP): uniform low confidence (`<= 0.20`) with `"No OCR text or visual signal detected"`.
  4. Per-tag score:
     - `base = w_ocr * ocr_score[tag] + w_vis * vis_score[tag]`
     - Deterministic regex boost: if `ctx.metadata.get("ocr_regex_hits", {}).get(tag, 0) > 0`, add `regex_boost` (capped at `0.99`).
  5. Merges top non-empty `reasons[]` from OCR and Visual predictions plus ensemble summary (`"Hybrid score (ocr=..., visual=...)"` and regex boost note if triggered).
  6. Stores `ctx.metadata["ensemble_weights"] = {"ocr": round(w_ocr, 3), "visual": round(w_vis, 3)}`.

### Task `S3-T4`: `src/app/classifiers/ollama_vlm.py` (`ollama_vlm`)
- **Plugin Name:** `"ollama_vlm"` (`OllamaVlmClassifier(BaseClassifier)`)
- **Params:**
  - `base_url: str = "http://127.0.0.1:11434"`
  - `model: str = "llava:7b"`
  - `timeout_s: float = 15.0`
  - `http_client: Any = None` *(optional injected callable `(url, payload, timeout_s) -> dict` for unit tests)*
- **Behavior:**
  - Validates `base_url` hostname is strictly loopback (`127.0.0.1`, `localhost`, `::1`) whenever `APP_MODE != "demo_sandbox"` (blocks external URLs without making any network call, setting `ollama_available = False`).
  - Encodes `ctx.current_rgb` as base64 JPEG (resized max side 768) and posts to `/api/generate` (`stream: False`) prompting JSON `{"tag": "<tag>", "confidence": 0.0-1.0, "reason": "..."}`.
  - Parses JSON robustly (including markdown code fences), maps predicted tag to valid `tags_config.tags`, and distributes remaining confidence across other tags.
  - On any connection error, timeout, or invalid JSON, safely degrades with `ollama_available = False` and uniform low-confidence fallback predictions.

### Task `S3-T5`: Registry Wiring, Default `pipeline.yaml`, Test Updates & E2E Tests
- **`src/app/classifiers/__init__.py`:** Imports `stub`, `ocr_keyword`, `clip_zeroshot`, `hybrid`, `ollama_vlm` and exports `register_all_classifiers()`.
- **`src/app/main.py`:** Calls `register_all_classifiers()` right after `register_all_preprocessors()`.
- **`src/app/config/pipeline.yaml`:** Keeps the 9-step Stage 1 preprocessor chain and sets Stage 2 to:
  ```yaml
  classifier:
    name: hybrid_ensemble
    params:
      ocr_weight: 0.55
      visual_weight: 0.45
      regex_boost: 0.25
      ocr_params:
        view_mode: ocr_with_color_fallback
        min_ocr_chars: 25
      visual_params:
        model_name: ViT-B-32
        pretrained: laion2b_s34b_b79k
        device: cpu
        local_files_only: true
  ```
- **Synthetic Bank Statement Fixture (`src/tests/conftest.py`):** Adds `make_bank_statement_img()` and `@pytest.fixture bank_statement_rgb` (zero real PII) so all 5 HR tags are tested end-to-end.

---

## 4. Pre-Coding Recheck Checklist

- [x] **Offline Packages & Weights Verified:** `rapidocr-onnxruntime 1.2.3` and `open-clip-torch 4.2.2` installed; `ViT-B-32` (`laion2b_s34b_b79k`) cached and verified passing with `HF_HUB_OFFLINE=1` inside the zero-network sandbox (`OFFLINE_SANDBOX_OK`).
- [x] **Existing Test Compatibility:** Checked `test_config_loader.py`, `test_orchestrator.py`, `test_api_skeleton.py`, and `test_step2_pipeline_e2e.py`:
  - `test_config_loader.py` & `test_api_skeleton.py` updated cleanly to expect default `hybrid_ensemble` while confirming `stub_classifier` remains registered.
  - `test_orchestrator.py` & `test_step2_pipeline_e2e.py` import `app.classifiers` (`register_all_classifiers`) so default `pipeline.yaml` resolves cleanly.
  - All 5 synthetic HR documents (`IC_MyKad`, `Passport`, `Receipt`, `Medical_Certificate`, `Bank_Statement`) contain crisp, realistic HR text & visual cues so `hybrid_ensemble` classifies every single one accurately.
- [x] **PDPA Guarantee:** Verified regex hits in `ocr_keyword.py` never copy raw matched text/digits into `Prediction.reasons`.
- [x] **Zero-Network + Full Windows Test Execution:** Non-`TestClient` tests (including real RapidOCR and real cached OpenCLIP inference!) run inside the sandbox (`BypassSandbox: false`) as empirical zero-network proof; the full suite including FastAPI `TestClient` endpoints runs with `BypassSandbox: true`.
