# Step 3 Implementation Report

> **Audience:** Human readers only. Agents are instructed via `AGENTS.md` not to read `reports/`.

---

## Introduction — What Needs to Be Done

The goal of **Step 3** is to replace the Step 1 stub classifier with **zero-training-data offline AI classifiers** (`S3-T1` → `S3-T5`) inside `src/app/classifiers/` so the backend accurately classifies Malaysian HR documents (`IC_MyKad`, `Passport`, `Receipt`, `Medical_Certificate`, `Bank_Statement`) with **zero external image uploads**. Specifically, Step 3 needs to:

1. **Install Offline ML Dependencies & Cache Weights (`requirements-ml.txt`, `scripts/download_models.py`):** Install `rapidocr-onnxruntime` and `open-clip-torch` into `src/.venv`, pre-cache OpenCLIP `ViT-B-32` (`laion2b_s34b_b79k`), and prove zero-network loading under `HF_HUB_OFFLINE=1`.
2. **Write & Recheck Design Doc (`Implementation_Doc/Step3_Offline_Classifiers_Guide.md`):** Document scoring formulas, lazy caching, PDPA-safe reasons, dynamic fallback rules, and paired test coverage before coding.
3. **`S3-T1` — RapidOCR + HR Rules (`ocr_keyword`):** Extract text primarily from `ctx.views["ocr"]` (falling back to color `ctx.current_rgb` when sparse), match Malaysian HR keywords and regex patterns without leaking raw NRIC/MRZ PII into `reasons[]`, and populate OCR metadata.
4. **`S3-T2` — Zero-Shot Visual Classifier (`clip_zeroshot`):** Run cached OpenCLIP `ViT-B-32` strictly on color `ctx.current_rgb` with `local_files_only=True` and prompt-ensembled text prototypes from `tags.yaml`.
5. **`S3-T3` — Hybrid Ensemble (`hybrid_ensemble`):** Fuse OCR + Visual confidence scores (`0.55` / `0.45`) plus deterministic regex boosts (`+0.25`), dynamically re-weighting if either branch has no signal.
6. **`S3-T4` — Local-Only Ollama VLM Hook (`ollama_vlm`):** Add an optional multimodal classifier restricted strictly to loopback hosts (`127.0.0.1` / `localhost`) in `local_offline` mode.
7. **`S3-T5` — Registry Wiring, Config & E2E Tests:** Export `register_all_classifiers()`, set `hybrid_ensemble` as the default Stage 2 classifier in `src/app/config/pipeline.yaml`, add a synthetic `Bank_Statement` fixture, and verify all unit, zero-network offline, and FastAPI E2E tests pass.

---

## Status Summary

| Task | Scope | Status |
|---|---|---|
| Phase 0 | `requirements-ml.txt`, `scripts/download_models.py`, cached `ViT-B-32`, `HF_HUB_OFFLINE=1` verified | Completed |
| Step 3 Planning Doc | `Implementation_Doc/Step3_Offline_Classifiers_Guide.md` written & rechecked | Completed |
| `S3-T1` | `ocr_keyword.py` (`RapidOcrEngine`, `OcrKeywordClassifier`) + `test_clf_ocr_keyword.py` | Completed |
| `S3-T2` | `clip_zeroshot.py` (`OpenClipBackend`, `ClipZeroShotClassifier`) + `test_clf_clip_zeroshot.py` | Completed |
| `S3-T3` | `hybrid.py` (`HybridEnsembleClassifier`) + `test_clf_hybrid.py` | Completed |
| `S3-T4` | `ollama_vlm.py` (`OllamaVlmClassifier`) + `test_clf_ollama_vlm.py` | Completed |
| `S3-T5` | `classifiers/__init__.py`, `main.py`, `pipeline.yaml`, `Bank_Statement` fixture & E2E tests | Completed |

---

## Implementation Details

### 1. Offline Dependencies & Weight Pre-Caching
- Added `src/requirements-ml.txt` (`rapidocr-onnxruntime`, `open-clip-torch`) and `src/scripts/download_models.py`.
- Installed `rapidocr-onnxruntime 1.2.3` and `open-clip-torch 4.2.2` into `src/.venv` (reusing system `torch 2.9.0+cpu` and `torchvision 0.24.0+cpu`).
- Pre-cached `ViT-B-32` (`laion2b_s34b_b79k`) locally and verified `OFFLINE_SANDBOX_OK` inside the zero-network sandbox with `HF_HUB_OFFLINE=1`.

### 2. `S3-T1`: RapidOCR + HR Keyword/Regex Classifier (`src/app/classifiers/ocr_keyword.py`)
- **`RapidOcrEngine`:** Lazily loads and caches `RapidOCR()` ONNX models, supports both 2D `views["ocr"]` and 3D RGB `current_rgb` (converted to BGR), filters low-confidence lines, and returns extracted text, lines, and average confidence.
- **`OcrKeywordClassifier` (`ocr_keyword`):** Uses `view_mode="ocr_with_color_fallback"` (`min_ocr_chars=25`), scores keywords (`0.45`) + compiled case-insensitive regex rules (`0.55`), records `ocr_text`, `ocr_lines`, `ocr_source_view`, `ocr_avg_confidence`, and `ocr_regex_hits`, and formats **PDPA-safe reasons** that never echo raw NRIC/passport numbers.

### 3. `S3-T2`: OpenCLIP Zero-Shot Classifier (`src/app/classifiers/clip_zeroshot.py`)
- **`OpenClipBackend`:** Caches `ViT-B-32` (`laion2b_s34b_b79k`) and averaged L2-normalized prompt embeddings from `tags.yaml`, enforcing `HF_HUB_OFFLINE=1` when `local_files_only=True`.
- **`ClipZeroShotClassifier` (`clip_zeroshot`):** Consumes color `ctx.current_rgb` exclusively (never `views["ocr"]`), calibrates cosine similarities via temperature-scaled softmax, and degrades gracefully (`clip_available=False`) if offline weights are missing.

### 4. `S3-T3`: Hybrid Weighted Ensemble (`src/app/classifiers/hybrid.py`)
- **`HybridEnsembleClassifier` (`hybrid_ensemble`):** Combines `ocr_keyword` (`0.55`) and `clip_zeroshot` (`0.45`) with a deterministic `+0.25` regex match boost, dynamic re-weighting (`100% Visual` when OCR text is empty; `100% OCR` when CLIP is unavailable; low-confidence fallback when neither has signal), and merged `reasons[]`.

### 5. `S3-T4`: Optional Local-Only Ollama VLM Hook (`src/app/classifiers/ollama_vlm.py`)
- **`OllamaVlmClassifier` (`ollama_vlm`):** Blocks non-loopback endpoints in `local_offline` mode before any network request, parses fenced JSON responses from local `127.0.0.1:11434`, and degrades safely when no local Ollama server is running.

### 6. `S3-T5`: Wiring, Default Pipeline & 5-Tag Fixtures
- Updated `src/app/classifiers/__init__.py` (`register_all_classifiers()`), `src/app/main.py`, and `src/app/config/pipeline.yaml` (default Stage 2 classifier set to `hybrid_ensemble`, keeping `stub_classifier` registered for overrides).
- Added synthetic zero-PII `make_bank_statement_img()` / `bank_statement_rgb` to `src/tests/conftest.py`.

---

## Testing & Verification

1. **Zero-Network Offline Suite (Executed Inside Restricted Sandbox):**
   ```powershell
   .\src\.venv\Scripts\python.exe -m pytest -c src/pytest.ini --ignore=src/tests/test_api_skeleton.py --ignore=src/tests/test_step2_pipeline_e2e.py --ignore=src/tests/test_step3_classifiers_e2e.py -v
   ```
   Result: **`31 passed in 29.84s`** (proving real RapidOCR + real cached OpenCLIP execute with zero network access).

2. **Full Step 1 + Step 2 + Step 3 Suite (Outside Sandbox for Windows `TestClient` Loopback Socket):**
   ```powershell
   .\src\.venv\Scripts\python.exe -m pytest -c src/pytest.ini -v
   ```
   Result: **`40 passed in 75.88s`** (zero failures, zero warnings) across all 16 test files:

| Test File | Tests | Scope Verified | Result |
|---|---|---|---|
| `src/tests/test_fixtures_smoke.py` | 2 | Synthetic HR generators (5 docs) & helpers | Passed |
| `src/tests/test_interfaces_registry.py` | 2 | Multi-view `PipelineContext` & plugin registries | Passed |
| `src/tests/test_config_loader.py` | 3 | YAML config validation (`9` preps + `hybrid_ensemble`) | Passed |
| `src/tests/test_orchestrator.py` | 2 | Stage execution, overrides & debug thumbnails | Passed |
| `src/tests/test_api_skeleton.py` | 3 | `/api/health`, `/components`, `/classify`, error envelopes | Passed |
| `src/tests/test_prep_orientation.py` | 3 | EXIF decode & lossless `1..8` orientation transposes | Passed |
| `src/tests/test_prep_resize_quality.py` | 2 | Resize normalization & blur/dark/glare checks | Passed |
| `src/tests/test_prep_geometry.py` | 2 | Document boundary crop & `+8°`/`-7°` deskew | Passed |
| `src/tests/test_prep_enhance.py` | 3 | Denoise, LAB glare suppression & CLAHE contrast | Passed |
| `src/tests/test_prep_ocr_view.py` | 2 | 2D `{0, 255}` `views["ocr"]` & color isolation | Passed |
| `src/tests/test_step2_pipeline_e2e.py` | 3 | Full 9-step OpenCV pipeline & EXIF API integration | Passed |
| `src/tests/test_clf_ocr_keyword.py` | 3 | Mocked + real RapidOCR across all 5 HR tags, PDPA safety | Passed |
| `src/tests/test_clf_clip_zeroshot.py` | 3 | Mocked + real offline OpenCLIP (`local_files_only=True`) | Passed |
| `src/tests/test_clf_hybrid.py` | 2 | Weighted fusion, regex boost & dynamic fallbacks | Passed |
| `src/tests/test_clf_ollama_vlm.py` | 2 | Local Ollama JSON parsing, loopback guard & error safety | Passed |
| `src/tests/test_step3_classifiers_e2e.py` | 3 | 9-prep + `hybrid_ensemble` on 5 docs, overrides & API E2E | Passed |

---

## How to Review Real Offline AI Classification

1. Start the local backend server from the repository root:
   ```powershell
   .\src\.venv\Scripts\python.exe -m uvicorn app.main:app --app-dir src --reload --host 127.0.0.1 --port 8000
   ```
2. Open **`http://127.0.0.1:8000/docs`**:
   - **`GET /api/health`** → confirms `"loaded_classifier": "hybrid_ensemble"` and `"offline_verified": true`.
   - **`GET /api/pipeline/components`** → confirms all 10 preprocessors and 5 classifiers (`hybrid_ensemble`, `ocr_keyword`, `clip_zeroshot`, `ollama_vlm`, `stub_classifier`).
   - **`POST /api/classify?debug=true`** → upload any test document to inspect real OCR text extraction (`metadata.ocr_text`), OpenCLIP similarity + ensemble `reasons[]`, `primary_tag`, and all 9 OpenCV preprocessing thumbnails.

---

## Conclusion — What Has Been Done

**Step 3 (`S3-T1` → `S3-T5`) is complete and verified.** The backend now runs real, zero-training-data offline AI classification combining RapidOCR + Malaysian HR keyword/regex rules (`ocr_keyword`), cached OpenCLIP `ViT-B-32` zero-shot visual similarity (`clip_zeroshot`), weighted fusion with regex boosting (`hybrid_ensemble`), and an optional loopback-only Ollama VLM hook (`ollama_vlm`). All **40 tests across 16 test files pass** (including zero-network offline execution inside the sandbox), `IMPLEMENTATION.md` is updated, and the backend is ready for **Step 4** (Stage 3 post-processors, confidence gating, and HR export).
