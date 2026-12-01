# IMPLEMENTATION.md — Living Implementation Map

> **Living Document:** This file records **only what is currently implemented** in the repository. Update it at the end of every completed task.
> Do **not** rely on `Implementation_Doc/` to understand existing code (those files are initial design drafts and may be outdated).

---

## 1. Current Repository Structure

```text
ILMU-Hackaton/
├── .gitattributes
├── .gitignore                     # Excludes Git_Ignore/, .venv/, .pytest_cache/, data/private/, caches, .env
├── AGENTS.md                      # Agent rules, source-of-truth hierarchy, architecture invariants
├── IMPLEMENTATION.md              # This file (living map of implemented code)
├── README.md
├── Implementation_Doc/            # Initial design reference archive (NOT current code docs)
├── reports/                       # Human-readable step reports only (agents must NOT read)
└── src/                           # All coding-related files, tests, configs, and venv live here
    ├── .venv/                     # Ignored local Python 3.13.5 venv (--system-site-packages)
    ├── pytest.ini                 # testpaths = tests, pythonpath = .
    ├── requirements-core.txt      # Core API, image, and test dependencies
    ├── requirements-ml.txt        # Step 3 offline ML dependencies (rapidocr-onnxruntime, open-clip-torch)
    ├── scripts/
    │   └── download_models.py     # One-time CLI to verify RapidOCR & cache OpenCLIP ViT-B-32 weights
    ├── app/
    │   ├── __init__.py
    │   ├── main.py                # FastAPI create_app(), registers all preprocessors & classifiers, CORS, handlers
    │   ├── api/
    │   │   ├── __init__.py
    │   │   ├── schemas.py         # Pydantic response & ApiErrorEnvelope schemas
    │   │   ├── routes_health.py   # GET /api/health
    │   │   ├── routes_pipeline.py # GET /api/pipeline/components
    │   │   └── routes_classify.py # POST /api/classify (extracts EXIF metadata via decode_image_with_metadata)
    │   ├── core/
    │   │   ├── __init__.py
    │   │   ├── interfaces.py      # PipelineContext, Prediction, StepTrace, Base*, registries
    │   │   ├── config_loader.py   # YAML config schemas, load/save helpers, component validation
    │   │   ├── orchestrator.py    # PipelineOrchestrator, initial_metadata, live overrides, debug thumbnails
    │   │   └── image_io.py        # InvalidImageError, decode_image_bytes(), decode_image_with_metadata()
    │   ├── preprocessors/
    │   │   ├── __init__.py        # Imports all 10 preprocessors + register_all_preprocessors()
    │   │   ├── noop.py            # @register_preprocessor("passthrough")
    │   │   ├── orientation.py     # @register_preprocessor("exif_orient")
    │   │   ├── resize.py          # @register_preprocessor("resize_normalize")
    │   │   ├── quality.py         # @register_preprocessor("quality_check")
    │   │   ├── crop.py            # @register_preprocessor("document_crop")
    │   │   ├── deskew.py          # @register_preprocessor("deskew")
    │   │   ├── denoise.py         # @register_preprocessor("denoise")
    │   │   ├── illumination.py    # @register_preprocessor("illumination_glare_fix")
    │   │   ├── contrast.py        # @register_preprocessor("clahe_contrast")
    │   │   └── ocr_view.py        # @register_preprocessor("ocr_binarize")
    │   ├── classifiers/
    │   │   ├── __init__.py        # Imports all 5 classifiers + register_all_classifiers()
    │   │   ├── stub.py            # @register_classifier("stub_classifier")
    │   │   ├── ocr_keyword.py     # @register_classifier("ocr_keyword") (RapidOCR + HR rules)
    │   │   ├── clip_zeroshot.py   # @register_classifier("clip_zeroshot") (OpenCLIP ViT-B-32 offline)
    │   │   ├── hybrid.py          # @register_classifier("hybrid_ensemble") (weighted fusion + regex boost)
    │   │   └── ollama_vlm.py      # @register_classifier("ollama_vlm") (optional loopback-only Ollama VLM)
    │   ├── postprocessors/
    │   │   └── __init__.py
    │   └── config/
    │       ├── pipeline.yaml      # Default 9-step OpenCV preprocessor chain + hybrid_ensemble
    │       └── tags.yaml          # 5 initial Malaysian HR document tags
    └── tests/
        ├── __init__.py
        ├── conftest.py                    # Synthetic HR document generators & fixtures (zero real PII)
        ├── test_fixtures_smoke.py         # Smoke tests for synthetic fixtures & image helpers
        ├── test_interfaces_registry.py    # Tests for PipelineContext isolation & plugin registries
        ├── test_config_loader.py          # Tests for YAML loading/saving & default pipeline validation
        ├── test_orchestrator.py           # Tests for orchestrator execution, overrides & thumbnails
        ├── test_api_skeleton.py           # FastAPI TestClient integration & error envelope tests
        ├── test_prep_orientation.py       # Tests for decode_image_with_metadata & exif_orient
        ├── test_prep_resize_quality.py    # Tests for resize_normalize & quality_check
        ├── test_prep_geometry.py          # Tests for document_crop & deskew
        ├── test_prep_enhance.py           # Tests for denoise, illumination_glare_fix & clahe_contrast
        ├── test_prep_ocr_view.py          # Tests for ocr_binarize multi-view isolation
        ├── test_step2_pipeline_e2e.py     # End-to-end 9-step pipeline & FastAPI EXIF tests
        ├── test_clf_ocr_keyword.py        # Tests for RapidOCR extraction, PDPA-safe reasons & rules
        ├── test_clf_clip_zeroshot.py      # Tests for OpenCLIP zero-shot offline classification & fallback
        ├── test_clf_hybrid.py             # Tests for hybrid weighted fusion & dynamic branch fallbacks
        ├── test_clf_ollama_vlm.py         # Tests for local loopback-only Ollama VLM & error handling
        └── test_step3_classifiers_e2e.py  # End-to-end 9-prep + hybrid_ensemble & API classifier tests
```

---

## 2. Implemented Modules & Symbols

| Module Path | Key Classes / Functions | Paired Test File | Status |
|---|---|---|---|
| `src/app/core/interfaces.py` | `Prediction`, `StepTrace`, `PipelineContext`, `BasePreprocessor`, `BaseClassifier`, `BasePostprocessor`, `PREPROCESSOR_REGISTRY`, `CLASSIFIER_REGISTRY`, `POSTPROCESSOR_REGISTRY`, `register_preprocessor`, `register_classifier`, `register_postprocessor`, `list_registered_components` | `src/tests/test_interfaces_registry.py` | Verified (`2 passed`) |
| `src/app/core/config_loader.py` | `StepConfig`, `ClassifierConfig`, `PipelineConfig`, `TagDefinition`, `TagsFileConfig`, `load_pipeline_config`, `load_tags_config`, `save_tags_config`, `validate_pipeline_components` | `src/tests/test_config_loader.py` | Verified (`3 passed`) |
| `src/app/core/orchestrator.py` | `PipelineOverrideError`, `encode_debug_thumbnail`, `PipelineOrchestrator` (`run(..., initial_metadata=...)`) | `src/tests/test_orchestrator.py` | Verified (`2 passed`) |
| `src/app/core/image_io.py` | `InvalidImageError`, `decode_image_with_metadata`, `decode_image_bytes` | `src/tests/test_prep_orientation.py`, `src/tests/test_api_skeleton.py` | Verified |
| `src/app/preprocessors/__init__.py` | `register_all_preprocessors` | `src/tests/test_config_loader.py`, `src/tests/test_step2_pipeline_e2e.py` | Verified |
| `src/app/preprocessors/noop.py` | `PassthroughPreprocessor` (`passthrough`) | `src/tests/test_api_skeleton.py` | Verified |
| `src/app/preprocessors/orientation.py` | `ExifOrientPreprocessor` (`exif_orient`) | `src/tests/test_prep_orientation.py` | Verified (`3 passed`) |
| `src/app/preprocessors/resize.py` | `ResizeNormalizePreprocessor` (`resize_normalize`) | `src/tests/test_prep_resize_quality.py` | Verified (`2 passed`) |
| `src/app/preprocessors/quality.py` | `QualityCheckPreprocessor` (`quality_check`) | `src/tests/test_prep_resize_quality.py` | Verified (`2 passed`) |
| `src/app/preprocessors/crop.py` | `DocumentCropPreprocessor` (`document_crop`) | `src/tests/test_prep_geometry.py` | Verified (`2 passed`) |
| `src/app/preprocessors/deskew.py` | `DeskewPreprocessor` (`deskew`), `estimate_skew_angle` | `src/tests/test_prep_geometry.py` | Verified (`2 passed`) |
| `src/app/preprocessors/denoise.py` | `DenoisePreprocessor` (`denoise`) | `src/tests/test_prep_enhance.py` | Verified (`3 passed`) |
| `src/app/preprocessors/illumination.py` | `IlluminationGlareFixPreprocessor` (`illumination_glare_fix`) | `src/tests/test_prep_enhance.py` | Verified (`3 passed`) |
| `src/app/preprocessors/contrast.py` | `ClaheContrastPreprocessor` (`clahe_contrast`) | `src/tests/test_prep_enhance.py` | Verified (`3 passed`) |
| `src/app/preprocessors/ocr_view.py` | `OcrBinarizePreprocessor` (`ocr_binarize`) | `src/tests/test_prep_ocr_view.py` | Verified (`2 passed`) |
| `src/app/classifiers/__init__.py` | `register_all_classifiers` | `src/tests/test_config_loader.py`, `src/tests/test_step3_classifiers_e2e.py` | Verified |
| `src/app/classifiers/stub.py` | `StubClassifier` (`stub_classifier`) | `src/tests/test_orchestrator.py`, `src/tests/test_step3_classifiers_e2e.py` | Verified |
| `src/app/classifiers/ocr_keyword.py` | `RapidOcrEngine`, `score_text_against_tags`, `OcrKeywordClassifier` (`ocr_keyword`) | `src/tests/test_clf_ocr_keyword.py` | Verified (`3 passed`) |
| `src/app/classifiers/clip_zeroshot.py` | `OpenClipBackend`, `ClipZeroShotClassifier` (`clip_zeroshot`) | `src/tests/test_clf_clip_zeroshot.py` | Verified (`3 passed`) |
| `src/app/classifiers/hybrid.py` | `HybridEnsembleClassifier` (`hybrid_ensemble`) | `src/tests/test_clf_hybrid.py`, `src/tests/test_step3_classifiers_e2e.py` | Verified (`5 passed`) |
| `src/app/classifiers/ollama_vlm.py` | `OllamaVlmClassifier` (`ollama_vlm`) | `src/tests/test_clf_ollama_vlm.py` | Verified (`2 passed`) |
| `src/app/api/schemas.py` | `HealthResponse`, `PredictionItem`, `StepTraceItem`, `ClassifyResponse`, `PipelineComponentsResponse`, `TagConfigSchema`, `ApiErrorDetail`, `ApiErrorEnvelope` | `src/tests/test_api_skeleton.py` | Verified |
| `src/app/api/routes_health.py` | `get_health` (`GET /api/health`) | `src/tests/test_api_skeleton.py` | Verified |
| `src/app/api/routes_pipeline.py` | `get_pipeline_components` (`GET /api/pipeline/components`) | `src/tests/test_api_skeleton.py`, `src/tests/test_step2_pipeline_e2e.py`, `src/tests/test_step3_classifiers_e2e.py` | Verified |
| `src/app/api/routes_classify.py` | `classify_document` (`POST /api/classify`) | `src/tests/test_api_skeleton.py`, `src/tests/test_step2_pipeline_e2e.py`, `src/tests/test_step3_classifiers_e2e.py` | Verified |
| `src/app/main.py` | `create_app`, `app` | `src/tests/test_api_skeleton.py`, `src/tests/test_step2_pipeline_e2e.py`, `src/tests/test_step3_classifiers_e2e.py` | Verified (`9 passed`) |
| `src/scripts/download_models.py` | `main` (CLI pre-caching RapidOCR & OpenCLIP weights) | *(verified directly)* | Verified |
| `src/tests/conftest.py` | `make_mykad_img`, `make_passport_img`, `make_receipt_img`, `make_mc_img`, `make_bank_statement_img`, `rgb_to_png_bytes`, `make_rotated_exif_jpeg_bytes`, `make_blurry_img`, `make_glare_img`, `make_tilted_doc_img`, `mykad_rgb`, `passport_rgb`, `receipt_rgb`, `mc_rgb`, `bank_statement_rgb` | `src/tests/test_fixtures_smoke.py` | Verified (`2 passed`) |

---

## 3. Registered Pipeline Components

### Stage 1 — Preprocessors (`@register_preprocessor`)
- `passthrough` — `PassthroughPreprocessor` (`src/app/preprocessors/noop.py`)
- `exif_orient` — `ExifOrientPreprocessor` (`src/app/preprocessors/orientation.py`)
- `resize_normalize` — `ResizeNormalizePreprocessor` (`src/app/preprocessors/resize.py`)
- `quality_check` — `QualityCheckPreprocessor` (`src/app/preprocessors/quality.py`)
- `document_crop` — `DocumentCropPreprocessor` (`src/app/preprocessors/crop.py`)
- `deskew` — `DeskewPreprocessor` (`src/app/preprocessors/deskew.py`)
- `denoise` — `DenoisePreprocessor` (`src/app/preprocessors/denoise.py`)
- `illumination_glare_fix` — `IlluminationGlareFixPreprocessor` (`src/app/preprocessors/illumination.py`)
- `clahe_contrast` — `ClaheContrastPreprocessor` (`src/app/preprocessors/contrast.py`)
- `ocr_binarize` — `OcrBinarizePreprocessor` (`src/app/preprocessors/ocr_view.py`)

### Stage 2 — Classifiers (`@register_classifier`)
- `stub_classifier` — `StubClassifier` (`src/app/classifiers/stub.py`)
- `ocr_keyword` — `OcrKeywordClassifier` (`src/app/classifiers/ocr_keyword.py`)
- `clip_zeroshot` — `ClipZeroShotClassifier` (`src/app/classifiers/clip_zeroshot.py`)
- `hybrid_ensemble` — `HybridEnsembleClassifier` (`src/app/classifiers/hybrid.py`)
- `ollama_vlm` — `OllamaVlmClassifier` (`src/app/classifiers/ollama_vlm.py`)

### Stage 3 — Post-Processors (`@register_postprocessor`)
*None implemented yet.*

---

## 4. Active API Endpoints & Config Files

### Active FastAPI Endpoints (`src/app/main.py`)
- `GET /api/health` → `HealthResponse` (`mode`, `offline_verified`, `loaded_classifier="hybrid_ensemble"`, `available_tags_count`)
- `GET /api/pipeline/components` → `PipelineComponentsResponse` (configured 9-step Stage 1 chain + `hybrid_ensemble` + all 10 preprocessors & 5 classifiers)
- `POST /api/classify?debug=false` → extracts EXIF orientation via `decode_image_with_metadata()`, runs the 3-stage pipeline with optional JSON `pipeline_override`, returns `ClassifyResponse` (or HTTP `400` `ApiErrorEnvelope`)

### Config Files Inside `src/`
- `src/app/config/pipeline.yaml` (default Stage 1 chain: 9 OpenCV preprocessors; Stage 2: `hybrid_ensemble` with `ViT-B-32` / `laion2b_s34b_b79k` `local_files_only: true`)
- `src/app/config/tags.yaml` (`IC_MyKad`, `Passport`, `Receipt`, `Medical_Certificate`, `Bank_Statement`)
- `src/pytest.ini` (`testpaths = tests`, `pythonpath = .`, `slow` marker)
- `src/requirements-core.txt` & `src/requirements-ml.txt`

---

## 5. Step Progress Tracker

| Step | Scope | Status |
|---|---|---|
| Step 1 | Core Skeleton, Config, Schemas & API Contract (`S1-T1` → `S1-T5`) | **Completed (`S1-T1` → `S1-T5` Done)** |
| Step 2 | Stage 1 OpenCV Modular Preprocessors & Multi-View Context (`S2-T1` → `S2-T6`) | **Completed (`S2-T1` → `S2-T6` Done)** |
| Step 3 | Stage 2 Offline Classifiers (OCR + Zero-Shot Visual + Ensemble) (`S3-T1` → `S3-T5`) | **Completed (`S3-T1` → `S3-T5` Done)** |
| Step 4 | Stage 3 Post-Processors, Confidence Gate & HR Export | Not Started |
| Step 5 | Dual-Mode (`local_offline` / `demo_sandbox`) & Synthetic Samples | Not Started |
| Step 6 | Frontend Integration, End-to-End Verification & Polish | Not Started |

---

## 6. Design Updates & Deviations Log

Record any intentional changes from the initial design here so agents and developers always follow the latest decisions.

- **Repo Setup:** Backend source code lives under root `src/` (rather than a separate `backend/` folder). `AGENTS.md` and `IMPLEMENTATION.md` are the authoritative guides for implemented code; `Implementation_Doc/` is treated strictly as an initial design archive, and `reports/` is strictly for human reading.
- **All Coding Artifacts Inside `src/` (`S1-T1`):** All coding-related files (`src/app/`, `src/tests/`, `src/pytest.ini`, `src/requirements-core.txt`, `src/requirements-ml.txt`, `src/scripts/`, and `src/.venv/`) live inside `src/`, keeping the repository root clean.
- **Windows `TestClient` Note (`S1-T5`):** On Windows, FastAPI's `TestClient` (`asyncio` `ProactorEventLoop` loopback self-pipe) must run outside the restricted sandbox (`BypassSandbox: true`) when invoking `pytest`.
- **EXIF Metadata Hook & Multi-View Preservation (`S2-T1` → `S2-T6`):** `decode_image_with_metadata()` extracts EXIF orientation without auto-transposing on load; `document_crop` skips contours touching `>= 3` outer frame edges; `illumination_glare_fix` (`max_glare_area_ratio=0.45`) and `clahe_contrast` operate strictly in CIE LAB `L`-channel.
- **Offline ML Weights, Caching & PDPA Safety (`S3-T1` → `S3-T5`):**
  - Selected OpenCLIP `ViT-B-32` (`laion2b_s34b_b79k`) cached once via `src/scripts/download_models.py`, enforced offline at runtime via `HF_HUB_OFFLINE=1` (`local_files_only=True`).
  - `OcrKeywordClassifier` never copies raw matched PII digits/strings into `Prediction.reasons[]`.
  - `HybridEnsembleClassifier` dynamically shifts to 100% Visual when OCR text is empty or 100% OCR when CLIP is unavailable, and `OllamaVlmClassifier` strictly blocks non-loopback URLs in `local_offline` mode.

---

## 7. Verified Run & Test Commands

- Virtual environment (`src/.venv`) includes Step 1 (`requirements-core.txt`) + Step 3 (`requirements-ml.txt`: `rapidocr-onnxruntime 1.2.3`, `open-clip-torch 4.2.2`) packages.
- One-time weight pre-cache helper (verified `OFFLINE_SANDBOX_OK` under `HF_HUB_OFFLINE=1` inside sandbox):
  - `.\src\.venv\Scripts\python.exe src/scripts/download_models.py`
- Verified zero-network offline tests (run **inside** restricted sandbox, including real RapidOCR + real cached OpenCLIP):
  - `.\src\.venv\Scripts\python.exe -m pytest -c src/pytest.ini --ignore=src/tests/test_api_skeleton.py --ignore=src/tests/test_step2_pipeline_e2e.py --ignore=src/tests/test_step3_classifiers_e2e.py -v` (**`31 passed in 29.84s`**)
- Verified full Step 1 + Step 2 + Step 3 test suite (run outside sandbox on Windows due to `TestClient` loopback socket):
  - `.\src\.venv\Scripts\python.exe -m pytest -c src/pytest.ini -v` (**`40 passed in 75.88s`**)
- Local backend server command (Swagger UI at `http://127.0.0.1:8000/docs`):
  - `.\src\.venv\Scripts\python.exe -m uvicorn app.main:app --app-dir src --reload --host 127.0.0.1 --port 8000`
