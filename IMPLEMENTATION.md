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
    │   ├── main.py                # FastAPI create_app(), registers all 3 stages, doc_store, routers, handlers
    │   ├── api/
    │   │   ├── __init__.py
    │   │   ├── schemas.py         # Pydantic schemas for health, classify, batch, tags CRUD, export, errors
    │   │   ├── routes_health.py   # GET /api/health
    │   │   ├── routes_pipeline.py # GET /api/pipeline/components
    │   │   ├── routes_classify.py # POST /api/classify, POST /api/classify/batch
    │   │   ├── routes_tags.py     # GET /api/tags, PUT /api/tags/{tag_id}, DELETE /api/tags/{tag_id}
    │   │   └── routes_export.py   # POST /api/export, DELETE /api/session/clear
    │   ├── core/
    │   │   ├── __init__.py
    │   │   ├── interfaces.py      # PipelineContext, Prediction, StepTrace, Base*, registries
    │   │   ├── config_loader.py   # YAML config schemas, load/save helpers, component validation
    │   │   ├── orchestrator.py    # PipelineOrchestrator, initial_metadata, live overrides, debug thumbnails
    │   │   ├── image_io.py        # InvalidImageError, decode_image_bytes(), decode_image_with_metadata()
    │   │   └── exporter.py        # EphemeralDocumentStore, ExportError, CSV/ZIP/EXIF-ZIP builders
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
    │   │   ├── __init__.py        # Imports all 2 post-processors + register_all_postprocessors()
    │   │   ├── tag_selector.py    # @register_postprocessor("tag_selector")
    │   │   └── confidence_gate.py # @register_postprocessor("confidence_gate")
    │   └── config/
    │       ├── pipeline.yaml      # Default 9 preps + hybrid_ensemble + tag_selector + confidence_gate
    │       └── tags.yaml          # 5 initial Malaysian HR document tags
    └── tests/
        ├── __init__.py
        ├── conftest.py                     # Synthetic HR document generators & fixtures (zero real PII)
        ├── test_fixtures_smoke.py          # Smoke tests for synthetic fixtures & image helpers
        ├── test_interfaces_registry.py     # Tests for PipelineContext isolation & plugin registries
        ├── test_config_loader.py           # Tests for YAML loading/saving & default pipeline validation
        ├── test_orchestrator.py            # Tests for orchestrator execution, overrides & thumbnails
        ├── test_api_skeleton.py            # FastAPI TestClient integration & error envelope tests
        ├── test_prep_orientation.py        # Tests for decode_image_with_metadata & exif_orient
        ├── test_prep_resize_quality.py     # Tests for resize_normalize & quality_check
        ├── test_prep_geometry.py           # Tests for document_crop & deskew
        ├── test_prep_enhance.py            # Tests for denoise, illumination_glare_fix & clahe_contrast
        ├── test_prep_ocr_view.py           # Tests for ocr_binarize multi-view isolation
        ├── test_step2_pipeline_e2e.py      # End-to-end 9-step pipeline & FastAPI EXIF tests
        ├── test_clf_ocr_keyword.py         # Tests for RapidOCR extraction, PDPA-safe reasons & rules
        ├── test_clf_clip_zeroshot.py       # Tests for OpenCLIP zero-shot offline classification & fallback
        ├── test_clf_hybrid.py              # Tests for hybrid weighted fusion & dynamic branch fallbacks
        ├── test_clf_ollama_vlm.py          # Tests for local loopback-only Ollama VLM & error handling
        ├── test_step3_classifiers_e2e.py   # End-to-end 9-prep + hybrid_ensemble & API classifier tests
        ├── test_postprocessors.py          # Tests for tag_selector & confidence_gate
        ├── test_exporter.py                # Tests for EphemeralDocumentStore & ZIP/CSV/EXIF exporters
        └── test_api_batch_tags_export.py   # API tests for /classify/batch, /tags CRUD, /export & /session/clear
```

---

## 2. Implemented Modules & Symbols

| Module Path | Key Classes / Functions | Paired Test File | Status |
|---|---|---|---|
| `src/app/core/interfaces.py` | `Prediction`, `StepTrace`, `PipelineContext`, `BasePreprocessor`, `BaseClassifier`, `BasePostprocessor`, `PREPROCESSOR_REGISTRY`, `CLASSIFIER_REGISTRY`, `POSTPROCESSOR_REGISTRY`, `register_*`, `list_registered_components` | `src/tests/test_interfaces_registry.py` | Verified (`2 passed`) |
| `src/app/core/config_loader.py` | `StepConfig`, `ClassifierConfig`, `PipelineConfig`, `TagDefinition`, `TagsFileConfig`, `load_pipeline_config`, `load_tags_config`, `save_tags_config`, `validate_pipeline_components` | `src/tests/test_config_loader.py` | Verified (`3 passed`) |
| `src/app/core/orchestrator.py` | `PipelineOverrideError`, `encode_debug_thumbnail`, `PipelineOrchestrator` | `src/tests/test_orchestrator.py` | Verified (`2 passed`) |
| `src/app/core/image_io.py` | `InvalidImageError`, `decode_image_with_metadata`, `decode_image_bytes` | `src/tests/test_prep_orientation.py`, `src/tests/test_api_skeleton.py` | Verified |
| `src/app/core/exporter.py` | `ExportError`, `StoredDocument`, `EphemeralDocumentStore`, `ExportItem`, `sanitize_path_segment`, `build_csv_export`, `build_zip_folders_export`, `build_exif_zip_export` | `src/tests/test_exporter.py` | Verified (`3 passed`) |
| `src/app/preprocessors/*` | `register_all_preprocessors`, `passthrough`, `exif_orient`, `resize_normalize`, `quality_check`, `document_crop`, `deskew`, `denoise`, `illumination_glare_fix`, `clahe_contrast`, `ocr_binarize` | `src/tests/test_prep_*.py`, `src/tests/test_step2_pipeline_e2e.py` | Verified |
| `src/app/classifiers/*` | `register_all_classifiers`, `stub_classifier`, `ocr_keyword`, `clip_zeroshot`, `hybrid_ensemble`, `ollama_vlm` | `src/tests/test_clf_*.py`, `src/tests/test_step3_classifiers_e2e.py` | Verified |
| `src/app/postprocessors/__init__.py` | `register_all_postprocessors` | `src/tests/test_config_loader.py` | Verified |
| `src/app/postprocessors/tag_selector.py` | `TagSelectorPostprocessor` (`tag_selector`) | `src/tests/test_postprocessors.py` | Verified (`2 passed`) |
| `src/app/postprocessors/confidence_gate.py` | `ConfidenceGatePostprocessor` (`confidence_gate`) | `src/tests/test_postprocessors.py` | Verified |
| `src/app/api/schemas.py` | `HealthResponse`, `ClassifyResponse`, `BatchClassifyResponse`, `PipelineComponentsResponse`, `TagConfigSchema`, `TagsListResponse`, `TagResponse`, `TagDeleteResponse`, `ExportRequest`, `SessionClearResponse`, `ApiErrorEnvelope` | `src/tests/test_api_*.py` | Verified |
| `src/app/api/routes_health.py` | `get_health` (`GET /api/health`) | `src/tests/test_api_skeleton.py` | Verified |
| `src/app/api/routes_pipeline.py` | `get_pipeline_components` (`GET /api/pipeline/components`) | `src/tests/test_api_skeleton.py` | Verified |
| `src/app/api/routes_classify.py` | `classify_document` (`POST /api/classify`), `classify_batch` (`POST /api/classify/batch`) | `src/tests/test_api_skeleton.py`, `src/tests/test_api_batch_tags_export.py` | Verified |
| `src/app/api/routes_tags.py` | `TagManagementError`, `list_tags` (`GET /api/tags`), `upsert_tag` (`PUT /api/tags/{tag_id}`), `delete_tag` (`DELETE /api/tags/{tag_id}`) | `src/tests/test_api_batch_tags_export.py` | Verified |
| `src/app/api/routes_export.py` | `export_documents` (`POST /api/export`), `clear_session` (`DELETE /api/session/clear`) | `src/tests/test_api_batch_tags_export.py` | Verified |
| `src/app/main.py` | `create_app`, `app` | `src/tests/test_api_skeleton.py`, `src/tests/test_api_batch_tags_export.py` | Verified |
| `src/scripts/download_models.py` | `main` (CLI pre-caching RapidOCR & OpenCLIP weights) | *(verified directly)* | Verified |
| `src/tests/conftest.py` | `make_mykad_img`, `make_passport_img`, `make_receipt_img`, `make_mc_img`, `make_bank_statement_img`, `rgb_to_png_bytes`, `make_rotated_exif_jpeg_bytes`, `make_blurry_img`, `make_glare_img`, `make_tilted_doc_img`, fixtures | `src/tests/test_fixtures_smoke.py` | Verified (`2 passed`) |

---

## 3. Registered Pipeline Components

### Stage 1 — Preprocessors (`@register_preprocessor`)
- `passthrough`, `exif_orient`, `resize_normalize`, `quality_check`, `document_crop`, `deskew`, `denoise`, `illumination_glare_fix`, `clahe_contrast`, `ocr_binarize`

### Stage 2 — Classifiers (`@register_classifier`)
- `stub_classifier`, `ocr_keyword`, `clip_zeroshot`, `hybrid_ensemble`, `ollama_vlm`

### Stage 3 — Post-Processors (`@register_postprocessor`)
- `tag_selector` — `TagSelectorPostprocessor` (`src/app/postprocessors/tag_selector.py`)
- `confidence_gate` — `ConfidenceGatePostprocessor` (`src/app/postprocessors/confidence_gate.py`)

---

## 4. Active API Endpoints & Config Files

### Active FastAPI Endpoints (`src/app/main.py`)
- `GET /api/health` → `HealthResponse` (`mode`, `offline_verified`, `loaded_classifier="hybrid_ensemble"`, `available_tags_count`)
- `GET /api/pipeline/components` → `PipelineComponentsResponse` (configured 9 preps + `hybrid_ensemble` + 2 post-processors, plus all available plugins)
- `POST /api/classify?debug=false` → classifies single image, stores bytes in `EphemeralDocumentStore`, returns `ClassifyResponse`
- `POST /api/classify/batch?debug=false` → classifies multi-file upload with per-file error isolation, returns `BatchClassifyResponse`
- `GET /api/tags` / `PUT /api/tags/{tag_id}` / `DELETE /api/tags/{tag_id}` → lists, validates, persists, and live-reloads HR tags
- `POST /api/export` → builds in-memory `zip_folders`, `csv`, or `exif_zip` download (honoring manual overrides & purging exported bytes when `clear_after_export=true`)
- `DELETE /api/session/clear` → purges all stored documents from RAM

### Config Files Inside `src/`
- `src/app/config/pipeline.yaml` (9 OpenCV preprocessors → `hybrid_ensemble` → `tag_selector` → `confidence_gate`)
- `src/app/config/tags.yaml` (`IC_MyKad`, `Passport`, `Receipt`, `Medical_Certificate`, `Bank_Statement`)
- `src/pytest.ini`, `src/requirements-core.txt`, `src/requirements-ml.txt`

---

## 5. Step Progress Tracker

| Step | Scope | Status |
|---|---|---|
| Step 1 | Core Skeleton, Config, Schemas & API Contract (`S1-T1` → `S1-T5`) | **Completed (`S1-T1` → `S1-T5` Done)** |
| Step 2 | Stage 1 OpenCV Modular Preprocessors & Multi-View Context (`S2-T1` → `S2-T6`) | **Completed (`S2-T1` → `S2-T6` Done)** |
| Step 3 | Stage 2 Offline Classifiers (OCR + Zero-Shot Visual + Ensemble) (`S3-T1` → `S3-T5`) | **Completed (`S3-T1` → `S3-T5` Done)** |
| Step 4 | Stage 3 Post-Processors, Batch, Tags CRUD & HR Export (`S4-T1` → `S4-T5`) | **Completed (`S4-T1` → `S4-T5` Done)** |
| Step 5 | Dual-Mode (`local_offline` / `demo_sandbox`) & Synthetic Samples | Not Started |
| Step 6 | Frontend Integration, End-to-End Verification & Polish | Not Started |

---

## 6. Design Updates & Deviations Log

Record any intentional changes from the initial design here so agents and developers always follow the latest decisions.

- **Repo Setup:** Backend source code lives under root `src/` (rather than a separate `backend/` folder). `AGENTS.md` and `IMPLEMENTATION.md` are the authoritative guides for implemented code; `Implementation_Doc/` is treated strictly as an initial design archive, and `reports/` is strictly for human reading.
- **All Coding Artifacts Inside `src/` (`S1-T1`):** All coding-related files (`src/app/`, `src/tests/`, `src/pytest.ini`, `src/requirements-*.txt`, `src/scripts/`, and `src/.venv/`) live inside `src/`.
- **Windows `TestClient` Note (`S1-T5`):** On Windows, FastAPI's `TestClient` (`asyncio` `ProactorEventLoop` loopback self-pipe) must run outside the restricted sandbox (`BypassSandbox: true`).
- **Step 2 & 3 Decisions:** `decode_image_with_metadata()` extracts EXIF orientation cleanly; `document_crop` guards against internal header-band cropping; LAB `L`-channel glare/CLAHE preserves color cues; `ViT-B-32` (`laion2b_s34b_b79k`) runs offline under `HF_HUB_OFFLINE=1` with PDPA-safe reasons.
- **Zero-Retention RAM Store & Live Tag Reload (`S4-T1` → `S4-T5`):**
  - `EphemeralDocumentStore` holds uploaded image bytes solely in a bounded-capacity (`100` items), TTL-expiring (`900s`) in-memory `OrderedDict` (zero disk writes) and purges exported items by default (`clear_after_export=True`).
  - Manual HR overrides (`manual_override=True`) route items to their confirmed `<final_tag>/` folder even when AI initially flagged `needs_review=True`, and CSV exports exclude all raw OCR text/PII.
  - `PUT`/`DELETE /api/tags/{tag_id}` rebuilds `app.state.orchestrator` cleanly while cached RapidOCR/OpenCLIP bundles stay warm in module-level caches.

---

## 7. Verified Run & Test Commands

- Verified non-`TestClient` unit & offline ML tests (run **inside** restricted sandbox):
  - `.\src\.venv\Scripts\python.exe -m pytest -c src/pytest.ini --ignore=src/tests/test_api_skeleton.py --ignore=src/tests/test_step2_pipeline_e2e.py --ignore=src/tests/test_step3_classifiers_e2e.py --ignore=src/tests/test_api_batch_tags_export.py -v` (**`36 passed in 29.71s`**)
- Verified full Step 1–4 test suite (run outside sandbox on Windows due to `TestClient` loopback socket):
  - `.\src\.venv\Scripts\python.exe -m pytest -c src/pytest.ini -v` (**`48 passed in 80.14s`** across all 19 test files, zero warnings)
- Local backend server command (Swagger UI at `http://127.0.0.1:8000/docs`):
  - `.\src\.venv\Scripts\python.exe -m uvicorn app.main:app --app-dir src --reload --host 127.0.0.1 --port 8000`
