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
├── README.md                      # Project overview, architecture, quick start & verification guide
├── USER_GUIDE.md                  # End-user & judge operating guide (setup, modes, UI, API, FAQ)
├── Implementation_Doc/            # Initial design reference archive (NOT current code docs)
├── reports/                       # Human-readable step reports only (agents must NOT read)
└── src/                           # All coding-related files, tests, configs, and venv live here
    ├── .venv/                     # Ignored local Python 3.13.5 venv (--system-site-packages)
    ├── pytest.ini                 # testpaths = tests, pythonpath = .
    ├── requirements-core.txt      # Core API, image, and test dependencies
    ├── requirements-ml.txt        # Step 3 offline ML dependencies (rapidocr-onnxruntime, open-clip-torch)
    ├── scripts/
    │   ├── download_models.py     # One-time CLI to verify RapidOCR & cache OpenCLIP ViT-B-32 weights
    │   └── run_server.py          # Dual-mode server launcher with loopback bind guard
    ├── app/
    │   ├── __init__.py
    │   ├── main.py                # FastAPI create_app(app_mode=...), RuntimePolicy, handlers, routers
    │   ├── api/
    │   │   ├── __init__.py
    │   │   ├── schemas.py         # Pydantic schemas for health, classify, batch, tags, export, demo, errors
    │   │   ├── routes_health.py   # GET /api/health (exposes runtime policy capabilities & limits)
    │   │   ├── routes_pipeline.py # GET /api/pipeline/components
    │   │   ├── routes_classify.py # POST /api/classify, POST /api/classify/batch (size/batch limits)
    │   │   ├── routes_tags.py     # GET/PUT/DELETE /api/tags (respects persist_tag_changes)
    │   │   ├── routes_export.py   # POST /api/export, DELETE /api/session/clear
    │   │   └── routes_demo.py     # GET/POST /api/demo/* (enabled strictly in demo_sandbox)
    │   ├── core/
    │   │   ├── __init__.py
    │   │   ├── interfaces.py      # PipelineContext, Prediction, StepTrace, Base*, registries
    │   │   ├── config_loader.py   # YAML config schemas, load/save helpers, component validation
    │   │   ├── orchestrator.py    # PipelineOrchestrator, initial_metadata, live overrides, debug thumbnails
    │   │   ├── image_io.py        # InvalidImageError, decode_image_bytes(), decode_image_with_metadata()
    │   │   ├── exporter.py        # EphemeralDocumentStore, ExportError, CSV/ZIP/EXIF-ZIP builders
    │   │   ├── runtime_mode.py    # RuntimePolicy, resolve_app_mode(), apply_offline_environment(), bind guard
    │   │   └── demo_samples.py    # Self-contained 6 synthetic HR demo samples (zero real PII)
    │   ├── preprocessors/         # 10 registered Stage 1 plugins (passthrough + 9 OpenCV modules)
    │   ├── classifiers/           # 5 registered Stage 2 plugins (stub + 4 offline AI modules)
    │   ├── postprocessors/        # 2 registered Stage 3 plugins (tag_selector + confidence_gate)
    │   ├── config/
    │   │   ├── pipeline.yaml      # Default 9 preps + hybrid_ensemble + tag_selector + confidence_gate
    │   │   └── tags.yaml          # 5 initial Malaysian HR document tags
    ├── frontend/                  # Option A: zero-build self-hosted modular ES Web UI (served at /)
    │   ├── index.html             # Single-page shell (zero external CDNs/fonts)
    │   └── assets/
    │       ├── styles.css         # Executive light HR dashboard theme
    │       └── js/
    │           ├── api.js         # Typed FastAPI fetch/FormData/Blob client + ApiErrorEnvelope parser
    │           ├── demo.js        # Conditional synthetic Demo Sandbox gallery (S6-T4)
    │           ├── dom.js         # escapeHtml, formatters, regex-safe line parser, toast/download helpers
    │           ├── inspector.js   # OpenCV 3-stage debug trace filmstrip & telemetry modal (S6-T3)
    │           ├── main.js        # Bootstrap, Dual-Mode privacy pill, tabs & System view (S6-T1)
    │           ├── pipeline.js    # Live per-request pipeline override drawer (S6-T2)
    │           ├── review.js      # Single/batch dropzone, HR review queue, overrides & export bar (S6-T2/T4)
    │           ├── state.js       # Reactive state store, override builder & ObjectURL cleanup
    │           └── tags.js        # Dynamic HR Tag Manager CRUD UI (S6-T5)
    └── tests/                     # 24 pytest files (61 automated tests, zero real PII)
        ├── conftest.py
        ├── test_fixtures_smoke.py
        ├── test_interfaces_registry.py
        ├── test_config_loader.py
        ├── test_orchestrator.py
        ├── test_api_skeleton.py
        ├── test_prep_orientation.py
        ├── test_prep_resize_quality.py
        ├── test_prep_geometry.py
        ├── test_prep_enhance.py
        ├── test_prep_ocr_view.py
        ├── test_step2_pipeline_e2e.py
        ├── test_clf_ocr_keyword.py
        ├── test_clf_clip_zeroshot.py
        ├── test_clf_hybrid.py
        ├── test_clf_ollama_vlm.py
        ├── test_step3_classifiers_e2e.py
        ├── test_postprocessors.py
        ├── test_exporter.py
        ├── test_api_batch_tags_export.py
        ├── test_runtime_mode.py
        ├── test_demo_samples.py
        ├── test_api_dual_mode.py
        ├── test_frontend_assets.py
        └── test_frontend_serving.py
```

---

## 2. Implemented Modules & Symbols

| Module Path | Key Classes / Functions | Paired Test File | Status |
|---|---|---|---|
| `src/app/core/interfaces.py` | `Prediction`, `StepTrace`, `PipelineContext`, `Base*`, `*_REGISTRY`, `register_*`, `list_registered_components` | `src/tests/test_interfaces_registry.py` | Verified (`2 passed`) |
| `src/app/core/config_loader.py` | `StepConfig`, `ClassifierConfig`, `PipelineConfig`, `TagDefinition`, `TagsFileConfig`, `load_*`, `save_tags_config`, `validate_pipeline_components` | `src/tests/test_config_loader.py` | Verified (`3 passed`) |
| `src/app/core/orchestrator.py` | `PipelineOverrideError`, `encode_debug_thumbnail`, `PipelineOrchestrator` | `src/tests/test_orchestrator.py` | Verified (`2 passed`) |
| `src/app/core/image_io.py` | `InvalidImageError`, `decode_image_with_metadata`, `decode_image_bytes` | `src/tests/test_prep_orientation.py`, `src/tests/test_api_skeleton.py` | Verified |
| `src/app/core/exporter.py` | `ExportError`, `StoredDocument`, `EphemeralDocumentStore`, `ExportItem`, `sanitize_path_segment`, `build_*_export` | `src/tests/test_exporter.py` | Verified (`3 passed`) |
| `src/app/core/runtime_mode.py` | `AppMode`, `RuntimePolicy`, `resolve_app_mode`, `build_runtime_policy`, `apply_offline_environment`, `validate_bind_host` | `src/tests/test_runtime_mode.py` | Verified (`2 passed`) |
| `src/app/core/demo_samples.py` | `DemoModeError`, `DemoSampleEntry`, `list_demo_samples`, `get_demo_sample` | `src/tests/test_demo_samples.py` | Verified (`2 passed`) |
| `src/app/preprocessors/*` | `register_all_preprocessors`, `passthrough`, `exif_orient`, `resize_normalize`, `quality_check`, `document_crop`, `deskew`, `denoise`, `illumination_glare_fix`, `clahe_contrast`, `ocr_binarize` | `src/tests/test_prep_*.py`, `src/tests/test_step2_pipeline_e2e.py` | Verified |
| `src/app/classifiers/*` | `register_all_classifiers`, `stub_classifier`, `ocr_keyword`, `clip_zeroshot`, `hybrid_ensemble`, `ollama_vlm` | `src/tests/test_clf_*.py`, `src/tests/test_step3_classifiers_e2e.py` | Verified |
| `src/app/postprocessors/*` | `register_all_postprocessors`, `tag_selector`, `confidence_gate` | `src/tests/test_postprocessors.py` | Verified (`2 passed`) |
| `src/app/api/schemas.py` | `HealthResponse`, `ClassifyResponse`, `BatchClassifyResponse`, `DemoSampleItem`, `DemoSamplesListResponse`, `PipelineComponentsResponse`, `Tag*`, `Export*`, `SessionClearResponse`, `ApiErrorEnvelope` | `src/tests/test_api_*.py` | Verified |
| `src/app/api/routes_health.py` | `get_health` (`GET /api/health`) | `src/tests/test_api_skeleton.py`, `src/tests/test_api_dual_mode.py` | Verified |
| `src/app/api/routes_pipeline.py` | `get_pipeline_components` (`GET /api/pipeline/components`) | `src/tests/test_api_skeleton.py` | Verified |
| `src/app/api/routes_classify.py` | `classify_document` (`POST /api/classify`), `classify_batch` (`POST /api/classify/batch`) | `src/tests/test_api_*.py` | Verified |
| `src/app/api/routes_tags.py` | `TagManagementError`, `list_tags`, `upsert_tag`, `delete_tag` | `src/tests/test_api_batch_tags_export.py`, `src/tests/test_api_dual_mode.py` | Verified |
| `src/app/api/routes_export.py` | `export_documents` (`POST /api/export`), `clear_session` (`DELETE /api/session/clear`) | `src/tests/test_api_batch_tags_export.py`, `src/tests/test_api_dual_mode.py` | Verified |
| `src/app/api/routes_demo.py` | `get_demo_samples`, `get_demo_sample_image`, `classify_demo_sample`, `classify_all_demo_samples` | `src/tests/test_api_dual_mode.py` | Verified (`2 passed`) |
| `src/app/main.py` | `DEFAULT_FRONTEND_DIR`, `create_app(app_mode=..., frontend_dir=...)`, `serve_frontend_index`, `app` | `src/tests/test_api_*.py`, `src/tests/test_frontend_serving.py` | Verified |
| `src/frontend/index.html`, `src/frontend/assets/*` | Zero-build ES Modules (`api.js`, `demo.js`, `dom.js`, `inspector.js`, `main.js`, `pipeline.js`, `review.js`, `state.js`, `tags.js`) + `styles.css` | `src/tests/test_frontend_assets.py`, `src/tests/test_frontend_serving.py` | Verified (`7 passed`) |
| `src/scripts/download_models.py` | `main` (CLI pre-caching RapidOCR & OpenCLIP weights) | *(verified directly)* | Verified |
| `src/scripts/run_server.py` | `main` (dual-mode Uvicorn launcher enforcing loopback in `local_offline`) | *(verified via `runtime_mode`)* | Verified |

---

## 3. Registered Pipeline Components

### Stage 1 — Preprocessors (`@register_preprocessor`)
- `passthrough`, `exif_orient`, `resize_normalize`, `quality_check`, `document_crop`, `deskew`, `denoise`, `illumination_glare_fix`, `clahe_contrast`, `ocr_binarize`

### Stage 2 — Classifiers (`@register_classifier`)
- `stub_classifier`, `ocr_keyword`, `clip_zeroshot`, `hybrid_ensemble`, `ollama_vlm`

### Stage 3 — Post-Processors (`@register_postprocessor`)
- `tag_selector`, `confidence_gate`

---

## 4. Active API Endpoints & Config Files

### Active FastAPI Endpoints (`src/app/main.py`)
- `GET /` → Self-hosted zero-build Web UI (`src/frontend/index.html`) + `/assets/*` (`StaticFiles`) without shadowing `/api/*` or `/docs`
- `GET /api/health` → `HealthResponse` (`mode`, `offline_verified`, `demo_samples_enabled`, `persist_tag_changes`, `max_upload_mb`, `max_batch_files`, `loaded_classifier`, `available_tags_count`)
- `GET /api/pipeline/components` → `PipelineComponentsResponse`
- `POST /api/classify?debug=false` & `POST /api/classify/batch?debug=false` (with size & batch guards)
- `GET /api/tags` / `PUT /api/tags/{tag_id}` / `DELETE /api/tags/{tag_id}` (persists in `local_offline`; ephemeral in `demo_sandbox`)
- `POST /api/export` (`zip_folders`, `csv`, `exif_zip`) & `DELETE /api/session/clear`
- `GET /api/demo/samples`, `GET /api/demo/samples/{sample_id}/image`, `POST /api/demo/classify/{sample_id}`, `POST /api/demo/classify-all` *(enabled strictly in `demo_sandbox`; HTTP `403 DEMO_MODE_DISABLED` in `local_offline`)*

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
| Step 5 | Dual-Mode (`local_offline` / `demo_sandbox`) & Synthetic Samples (`S5-T1` → `S5-T4`) | **Completed (`S5-T1` → `S5-T4` Done)** |
| Step 6 | Frontend Integration, End-to-End Verification & Polish (`S6-T1` → `S6-T5`) | **Completed (`S6-T1` → `S6-T5` Done)** |

---

## 6. Design Updates & Deviations Log

Record any intentional changes from the initial design here so agents and developers always follow the latest decisions.

- **Repo Setup & `src/` Layout:** Backend code, tests, scripts, configs, and `.venv` live inside `src/`. `AGENTS.md` and `IMPLEMENTATION.md` are authoritative; `Implementation_Doc/` is design reference only, and `reports/` is human-only.
- **Windows `TestClient` Note (`S1-T5`):** FastAPI `TestClient` tests run outside the sandbox (`BypassSandbox: true`) on Windows due to `ProactorEventLoop` loopback self-pipe blocking.
- **Step 2–4 Decisions:** EXIF metadata extraction hook (`decode_image_with_metadata`), border-touch crop guard, LAB `L`-channel glare/CLAHE, offline `ViT-B-32` (`laion2b_s34b_b79k`), PDPA-safe reasons, RAM-only `EphemeralDocumentStore`, and live orchestrator tag reload.
- **Dual-Mode Policy & Self-Contained Demo Catalog (`S5-T1` → `S5-T4`):**
  - `demo_samples.py` generates all 6 synthetic documents directly inside `src/app/core/` with zero imports from `src/tests/`.
  - `local_offline` enforces loopback bind hosts (`127.0.0.1`/`localhost`/`::1`), `HF_HUB_OFFLINE=1`, `403 DEMO_MODE_DISABLED` on `/api/demo/*`, and `tags.yaml` persistence.
  - `demo_sandbox` enables `/api/demo/*`, restricts public uploads/batches (`10 MB` / `15` files), and sets `persist_tag_changes=False` so public visitors cannot mutate server `tags.yaml`.
- **Zero-Build Modular Frontend (`S6-T1` → `S6-T5`):**
  - Chose Option A (`src/frontend/` HTML5 + CSS + native ES Modules) with zero external CDNs/fonts so `APP_MODE=local_offline` works completely air-gapped.
  - Registered `.js`, `.css`, `.svg` MIME types defensively in `src/app/main.py`, mounted `/assets` via `StaticFiles`, and served `GET /` via `FileResponse` after all API routers to avoid shadowing `/api/*` or `/docs`.
  - Split regex inputs strictly by newline in `tags.js` (`parseLineList`) to preserve `{m,n}` regex quantifiers containing commas, and never double-prefixed `data:image/jpeg;base64,` strings in `demo.js`/`inspector.js`.

---

## 7. Verified Run & Test Commands

- Verified ES Module JS syntax check across all 9 frontend modules (inside sandbox):
  - `Get-ChildItem "src\frontend\assets\js\*.js" | ForEach-Object { Get-Content $_.FullName -Raw | node --input-type=module --check }` (**`9/9 OK`**)
- Verified non-`TestClient` unit, offline ML & frontend asset tests (run **inside** restricted sandbox):
  - `.\src\.venv\Scripts\python.exe -m pytest -c src/pytest.ini --ignore=src/tests/test_api_skeleton.py --ignore=src/tests/test_step2_pipeline_e2e.py --ignore=src/tests/test_step3_classifiers_e2e.py --ignore=src/tests/test_api_batch_tags_export.py --ignore=src/tests/test_api_dual_mode.py --ignore=src/tests/test_frontend_serving.py -v` (**`43 passed in 28.48s`**)
- Verified full Step 1–6 test suite (run outside sandbox on Windows due to `TestClient` loopback socket):
  - `.\src\.venv\Scripts\python.exe -m pytest -c src/pytest.ini -v` (**`61 passed in 83.72s`** across all 24 test files, zero warnings)
- Launch backend + self-hosted Web UI in **`local_offline`** mode (`http://127.0.0.1:8000/`):
  - `.\src\.venv\Scripts\python.exe src/scripts/run_server.py --mode local_offline --reload`
- Launch backend + self-hosted Web UI + synthetic gallery in **`demo_sandbox`** mode (`http://127.0.0.1:8000/`):
  - `.\src\.venv\Scripts\python.exe src/scripts/run_server.py --mode demo_sandbox --port 8000`
