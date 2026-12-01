# Step 1 Implementation Report

> **Audience:** Human readers only. Agents are instructed via `AGENTS.md` not to read `reports/`.

---

## Introduction — What Needs to Be Done

The goal of **Step 1** is to build a clean, testable, modular backend foundation inside `src/` for the **HR Local Offline Document Classifier & Tagger** before implementing OpenCV image preprocessors (Step 2) or offline ML classifiers (Step 3). Step 1 consists of five tasks (`S1-T1` → `S1-T5`):

1. **`S1-T1` — Environment, `src/` Scaffold & Synthetic Fixtures:** Set up a Python virtual environment (`src/.venv`) using `--system-site-packages`, configure `pytest`, create the package layout under `src/app/` and `src/tests/`, and implement zero-PII synthetic HR document generators with smoke tests.
2. **`S1-T2` — Core Interfaces & Plugin Registries:** Define `Prediction`, `StepTrace`, multi-view `PipelineContext`, stage abstract base classes (`BasePreprocessor`, `BaseClassifier`, `BasePostprocessor`), and `@register_*` registries/decorators.
3. **`S1-T3` — YAML Config Loader & Step 1 Built-in Plugins:** Define default `pipeline.yaml` and `tags.yaml`, implement Pydantic-validated YAML load/save helpers and registry validation, and build the baseline `passthrough` and `stub_classifier` plugins.
4. **`S1-T4` — Pipeline Orchestrator & Debug Thumbnail Tracer:** Execute enabled Stage 1 → Stage 2 → Stage 3 plugins in order, measure per-step `duration_ms`, support live `pipeline_override` configs, and generate base64 JPEG debug thumbnails (`?debug=true`).
5. **`S1-T5` — Image Decoder & FastAPI Skeleton:** Implement safe in-memory RGB byte decoding and expose `GET /api/health`, `GET /api/pipeline/components`, and `POST /api/classify` with locked JSON schemas, CORS support, and structured `ApiErrorEnvelope` responses.

---

## Status Summary

| Task | Scope | Status |
|---|---|---|
| Repo & Rules Setup | `.gitignore`, `AGENTS.md`, `IMPLEMENTATION.md`, `reports/` | Completed |
| `S1-T1` | Virtual environment (`src/.venv`), `src/` scaffold, synthetic HR fixtures & smoke tests | Completed |
| `S1-T2` | Core data contracts, ABCs, and `@register_*` plugin registries | Completed |
| `S1-T3` | `pipeline.yaml`, `tags.yaml`, Pydantic config loader/saver & Step 1 plugins | Completed |
| `S1-T4` | `PipelineOrchestrator`, live `pipeline_override`, and debug thumbnail tracer | Completed |
| `S1-T5` | Safe image decoder, FastAPI app factory, CORS, error envelopes & endpoints | Completed |

---

## Implementation Details

### 1. `S1-T1`: Environment, `src/` Layout & Zero-PII Synthetic Fixtures
- Organized all coding files, tests, configs, and the virtual environment inside `src/` (`src/.venv`, `src/pytest.ini`, `src/requirements-core.txt`, `src/app/`, `src/tests/`).
- Installed Step 1 dependencies (`fastapi`, `uvicorn[standard]`, `pydantic`, `python-multipart`, `pytest`, `httpx`) while reusing system `numpy`, `opencv-python`, `pillow`, and `PyYAML`.
- Implemented synthetic HR document image generators in `src/tests/conftest.py` (`make_mykad_img`, `make_passport_img`, `make_receipt_img`, `make_mc_img`) plus Step 2 distortion/encoding helpers (`rgb_to_png_bytes`, `make_rotated_exif_jpeg_bytes`, `make_blurry_img`, `make_glare_img`, `make_tilted_doc_img`).

### 2. `S1-T2`: Core Interfaces & Plugin Registries (`src/app/core/interfaces.py`)
- Implemented `Prediction`, `StepTrace`, and multi-view `PipelineContext` (protecting `original_rgb` from accidental aliasing via `__post_init__`).
- Implemented `BasePreprocessor`, `BaseClassifier`, and `BasePostprocessor`.
- Built `PREPROCESSOR_REGISTRY`, `CLASSIFIER_REGISTRY`, `POSTPROCESSOR_REGISTRY`, `@register_preprocessor`, `@register_classifier`, `@register_postprocessor`, and `list_registered_components()` with validation for empty names, inheritance, and duplicate registrations.

### 3. `S1-T3`: YAML Configs, Config Loader & Baseline Plugins
- Added `src/app/config/pipeline.yaml` (default `passthrough` → `stub_classifier`) and `src/app/config/tags.yaml` (5 Malaysian HR tags: `IC_MyKad`, `Passport`, `Receipt`, `Medical_Certificate`, `Bank_Statement`).
- Implemented `src/app/core/config_loader.py` with Pydantic models (`StepConfig`, `ClassifierConfig`, `PipelineConfig`, `TagDefinition`, `TagsFileConfig`), `load_pipeline_config()`, `load_tags_config()`, `save_tags_config()`, and `validate_pipeline_components()`.
- Implemented `PassthroughPreprocessor` (`passthrough` in `src/app/preprocessors/noop.py`) and deterministic RGB heuristic `StubClassifier` (`stub_classifier` in `src/app/classifiers/stub.py`).

### 4. `S1-T4`: Pipeline Orchestrator & Debug Tracer (`src/app/core/orchestrator.py`)
- Implemented `PipelineOverrideError` and `encode_debug_thumbnail()` (aspect-ratio-preserving JPEG base64 data URLs for both RGB and 2D grayscale views).
- Implemented `PipelineOrchestrator`: caches default classifier, validates/merges per-request `pipeline_override`, executes enabled preprocessors → classifier → post-processors, records per-step `duration_ms`, attaches debug thumbnails only when `debug=True`, sorts predictions descending, and populates `primary_tag` / `final_tags`.

### 5. `S1-T5`: Image Decoder & FastAPI Skeleton
- Implemented `InvalidImageError` and `decode_image_bytes()` in `src/app/core/image_io.py` (Pillow decode + `.load()` truncation check → contiguous `(H, W, 3)` `uint8` RGB array).
- Implemented Pydantic API schemas in `src/app/api/schemas.py` (`HealthResponse`, `PredictionItem`, `StepTraceItem`, `ClassifyResponse`, `PipelineComponentsResponse`, `TagConfigSchema`, `ApiErrorDetail`, `ApiErrorEnvelope`).
- Implemented endpoints in `src/app/api/routes_health.py`, `routes_pipeline.py`, and `routes_classify.py`, wired together in `src/app/main.py` with `APP_MODE` (`local_offline` default / `demo_sandbox`), CORS for `localhost:3000`, `localhost:5173`, `127.0.0.1:3000`, `127.0.0.1:5173` (+ `FRONTEND_ORIGIN`), and HTTP `400` `ApiErrorEnvelope` exception handlers.

---

## Testing & Verification

All 5 Step 1 test files were executed together from the repository root after completing `S1-T5`:

```powershell
.\src\.venv\Scripts\python.exe -m pytest -c src/pytest.ini -v
```

| Test File | Tests | Scope Verified | Result |
|---|---|---|---|
| `src/tests/test_fixtures_smoke.py` | 2 | Synthetic RGB document shapes/cues, blur, glare, tilt, PNG, EXIF rotation | Passed |
| `src/tests/test_interfaces_registry.py` | 2 | `original_rgb` isolation, mutable defaults, decorators, duplicate/type checks | Passed |
| `src/tests/test_config_loader.py` | 3 | Default YAML load/validate, Pydantic & registry errors, YAML save round-trip | Passed |
| `src/tests/test_orchestrator.py` | 2 | Step enable/disable order, `debug=True` thumbnails, `pipeline_override` errors | Passed |
| `src/tests/test_api_skeleton.py` | 3 | `/api/health`, `/api/pipeline/components`, `/api/classify`, CORS, `400` envelopes | Passed |

**Verified Total:** **`12 passed, 1 warning in 1.76s`** (1 Starlette `httpx` deprecation warning from FastAPI `TestClient`).

---

## How to Review the Step 1 Prototype

1. Start the local FastAPI backend from the repository root:
   ```powershell
   .\src\.venv\Scripts\python.exe -m uvicorn app.main:app --app-dir src --reload --host 127.0.0.1 --port 8000
   ```
2. Open **`http://127.0.0.1:8000/docs`** in your browser to interactively test:
   - `GET /api/health` (`"mode": "local_offline"`, `"offline_verified": true`, `"loaded_classifier": "stub_classifier"`)
   - `GET /api/pipeline/components` (active config + registered plugins)
   - `POST /api/classify` (try `debug=true` and upload any test image to inspect `primary_tag`, `predictions`, `metadata`, and step `traces` with base64 thumbnails)

---

## Conclusion — What Has Been Done

**Step 1 (`S1-T1` → `S1-T5`) is fully implemented and verified.** The backend now has a working, self-contained FastAPI skeleton inside `src/` backed by modular plugin registries, YAML-driven pipeline and tag configuration, live per-request `pipeline_override` support, base64 debug trace inspection, safe image decoding, and **12 passing automated `pytest` tests** using zero-PII synthetic documents. Both `IMPLEMENTATION.md` and `AGENTS.md` are up to date, leaving the codebase ready for **Step 2** (Stage 1 OpenCV modular image preprocessors).
