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
    ├── app/
    │   ├── __init__.py
    │   ├── main.py                # FastAPI create_app(), CORS, exception handlers, module-level app
    │   ├── api/
    │   │   ├── __init__.py
    │   │   ├── schemas.py         # Pydantic response & ApiErrorEnvelope schemas
    │   │   ├── routes_health.py   # GET /api/health
    │   │   ├── routes_pipeline.py # GET /api/pipeline/components
    │   │   └── routes_classify.py # POST /api/classify
    │   ├── core/
    │   │   ├── __init__.py
    │   │   ├── interfaces.py      # PipelineContext, Prediction, StepTrace, Base*, registries
    │   │   ├── config_loader.py   # YAML config schemas, load/save helpers, component validation
    │   │   ├── orchestrator.py    # PipelineOrchestrator, live overrides, debug thumbnails
    │   │   └── image_io.py        # InvalidImageError, decode_image_bytes()
    │   ├── preprocessors/
    │   │   ├── __init__.py
    │   │   └── noop.py            # @register_preprocessor("passthrough")
    │   ├── classifiers/
    │   │   ├── __init__.py
    │   │   └── stub.py            # @register_classifier("stub_classifier")
    │   ├── postprocessors/
    │   │   └── __init__.py
    │   └── config/
    │       ├── pipeline.yaml      # Default 3-stage pipeline configuration
    │       └── tags.yaml          # 5 initial Malaysian HR document tags
    └── tests/
        ├── __init__.py
        ├── conftest.py                    # Synthetic HR document generators & fixtures (zero real PII)
        ├── test_fixtures_smoke.py         # Smoke tests for synthetic fixtures & image helpers
        ├── test_interfaces_registry.py    # Tests for PipelineContext isolation & plugin registries
        ├── test_config_loader.py          # Tests for YAML loading/saving & registry validation
        ├── test_orchestrator.py           # Tests for orchestrator execution, overrides & thumbnails
        └── test_api_skeleton.py           # FastAPI TestClient integration & error envelope tests
```

---

## 2. Implemented Modules & Symbols

| Module Path | Key Classes / Functions | Paired Test File | Status |
|---|---|---|---|
| `src/app/core/interfaces.py` | `Prediction`, `StepTrace`, `PipelineContext`, `BasePreprocessor`, `BaseClassifier`, `BasePostprocessor`, `PREPROCESSOR_REGISTRY`, `CLASSIFIER_REGISTRY`, `POSTPROCESSOR_REGISTRY`, `register_preprocessor`, `register_classifier`, `register_postprocessor`, `list_registered_components` | `src/tests/test_interfaces_registry.py` | Verified (`2 passed`) |
| `src/app/core/config_loader.py` | `StepConfig`, `ClassifierConfig`, `PipelineConfig`, `TagDefinition`, `TagsFileConfig`, `load_pipeline_config`, `load_tags_config`, `save_tags_config`, `validate_pipeline_components` | `src/tests/test_config_loader.py` | Verified (`3 passed`) |
| `src/app/preprocessors/noop.py` | `PassthroughPreprocessor` (`passthrough`) | `src/tests/test_config_loader.py`, `src/tests/test_api_skeleton.py` | Verified |
| `src/app/classifiers/stub.py` | `StubClassifier` (`stub_classifier`) | `src/tests/test_config_loader.py`, `src/tests/test_orchestrator.py`, `src/tests/test_api_skeleton.py` | Verified |
| `src/app/core/orchestrator.py` | `PipelineOverrideError`, `encode_debug_thumbnail`, `PipelineOrchestrator` | `src/tests/test_orchestrator.py` | Verified (`2 passed`) |
| `src/app/core/image_io.py` | `InvalidImageError`, `decode_image_bytes` | `src/tests/test_api_skeleton.py` | Verified |
| `src/app/api/schemas.py` | `HealthResponse`, `PredictionItem`, `StepTraceItem`, `ClassifyResponse`, `PipelineComponentsResponse`, `TagConfigSchema`, `ApiErrorDetail`, `ApiErrorEnvelope` | `src/tests/test_api_skeleton.py` | Verified |
| `src/app/api/routes_health.py` | `get_health` (`GET /api/health`) | `src/tests/test_api_skeleton.py` | Verified |
| `src/app/api/routes_pipeline.py` | `get_pipeline_components` (`GET /api/pipeline/components`) | `src/tests/test_api_skeleton.py` | Verified |
| `src/app/api/routes_classify.py` | `classify_document` (`POST /api/classify`) | `src/tests/test_api_skeleton.py` | Verified |
| `src/app/main.py` | `create_app`, `app` | `src/tests/test_api_skeleton.py` | Verified (`3 passed`) |
| `src/tests/conftest.py` | `make_mykad_img`, `make_passport_img`, `make_receipt_img`, `make_mc_img`, `rgb_to_png_bytes`, `make_rotated_exif_jpeg_bytes`, `make_blurry_img`, `make_glare_img`, `make_tilted_doc_img`, `mykad_rgb`, `passport_rgb`, `receipt_rgb`, `mc_rgb` | `src/tests/test_fixtures_smoke.py` | Verified (`2 passed`) |

---

## 3. Registered Pipeline Components

### Stage 1 — Preprocessors (`@register_preprocessor`)
- `passthrough` — `PassthroughPreprocessor` (`src/app/preprocessors/noop.py`)

### Stage 2 — Classifiers (`@register_classifier`)
- `stub_classifier` — `StubClassifier` (`src/app/classifiers/stub.py`)

### Stage 3 — Post-Processors (`@register_postprocessor`)
*None implemented yet.*

---

## 4. Active API Endpoints & Config Files

### Active FastAPI Endpoints (`src/app/main.py`)
- `GET /api/health` → `HealthResponse` (`mode`, `offline_verified`, `loaded_classifier`, `available_tags_count`)
- `GET /api/pipeline/components` → `PipelineComponentsResponse` (configured stages + available registered plugins)
- `POST /api/classify?debug=false` → accepts multipart `file` + optional form field `pipeline_override` (JSON string), returns `ClassifyResponse` (or HTTP `400` `ApiErrorEnvelope` on `InvalidImageError` / `PipelineOverrideError`)

### Config Files Inside `src/`
- `src/app/config/pipeline.yaml` (default: `passthrough` → `stub_classifier`)
- `src/app/config/tags.yaml` (`IC_MyKad`, `Passport`, `Receipt`, `Medical_Certificate`, `Bank_Statement`)
- `src/pytest.ini` (`testpaths = tests`, `pythonpath = .`, `slow` marker)
- `src/requirements-core.txt`

---

## 5. Step Progress Tracker

| Step | Scope | Status |
|---|---|---|
| Step 1 | Core Skeleton, Config, Schemas & API Contract (`S1-T1` → `S1-T5`) | **Completed (`S1-T1` → `S1-T5` Done)** |
| Step 2 | Stage 1 OpenCV Modular Preprocessors & Multi-View Context | Not Started |
| Step 3 | Stage 2 Offline Classifiers (OCR + Zero-Shot Visual + Ensemble) | Not Started |
| Step 4 | Stage 3 Post-Processors, Confidence Gate & HR Export | Not Started |
| Step 5 | Dual-Mode (`local_offline` / `demo_sandbox`) & Synthetic Samples | Not Started |
| Step 6 | Frontend Integration, End-to-End Verification & Polish | Not Started |

---

## 6. Design Updates & Deviations Log

Record any intentional changes from the initial design here so agents and developers always follow the latest decisions.

- **Repo Setup:** Backend source code lives under root `src/` (rather than a separate `backend/` folder). `AGENTS.md` and `IMPLEMENTATION.md` are the authoritative guides for implemented code; `Implementation_Doc/` is treated strictly as an initial design archive, and `reports/` is strictly for human reading.
- **All Coding Artifacts Inside `src/` (`S1-T1`):** All coding-related files (`src/app/`, `src/tests/`, `src/pytest.ini`, `src/requirements-core.txt`, and `src/.venv/`) live inside `src/`, keeping the repository root clean. `src/pytest.ini` sets `pythonpath = .` so `app.*` and `tests.*` resolve relative to `src/`.
- **Windows `TestClient` Note (`S1-T5`):** On Windows, FastAPI's `TestClient` (`asyncio` `ProactorEventLoop` loopback self-pipe) must run outside the restricted sandbox (`BypassSandbox: true`) when invoking `pytest`.

---

## 7. Verified Run & Test Commands

- Virtual environment (`src/.venv`) is created inside `src/` with `--system-site-packages` and Step 1 packages installed (`fastapi`, `uvicorn`, `pydantic`, `python-multipart`, `pytest`, `httpx`).
- Verified full Step 1 test command (run outside sandbox on Windows due to `TestClient` loopback socket):
  - `.\src\.venv\Scripts\python.exe -m pytest -c src/pytest.ini -v` (**`12 passed, 1 warning in 1.76s`**)
- Local backend server command (Swagger UI at `http://127.0.0.1:8000/docs`):
  - `.\src\.venv\Scripts\python.exe -m uvicorn app.main:app --app-dir src --reload --host 127.0.0.1 --port 8000`
