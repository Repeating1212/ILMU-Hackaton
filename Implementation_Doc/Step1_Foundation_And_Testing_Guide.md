# Step 1 Implementation & Testing Guide (Sprint 1: Core Skeleton)

> **Scope:** Build the modular backend foundation, YAML configuration loader, pipeline orchestrator, and locked FastAPI skeleton (`S1-T1` → `S1-T5`), with a dedicated `pytest` suite after every step.  
> **Prerequisites:** **Zero training images required.** Everything in Step 1 runs locally using synthetic in-memory images.  
> **Master Spec:** [Backend_Agile_Implementation_Guide.md](./Backend_Agile_Implementation_Guide.md)

---

## 1. Step 1 Goal & What You Will Have When Done

By the end of Step 1, you will have:
1. A clean Python virtual environment (`backend\.venv`) with only lightweight API + test dependencies installed.
2. **Modular core contracts** (`PipelineContext`, `BasePreprocessor`, `BaseClassifier`, `BasePostprocessor`, and `@register_*` plugin registries).
3. **YAML-driven config** (`pipeline.yaml` & `tags.yaml`) validated by Pydantic.
4. **`PipelineOrchestrator`** that executes steps in sequence, measures per-step `duration_ms`, supports `?debug=true` thumbnails, and accepts live `pipeline_override` configs.
5. **Working FastAPI endpoints** (`GET /api/health`, `GET /api/pipeline/components`, `POST /api/classify`) so frontend work can start immediately.
6. **5 passing `pytest` files** verifying every single layer before moving to Step 2 (OpenCV image preprocessors).

---

## 2. Environment Setup & Why Each Package Is Needed

### 2.1 Target Folder Structure for Step 1

```text
backend/
├── .gitignore
├── pytest.ini
├── requirements-core.txt
├── app/
│   ├── __init__.py
│   ├── main.py
│   ├── api/
│   │   ├── __init__.py
│   │   ├── schemas.py
│   │   ├── routes_health.py
│   │   ├── routes_pipeline.py
│   │   └── routes_classify.py
│   ├── core/
│   │   ├── __init__.py
│   │   ├── interfaces.py
│   │   ├── image_io.py
│   │   ├── config_loader.py
│   │   └── orchestrator.py
│   ├── preprocessors/
│   │   ├── __init__.py
│   │   └── noop.py                 # Built-in "passthrough" step for Step 1
│   ├── classifiers/
│   │   ├── __init__.py
│   │   └── stub.py                 # Built-in "stub_classifier" for Step 1
│   ├── postprocessors/
│   │   └── __init__.py
│   └── config/
│       ├── pipeline.yaml
│       └── tags.yaml
└── tests/
    ├── __init__.py
    ├── conftest.py                 # Synthetic HR image fixtures (no real PII)
    ├── test_fixtures_smoke.py
    ├── test_interfaces_registry.py
    ├── test_config_loader.py
    ├── test_orchestrator.py
    └── test_api_skeleton.py
```

### 2.2 Virtual Environment & Package Breakdown

Since your Python 3.13 environment already includes `numpy`, `opencv-python`, `pillow`, `PyYAML`, and `torch`, create `backend\.venv` with `--system-site-packages` so it reuses those heavy packages instead of re-downloading them:

```powershell
mkdir backend
cd backend
python -m venv .venv --system-site-packages
.\.venv\Scripts\python.exe -m pip install fastapi uvicorn[standard] pydantic python-multipart pytest httpx
```

**Why each of those 6 packages is needed:**

| Package | Role in Step 1 |
|---|---|
| `fastapi` | Web API framework (`/api/health`, `/api/classify`, `/api/pipeline/components`) + automatic `/docs` test UI. |
| `uvicorn[standard]` | Local ASGI server that hosts and serves the FastAPI app on `127.0.0.1:8000`. |
| `pydantic` | Validates `pipeline.yaml`, `tags.yaml`, and guarantees exact JSON shapes for the frontend. |
| `python-multipart` | Required by FastAPI to parse uploaded image files (`UploadFile`) in `POST /api/classify`. |
| `pytest` | Runs your automated test files (`tests/test_*.py`) one by one or all at once. |
| `httpx` | Required by FastAPI's `TestClient` so `pytest` can test HTTP endpoints directly in memory without starting a separate server. |

---

## 3. Step-by-Step Build & Test Loop (`S1-T1` → `S1-T5`)

Follow the Agile rule: **implement one task → write its test file → run `pytest` on that file → confirm green → move to the next task.**

---

### Task `S1-T1`: Project Scaffold & Synthetic HR Image Fixtures

**Files to create:**
- `backend/.gitignore` — ignore `.venv/`, `__pycache__/`, `.pytest_cache/`, `*.pyc`, `data/private/`, `.env`
- `backend/pytest.ini`:
  ```ini
  [pytest]
  testpaths = tests
  pythonpath = .
  markers =
      slow: tests that load full OpenCLIP/RapidOCR weights into memory
  ```
- `backend/requirements-core.txt` — list `fastapi`, `uvicorn[standard]`, `pydantic`, `pyyaml`, `python-multipart`, `numpy`, `opencv-python`, `pillow`, `pytest`, `httpx`
- Empty `__init__.py` files in `app/`, `app/core/`, `app/api/`, `app/preprocessors/`, `app/classifiers/`, `app/postprocessors/`, `tests/`
- `backend/tests/conftest.py` — programmatic synthetic HR image generators (using Pillow + OpenCV + NumPy, **zero real PII**):
  - `make_mykad_img()` → blue card with `"MALAYSIA KAD PENGENALAN MYKAD"`, fake NRIC `"990101-14-5555"`, `"WARGANEGARA"`
  - `make_passport_img()` → maroon header `"PASPORT MALAYSIA PASSPORT MYS"` + fake MRZ lines `P<MYSTAN<<AHMAD<SAMPLE...`
  - `make_receipt_img()` → receipt layout with `"TAX INVOICE / RESIT"`, `"TOTAL RM 20.67"`
  - `make_mc_img()` → clinic slip with `"MEDICAL CERTIFICATE / SURAT CUTI SAKIT"`, `"UNFIT FOR DUTY"`
  - Variant helpers for Step 2 testing: `make_rotated_exif_jpeg_bytes(rgb, orientation=6)`, `make_blurry_img(rgb)`, `make_glare_img(rgb)`, `make_tilted_doc_img(rgb, angle_deg=8.0)`, `rgb_to_png_bytes(rgb)`
  - `@pytest.fixture` wrappers: `mykad_rgb`, `passport_rgb`, `receipt_rgb`, `mc_rgb`

**Test file to write:** `backend/tests/test_fixtures_smoke.py`
- Verify every generator returns a valid `(H, W, 3)` `uint8` RGB NumPy array (`H > 0`, `W > 0`).
- Verify `make_blurry_img`, `make_glare_img`, `make_tilted_doc_img`, `rgb_to_png_bytes`, and `make_rotated_exif_jpeg_bytes` return valid outputs.

**Run & verify:**
```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_fixtures_smoke.py -v
```
Expected: `2 passed`.

---

### Task `S1-T2`: Core Data Structures & Plugin Registries

**File to create:** `backend/app/core/interfaces.py`

**What to implement:**
1. **Dataclasses:**
   - `Prediction(tag: str, confidence: float, source: str, reasons: list[str] = ..., display_name: str = "")`
   - `StepTrace(step_name: str, stage: str, duration_ms: float, notes: dict[str, Any] = ..., debug_image_b64: str | None = None)`
   - `PipelineContext(filename: str, original_rgb: np.ndarray, current_rgb: np.ndarray, image_id: str = ..., views: dict[str, np.ndarray] = ..., metadata: dict[str, Any] = ..., predictions: list[Prediction] = ..., final_tags: list[str] = ..., primary_tag: str = "", needs_review: bool = False, traces: list[StepTrace] = ..., debug: bool = False)`
2. **Abstract Base Classes:**
   - `BasePreprocessor` with `process(self, ctx: PipelineContext) -> PipelineContext`
   - `BaseClassifier` with `__init__(self, tags_config, **params)` and `classify(self, ctx: PipelineContext) -> list[Prediction]`
   - `BasePostprocessor` with `process(self, ctx: PipelineContext) -> PipelineContext`
3. **Registries & Decorators:**
   - `PREPROCESSOR_REGISTRY`, `CLASSIFIER_REGISTRY`, `POSTPROCESSOR_REGISTRY`
   - `@register_preprocessor(name, allow_override=False)`, `@register_classifier(...)`, `@register_postprocessor(...)`
   - Must raise `ValueError` if `name` is empty or already registered (when `allow_override=False`).

**Test file to write:** `backend/tests/test_interfaces_registry.py`
- Verify mutating `ctx.current_rgb` does **not** mutate `ctx.original_rgb` when initialized with `.copy()`.
- Verify `@register_preprocessor`, `@register_classifier`, and `@register_postprocessor` populate their registries and set `cls.name`.
- Verify registering a duplicate name or empty string raises `ValueError` (use `try/finally` to pop temporary test names from the global registry).

**Run & verify:**
```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_interfaces_registry.py -v
```
Expected: `2 passed`.

---

### Task `S1-T3`: YAML Config Files, Config Loader & Step 1 Built-in Plugins

**Files to create:**
1. `backend/app/config/pipeline.yaml`:
   ```yaml
   preprocessors:
     - name: passthrough
       enabled: true
       params: {}

   classifier:
     name: stub_classifier
     params: {}

   postprocessors: []
   ```
2. `backend/app/config/tags.yaml`:
   - Define the 5 initial Malaysian HR tags: `IC_MyKad`, `Passport`, `Receipt`, `Medical_Certificate`, `Bank_Statement` (each with `display_name`, `visual_prompts`, `keywords`, `regex_patterns`).
3. `backend/app/preprocessors/noop.py`:
   - `@register_preprocessor("passthrough")` → `PassthroughPreprocessor.process(ctx)` returns `ctx` unchanged (records a small note in `ctx.metadata`).
4. `backend/app/classifiers/stub.py`:
   - `@register_classifier("stub_classifier")` → `StubClassifier.classify(ctx)` returns sorted `Prediction` objects for every tag in `tags.yaml` (e.g., using a simple deterministic RGB channel heuristic so mock blue MyKad → `IC_MyKad`, red Passport → `Passport`) with reason `"Sprint 1 stub classifier — replace with Sprint 3 offline engines"`.
5. `backend/app/core/config_loader.py`:
   - Pydantic models: `StepConfig`, `ClassifierConfig`, `PipelineConfig`, `TagDefinition`, `TagsFileConfig`.
   - Functions: `load_pipeline_config(path=None)`, `load_tags_config(path=None)`, `save_tags_config(path, config)`, and `validate_pipeline_components(config)` (checks enabled preprocessors/postprocessors and the classifier exist in their registries, raising `KeyError` if missing).

**Test file to write:** `backend/tests/test_config_loader.py`
- Import `app.preprocessors.noop` and `app.classifiers.stub` so registries are populated.
- Verify default `pipeline.yaml` and `tags.yaml` load cleanly and pass `validate_pipeline_components()`.
- Verify missing `classifier` in YAML raises `pydantic.ValidationError`.
- Verify an unknown preprocessor name in YAML raises `KeyError` in `validate_pipeline_components()`.
- Verify `save_tags_config()` + `load_tags_config()` round-trips cleanly using pytest's `tmp_path` fixture.

**Run & verify:**
```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_config_loader.py -v
```
Expected: `3 passed`.

---

### Task `S1-T4`: Pipeline Orchestrator & Debug Thumbnail Tracer

**File to create:** `backend/app/core/orchestrator.py`

**What to implement:**
1. `PipelineOverrideError(Exception)` carrying `code`, `message`, and `details` (e.g., `UNKNOWN_PREPROCESSOR`, `INVALID_PIPELINE_OVERRIDE`).
2. `encode_debug_thumbnail(img: np.ndarray, max_side: int = 480) -> str`:
   - Resizes RGB or 2D grayscale array preserving aspect ratio (`max_side`), encodes as JPEG, returns `"data:image/jpeg;base64,..."`.
3. `PipelineOrchestrator(pipeline_cfg: PipelineConfig, tags_cfg: TagsFileConfig)`:
   - Validates & caches the default classifier instance on startup.
   - `run(filename: str, image_rgb: np.ndarray, debug: bool = False, pipeline_override: dict | None = None) -> PipelineContext`:
     - Initializes `PipelineContext` with copies of `image_rgb` for `original_rgb` and `current_rgb`, and sets `metadata["width"]` / `metadata["height"]`.
     - Resolves `pipeline_override` if provided (validating any overridden preprocessor/classifier/postprocessor names against registries).
     - Runs enabled Stage 1 preprocessors in order, Stage 2 classifier, and enabled Stage 3 postprocessors.
     - Appends a `StepTrace` for every executed step with `duration_ms` (using `time.perf_counter()`), attaching `debug_image_b64` **only** when `debug=True`.
     - Sorts `ctx.predictions` descending by `confidence`, fills missing `display_name` values from `tags_cfg`, and defaults `primary_tag` / `final_tags` if no postprocessor set them.

**Test file to write:** `backend/tests/test_orchestrator.py`
- Register two temporary test preprocessors (`prep_a` enabled, `prep_b` disabled) in a `try/finally` block.
- Run with `debug=False`: verify only `prep_a` ran, `width`/`height` are in `metadata`, `traces` have valid `duration_ms`, and `debug_image_b64` is `None`.
- Run with `debug=True` and `pipeline_override` enabling `prep_b`: verify both ran in order and preprocessor traces have `"data:image/jpeg;base64,..."` thumbnails.
- Run with an unknown preprocessor in `pipeline_override`: assert `PipelineOverrideError` is raised with `code == "UNKNOWN_PREPROCESSOR"`.

**Run & verify:**
```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_orchestrator.py -v
```
Expected: `2 passed`.

---

### Task `S1-T5`: Image Decoder & FastAPI Skeleton

**Files to create:**
1. `backend/app/core/image_io.py`:
   - `InvalidImageError(Exception)`
   - `decode_image_bytes(raw_bytes: bytes) -> np.ndarray`: validates non-empty bytes, opens with `Pillow`, calls `img.load()` to catch truncated files, converts to `"RGB"`, returns `(H, W, 3) uint8` array (or raises `InvalidImageError`).
2. `backend/app/api/schemas.py`:
   - Pydantic response models matching [Backend_Agile_Implementation_Guide.md](./Backend_Agile_Implementation_Guide.md) Section 2.2: `HealthResponse`, `PredictionItem`, `StepTraceItem`, `ClassifyResponse`, `PipelineComponentsResponse`, `TagConfigSchema`, `ApiErrorDetail`, `ApiErrorEnvelope`.
3. `backend/app/api/routes_health.py`:
   - `GET /api/health` → returns `HealthResponse` (`mode`, `offline_verified=(mode == "local_offline")`, `loaded_classifier`, `available_tags_count`).
4. `backend/app/api/routes_pipeline.py`:
   - `GET /api/pipeline/components` → returns configured steps plus `available_preprocessors` and `available_classifiers` from registries.
5. `backend/app/api/routes_classify.py`:
   - `POST /api/classify?debug=false` → accepts `file: UploadFile` + optional JSON form string `pipeline_override`, decodes bytes via `decode_image_bytes()`, calls `orchestrator.run()`, and returns `ClassifyResponse`.
6. `backend/app/main.py`:
   - `create_app(pipeline_cfg_path=None, tags_cfg_path=None) -> FastAPI`:
     - Imports `app.preprocessors.noop` and `app.classifiers.stub` before loading YAML.
     - Configures CORS (`http://localhost:3000`, `http://localhost:5173`, `http://127.0.0.1:3000`, `http://127.0.0.1:5173`, plus `FRONTEND_ORIGIN` env var).
     - Registers exception handlers converting `InvalidImageError` → HTTP `400` (`INVALID_IMAGE`) and `PipelineOverrideError` → HTTP `400` (`UNKNOWN_PREPROCESSOR` / `INVALID_PIPELINE_OVERRIDE`) using `ApiErrorEnvelope`.
     - Stores `app_mode`, `pipeline_cfg`, `tags_cfg`, and `orchestrator` on `app.state`.
     - Exposes module-level `app = create_app()`.

**Test file to write:** `backend/tests/test_api_skeleton.py`
- Use `from fastapi.testclient import TestClient`:
  - `GET /api/health` → `200`, `mode == "local_offline"`, `offline_verified is True`, `loaded_classifier == "stub_classifier"`, `available_tags_count >= 5`.
  - `GET /api/pipeline/components` → `200`, `"passthrough"` in `available_preprocessors`, `"stub_classifier"` in `available_classifiers`.
  - `POST /api/classify` with `mykad_rgb` PNG bytes + `Origin: http://localhost:3000` header → `200`, CORS header present, all `ClassifyResponse` keys present, `primary_tag == "IC_MyKad"`, `debug_image_b64 is None`.
  - `POST /api/classify?debug=true` → `200`, preprocessor trace includes `"data:image/jpeg;base64,..."`.
  - `POST /api/classify` with `b"not-an-image"` → `400`, `body["error"]["code"] == "INVALID_IMAGE"`.
  - `POST /api/classify` with unknown `pipeline_override` → `400`, `body["error"]["code"] == "UNKNOWN_PREPROCESSOR"`.

**Run & verify:**
```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_api_skeleton.py -v
```
Expected: `3 passed`.

---

## 4. How to Test Everything After Completing Step 1

Once all 5 tasks (`S1-T1` → `S1-T5`) are implemented, verify the entire Step 1 build in **3 ways**:

### Method 1 — Run the Full Automated `pytest` Suite
```powershell
cd backend
.\.venv\Scripts\python.exe -m pytest -v
```
You should see all 5 test files pass (`12 passed` across fixtures, registries, config loader, orchestrator, and API skeleton) in under ~2 seconds with **zero internet usage**.

### Method 2 — Interactive Browser Testing (FastAPI Swagger UI)
1. Start the local server inside `backend\`:
   ```powershell
   .\.venv\Scripts\python.exe -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
   ```
2. Open **`http://127.0.0.1:8000/docs`** in your browser.
3. Test the endpoints interactively:
   - **`GET /api/health`** → Click *Try it out* → *Execute* → confirm `"mode": "local_offline"` and `"offline_verified": true`.
   - **`GET /api/pipeline/components`** → Click *Execute* → confirm `"passthrough"` and `"stub_classifier"` appear.
   - **`POST /api/classify`** → Click *Try it out*, set `debug` to `true`, upload any `.jpg` or `.png` file, and click *Execute* → inspect the returned `primary_tag`, `predictions`, `metadata` (`width`, `height`), and `traces` (`duration_ms` + base64 thumbnail).

### Method 3 — Quick PowerShell CLI Check
While `uvicorn` is running in one terminal, run this in a second PowerShell window:
```powershell
Invoke-RestMethod -Uri "http://127.0.0.1:8000/api/health"
Invoke-RestMethod -Uri "http://127.0.0.1:8000/api/pipeline/components"
```

---

## 5. Common Pitfalls & Quick Fixes

| Issue | Fix |
|---|---|
| `ModuleNotFoundError: No module named 'app'` when running `pytest` | Make sure `backend/pytest.ini` contains `pythonpath = .` and you run `pytest` from inside the `backend\` folder. |
| PowerShell blocks `.\.venv\Scripts\Activate.ps1` (ExecutionPolicy error) | You don't need to activate! Just invoke Python directly via `.\.venv\Scripts\python.exe -m pytest ...` or `.\.venv\Scripts\python.exe -m uvicorn ...`. |
| `KeyError: "Unknown preprocessor 'passthrough'"` at startup | Ensure `app/main.py` imports `app.preprocessors.noop` and `app.classifiers.stub` **before** calling `PipelineOrchestrator(...)` or `validate_pipeline_components(...)`. |
| Testing with real IC / Passport photos | Keep any personal test photos strictly outside the repo (or in `data/private/`, which is gitignored) and **never** commit real PII to GitHub. |

---

## 6. Step 1 Done Checklist & Next Step

- [ ] `backend\.venv` created and 6 packages installed (`fastapi`, `uvicorn[standard]`, `pydantic`, `python-multipart`, `pytest`, `httpx`)
- [ ] All 5 Sprint 1 `pytest` files written and passing (`pytest -v`)
- [ ] Local Swagger UI (`http://127.0.0.1:8000/docs`) verified for `/api/health` and `/api/classify?debug=true`
- [ ] Initial Git commit made (within the 1–7 Dec 2026 commit window)

**Next Step (Step 2 / Sprint 2):** Implement the 9 modular OpenCV/PIL image preprocessors (`exif_orient`, `resize_normalize`, `quality_check`, `document_crop`, `deskew`, `denoise`, `illumination_glare_fix`, `clahe_contrast`, `ocr_binarize`) one by one—simply dropping new files into `app/preprocessors/` and enabling them in `pipeline.yaml` without changing `orchestrator.py` or your API routes.
