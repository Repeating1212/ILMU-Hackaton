# Step 6 Implementation Guide — Zero-Build Modular Frontend, FastAPI Serving & E2E Verification

## 1. Objective & Architecture Choice (Option A)

Step 6 delivers the **HR Local Offline Document Classifier Web UI** inside `src/frontend/` using **Option A: Zero-Build Modular HTML5 + CSS3 + Native ES Modules**, served directly by the existing FastAPI application (`GET /` and `/assets/*`).

### Why Option A Fits Both Execution Modes
- **Zero External Network Dependencies:** No CDN `<script>` tags, no external font `<link>`s, and no external icons. Every asset resides locally under `src/frontend/`, guaranteeing 100% offline operation under `APP_MODE=local_offline`.
- **Single-Service Launch:** `src/scripts/run_server.py` serves both the backend JSON API (`/api/*`) and the Web UI (`/`) from one FastAPI process—ideal for non-technical HR users locally (`http://127.0.0.1:8000/`) and effortless public demo hosting under `APP_MODE=demo_sandbox`.
- **Modular Maintainability:** Browser logic is split cleanly into 9 single-purpose ES Modules (`dom.js`, `api.js`, `state.js`, `pipeline.js`, `demo.js`, `inspector.js`, `review.js`, `tags.js`, `main.js`) with zero build tooling required.

---

## 2. Exact API Contracts Used by the Frontend

| Feature | Method & Path | Request Payload / Query | Key Response Fields / Error Codes |
|---|---|---|---|
| **Health & Mode Policy** | `GET /api/health` | — | `mode` (`local_offline` \| `demo_sandbox`), `offline_verified`, `loaded_classifier`, `available_tags_count`, `demo_samples_enabled`, `persist_tag_changes`, `max_upload_mb`, `max_batch_files` |
| **Pipeline Components** | `GET /api/pipeline/components` | — | `preprocessors[]`, `classifier`, `postprocessors[]`, `available_preprocessors[]`, `available_classifiers[]`, `available_postprocessors[]` |
| **Single Classification** | `POST /api/classify?debug=true` | `multipart/form-data`: `file`, optional `pipeline_override` JSON string | `ClassifyResponse` (`image_id`, `filename`, `primary_tag`, `final_tags[]`, `needs_review`, `predictions[]`, `metadata`, `traces[]`); errors `INVALID_IMAGE` (`400`), `FILE_TOO_LARGE` (`413`), `INVALID_PIPELINE_OVERRIDE` (`400`) |
| **Batch Classification** | `POST /api/classify/batch?debug=true` | `multipart/form-data`: repeated `files`, optional `pipeline_override` JSON string | `BatchClassifyResponse` (`total`, `succeeded`, `failed`, `needs_review_count`, `results[]`, `errors[]`); errors `NO_FILES_PROVIDED` (`400`), `BATCH_TOO_LARGE` (`400`) |
| **Demo Samples Catalog** | `GET /api/demo/samples` | *(strictly `demo_sandbox`)* | `DemoSamplesListResponse` (`mode`, `count`, `samples[]` with `preview_thumbnail_b64` data URI, `challenge_tags[]`, `expected_tag`, `expected_needs_review`); `DEMO_MODE_DISABLED` (`403`) in `local_offline` |
| **Demo Sample Raw Image** | `GET /api/demo/samples/{sample_id}/image` | *(strictly `demo_sandbox`)* | Raw PNG/JPEG image bytes; `DEMO_SAMPLE_NOT_FOUND` (`404`) |
| **Demo Classify Single / All** | `POST /api/demo/classify/{sample_id}?debug=true` & `POST /api/demo/classify-all?debug=true` | Optional `FormData` `pipeline_override` JSON string | Single returns `ClassifyResponse`; Classify All returns `BatchClassifyResponse` |
| **HR Export** | `POST /api/export` | `ExportRequest` JSON (`format`: `zip_folders` \| `csv` \| `exif_zip`, `items[]`, `separate_review_folder`, `clear_after_export`) | Binary download stream + `Content-Disposition`; errors `EMPTY_EXPORT_ITEMS` (`400`), `DOCUMENT_NOT_FOUND` (`404`) |
| **Zero-Retention Clear** | `DELETE /api/session/clear` | — | `SessionClearResponse` (`cleared_count`) |
| **Tag CRUD** | `GET /api/tags`, `PUT /api/tags/{tag_id}`, `DELETE /api/tags/{tag_id}` | `TagConfigSchema` JSON (`display_name`, `visual_prompts[]`, `keywords[]`, `regex_patterns[]`) | `TagsListResponse`, `TagResponse`, `TagDeleteResponse`; errors `INVALID_TAG_ID` (`400`), `INVALID_REGEX_PATTERN` (`400`), `TAG_NOT_FOUND` (`404`), `CANNOT_DELETE_LAST_TAG` (`400`) |

All structured API errors follow `ApiErrorEnvelope`: `{"error": {"code": "...", "message": "...", "details": {...}}}`.

---

## 3. Task Breakdown (`S6-T1` → `S6-T5`)

### `S6-T1` — App Shell, Privacy Mode Banner & System Status
- **Header Bar:** Displays brand title, live **Dual-Mode Privacy Banner Pill** (`Local Offline Verified — Zero Cloud Calls` in green when `local_offline`; `Demo Sandbox — Synthetic Docs Only` in amber when `demo_sandbox`), active classifier/tag/RAM-document counters, and a 1-click **Clear Session RAM** button (`DELETE /api/session/clear`).
- **Tab Bar:** `Classify & Review`, `HR Tag Manager`, `System & Privacy`.
- **`System & Privacy` Tab:** Live `GET /api/health` policy card, registered vs active 3-stage plugins from `GET /api/pipeline/components`, and PDPA Zero-Retention checklist.

### `S6-T2` — Single & Batch Uploader + Live Pipeline Override + HR Review Queue
- **Uploader & Debug Toggle:** Drag-and-drop & file picker supporting multi-file selection, displaying policy limits (`max_upload_mb`, `max_batch_files`), with **Debug Pipeline Inspector (`?debug=true`)** enabled by default.
- **Collapsible Live Pipeline Override Panel (`pipeline.js`):**
  - Toggle any Stage 1 OpenCV preprocessor (`exif_orient` → `ocr_binarize`) on/off while preserving configured YAML parameters.
  - Switch Stage 2 classifier across `available_classifiers` (passing `params: {}` when overriding away from the YAML default classifier so `hybrid_ensemble` params are not leaked to `ocr_keyword` / `clip_zeroshot` / `stub_classifier` / `ollama_vlm`).
  - Adjust Stage 3 `confidence_gate.min_confidence` (`0.10`–`0.95`) and **Reset to YAML Defaults**.
- **HR Review Queue (`review.js`):**
  - KPI strip (`Total`, `Ready`, `Needs Review`, `Overridden`), status filter tabs (`all`, `needs_review`, `ready`, `overridden`), and tag filter dropdown.
  - Batch error callout displaying per-file `INVALID_IMAGE` / `FILE_TOO_LARGE` failures without losing valid results.
  - Queue cards showing thumbnail, predicted tag + confidence bar, status badges (`Ready` / `Needs Review` / `Reviewed` / `RAM Purged`), `review_reasons` chips, top PDPA-safe `reasons[]`, **Manual Tag Override** dropdown, **Mark Reviewed** toggle, and **Inspect Pipeline** button.

### `S6-T3` — Visual OpenCV Pipeline Inspector Modal (`inspector.js`)
- Modal triggered per queue item (closes via button, backdrop click, or `Escape` key):
  - Summary header with filename, Primary Tag vs Final Tag, confidence, total latency (`sum(traces.duration_ms)`), and extracted quality/preprocessing telemetry (`blur_score`, `is_blurry`, `brightness`, `glare_ratio`, `exif_orientation`, `exif_oriented`, `doc_cropped`, `doc_crop_reason`, `deskew_angle_deg`, `glare_pixels_before → glare_pixels_after`, `ensemble_weights`, `ocr_char_count`, `ocr_view_used`).
  - **Stage 1 Filmstrip:** All Stage 1 `traces[]`, rendering `debug_image_b64` directly (`data:image/jpeg;base64,...` already included) with `duration_ms` and explicit callout badge on `ocr_binarize`: `"Parallel OCR View — current_rgb color preserved"`.
  - **Stage 2 & Stage 3 Breakdown:** Ranked `predictions[]` table with confidence bars + `reasons[]`, plus Stage 3 `confidence_margin` and `review_reasons`.

### `S6-T4` — Conditional Demo Sandbox Gallery (`demo.js`) & HR Export Bar (`review.js`)
- **Demo Sandbox Gallery:** Rendered strictly when `health.demo_samples_enabled === true` (stays completely hidden in `local_offline`). Lists all 6 synthetic samples with challenge badges and supports **Test Single** (`POST /api/demo/classify/{sample_id}`) and **Run All 6 Samples** (`POST /api/demo/classify-all`).
- **HR Export Bar:** Format selector (`zip_folders`, `exif_zip`, `csv`), toggles for `separate_review_folder` (default checked) and `clear_after_export` (default checked), client-side guard preventing binary ZIP exports when selected items have already been purged from RAM (advising CSV export or re-run), and automatic Blob download parsed from `Content-Disposition`.

### `S6-T5` — Dynamic HR Tag Manager (`tags.js`), FastAPI Static Mounting (`src/app/main.py`) & Paired Tests
- **Tag Manager Tab:** Persistence mode notice (`persist_tag_changes` true → saved to `tags.yaml`; false → ephemeral RAM-only in `demo_sandbox`). Sidebar tag list + editor form splitting `keywords` and `visual_prompts` cleanly and splitting `regex_patterns` strictly by newline `\r?\n` (never by comma, preserving regex quantifiers such as `{1,3}`). Surfaces backend `ApiErrorEnvelope` validation codes (`INVALID_TAG_ID`, `INVALID_REGEX_PATTERN`, `CANNOT_DELETE_LAST_TAG`) inline.
- **FastAPI Serving (`src/app/main.py`):**
  - Registers Windows-safe MIME types (`mimetypes.add_type`) for `.js`, `.css`, `.svg`.
  - Adds optional `frontend_dir: str | Path | None = None` parameter on `create_app(...)` defaulting to `src/frontend`.
  - After all `/api/*` routers are included, mounts `/assets` via `StaticFiles` (if `assets/` exists) and serves `GET /` via `FileResponse` (with `Cache-Control: no-cache`), ensuring zero shadowing of `/api/*`, `/docs`, `/openapi.json`, or API 404 JSON responses.

---

## 4. Security, Privacy & Pitfall Guardrails

1. **XSS Safety:** All backend/user-supplied strings (`filename`, `tag_id`, `display_name`, `reasons[]`, error messages) pass through `escapeHtml()` before HTML interpolation.
2. **Base64 Data URLs:** `debug_image_b64` and `preview_thumbnail_b64` already begin with `data:image/jpeg;base64,`; never prepend a duplicate prefix.
3. **Zero External URLs:** No `http://` or `https://` links or CDN imports anywhere in `src/frontend/` (including comments).
4. **ObjectURL Cleanup:** Revoke `URL.createObjectURL(...)` handles when clearing the queue to avoid browser memory leaks.

---

## 5. Verification & Automated Testing Plan

### Paired Test Files
1. **`src/tests/test_frontend_assets.py`** *(pure filesystem tests — executes inside restricted sandbox)*:
   - `test_frontend_required_files_exist`: checks `index.html`, `assets/styles.css`, and all 9 JS modules exist and are non-empty.
   - `test_frontend_zero_external_network_assets`: enforces zero `https?://` references across all `.html`, `.css`, `.js` files in `src/frontend/`.
   - `test_frontend_asset_and_module_imports_resolve`: validates all `/assets/...` references in `index.html` and relative `./...` ES module imports across JS files resolve to real files.
2. **`src/tests/test_frontend_serving.py`** *(FastAPI `TestClient` E2E tests — executes in full suite outside sandbox on Windows)*:
   - `test_root_serves_frontend_html_in_both_modes`: verifies `GET /` in both `local_offline` and `demo_sandbox` returns `200`, `text/html`, and links `/assets/styles.css` + `/assets/js/main.js`.
   - `test_static_assets_served_with_correct_content_types`: verifies `/assets/styles.css` (`text/css`) and key `/assets/js/*.js` modules (`javascript` MIME type).
   - `test_frontend_does_not_shadow_api_or_docs`: verifies `/api/health`, `/api/pipeline/components`, `/api/tags`, `/docs`, `/openapi.json` return `200`, and `/api/nonexistent-endpoint` returns `404` JSON.
   - `test_end_to_end_demo_ui_workflow_with_debug_inspector_and_export`: executes `GET /api/health` → `GET /api/demo/samples` → `POST /api/demo/classify/sample_mykad_tilted?debug=true` → `POST /api/export` (`zip_folders`, `clear_after_export=True`) → `DELETE /api/session/clear`.

### Verification Commands
1. **JS Syntax Check (sandboxed):** Pipe all `src/frontend/assets/js/*.js` through `node --input-type=module --check`.
2. **Non-`TestClient` Pytest Suite (sandboxed):** Run `.\src\.venv\Scripts\python.exe -m pytest -c src/pytest.ini` ignoring the `TestClient` test files (`43 passed` expected).
3. **Full Step 1–6 Pytest Suite (`BypassSandbox: true`):** Run `.\src\.venv\Scripts\python.exe -m pytest -c src/pytest.ini -v` (`61 passed` expected across 24 test files, zero warnings).
