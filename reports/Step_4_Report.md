# Step 4 Implementation Report

> **Audience:** Human readers only. Agents are instructed via `AGENTS.md` not to read `reports/`.

---

## Introduction — What Needs to Be Done

The goal of **Step 4** is to complete the HR workflow backend by adding **Stage 3 post-processors, multi-file batch classification, dynamic HR tag management, and zero-retention in-memory HR export** (`S4-T1` → `S4-T5`). Specifically, Step 4 needs to:

1. **Plan & Recheck Design First (`Implementation_Doc/Step4_Postprocessors_And_Export_Guide.md`):** Specify post-processor rules, RAM-only storage lifecycle, path sanitization, EXIF/PNG metadata embedding, tag validation, and regression compatibility before writing code.
2. **`S4-T1` — Stage 3 Post-Processors (`tag_selector`, `confidence_gate`):** Select single or multi-tag outputs (`primary_tag`, `final_tags`) and flag low-confidence, ambiguous, or severely blurry documents (`needs_review=True` + `review_reasons`) while keeping the best recommended tag visible to HR.
3. **`S4-T2` — Zero-Retention In-Memory Exporter (`src/app/core/exporter.py`):** Implement a bounded-capacity, TTL-expiring RAM-only `EphemeralDocumentStore` (never writing HR images to disk), path sanitization, and in-memory `csv`, `zip_folders`, and `exif_zip` builders respecting manual HR tag overrides.
4. **`S4-T3` — Batch Classification (`POST /api/classify/batch`):** Classify multiple uploaded files in one request with per-file error isolation so one corrupted upload does not fail valid documents.
5. **`S4-T4` — Dynamic HR Tag CRUD (`GET/PUT/DELETE /api/tags`):** Allow HR to list, add/update (validating tag IDs and regex syntax), and delete tags with live YAML persistence and orchestrator refresh while blocking deletion of the final remaining tag.
6. **`S4-T5` — Export & Session Clear Endpoints (`POST /api/export`, `DELETE /api/session/clear`):** Stream sorted ZIP/CSV/EXIF-ZIP downloads directly from RAM, auto-purge exported images (`clear_after_export=True`), and enable `tag_selector` + `confidence_gate` in `src/app/config/pipeline.yaml`.

---

## Status Summary

| Task | Scope | Status |
|---|---|---|
| Step 4 Planning Doc | `Implementation_Doc/Step4_Postprocessors_And_Export_Guide.md` written & rechecked | Completed |
| `S4-T1` | `tag_selector.py`, `confidence_gate.py`, `postprocessors/__init__.py` + `test_postprocessors.py` | Completed |
| `S4-T2` | `core/exporter.py` (`EphemeralDocumentStore`, CSV/ZIP/EXIF builders) + `test_exporter.py` | Completed |
| `S4-T3` | `POST /api/classify/batch` & RAM byte caching in `routes_classify.py` | Completed |
| `S4-T4` | `routes_tags.py` (`GET/PUT/DELETE /api/tags`, validation & live reload) | Completed |
| `S4-T5` | `routes_export.py` (`POST /api/export`, `DELETE /api/session/clear`), `main.py`, `pipeline.yaml` + `test_api_batch_tags_export.py` | Completed |

---

## Implementation Details

### 1. Stage 3 Post-Processors (`S4-T1`)
- **`src/app/postprocessors/tag_selector.py` (`tag_selector`):** Supports `"single"` and `"multi"` tag modes, sets `primary_tag` and `final_tags`, and falls back safely to `"Unclassified"` (`needs_review=True`) when predictions are empty.
- **`src/app/postprocessors/confidence_gate.py` (`confidence_gate`):** Flags `"low_confidence"` (`< 0.50`), `"ambiguous_margin"` (`< 0.10`), `"severe_blur"`, or `"too_dark"` with `needs_review=True` and `review_reasons` while preserving `primary_tag`.
- Enabled both post-processors in `src/app/config/pipeline.yaml` and wired `register_all_postprocessors()` in `src/app/main.py`.

### 2. Zero-Retention Document Store & Export Builders (`S4-T2`)
- **`EphemeralDocumentStore` (`src/app/core/exporter.py`):** Bounded `OrderedDict` (`max_items=100`, `ttl_seconds=900`) holding uploaded image bytes strictly in RAM with automatic TTL pruning and LRU eviction (zero disk storage).
- **Export Builders:**
  - `build_csv_export`: UTF-8-BOM (`utf-8-sig`) spreadsheet manifest without raw OCR PII.
  - `build_zip_folders_export`: Organizes files into `<final_tag>/<filename>` (or `Needs_Review/<filename>` when unreviewed), honors `manual_override=True`, deduplicates colliding filenames, sanitizes traversal/invalid path characters, and includes `summary.csv`.
  - `build_exif_zip_export`: Embeds `HR_TAG:<final_tag>` into JPEG EXIF (`ImageDescription` tag `270` and `XPKeywords` tag `40094`) or PNG `PngInfo` (`HR_Tag`, `Description`) purely in memory.

### 3. Batch Classification, Tag Management & Export APIs (`S4-T3` → `S4-T5`)
- **`POST /api/classify/batch` (`src/app/api/routes_classify.py`):** Processes multi-file uploads with per-file `InvalidImageError` isolation into `errors[]`, tracks `needs_review_count`, and caches valid files in `doc_store`.
- **`GET /api/tags`, `PUT /api/tags/{tag_id}`, `DELETE /api/tags/{tag_id}` (`src/app/api/routes_tags.py`):** Validates tag IDs and regex patterns (`400 INVALID_TAG_ID` / `INVALID_REGEX_PATTERN`), protects the last remaining tag (`400 CANNOT_DELETE_LAST_TAG`), persists `tags.yaml`, and refreshes `app.state.orchestrator`.
- **`POST /api/export` & `DELETE /api/session/clear` (`src/app/api/routes_export.py`):** Streams `zip_folders`, `csv`, or `exif_zip` attachments from RAM, purges exported `image_id`s when `clear_after_export=True`, and supports explicit session wipe via `DELETE /api/session/clear`.

---

## Testing & Verification

1. **Non-`TestClient` Unit & Zero-Network Offline Suite (Inside Restricted Sandbox):**
   ```powershell
   .\src\.venv\Scripts\python.exe -m pytest -c src/pytest.ini --ignore=src/tests/test_api_skeleton.py --ignore=src/tests/test_step2_pipeline_e2e.py --ignore=src/tests/test_step3_classifiers_e2e.py --ignore=src/tests/test_api_batch_tags_export.py -v
   ```
   Result: **`36 passed in 29.71s`**

2. **Full Step 1–4 Suite (Outside Sandbox for Windows `TestClient` Loopback Socket):**
   ```powershell
   .\src\.venv\Scripts\python.exe -m pytest -c src/pytest.ini -v
   ```
   Result: **`48 passed in 80.14s`** (zero failures, zero warnings) across all 19 test files, including the 3 new Step 4 test suites:

| New Step 4 Test File | Tests | Scope Verified | Result |
|---|---|---|---|
| `src/tests/test_postprocessors.py` | 2 | Single/multi/empty `tag_selector` & `confidence_gate` blur/margin/confidence flags | Passed |
| `src/tests/test_exporter.py` | 3 | `EphemeralDocumentStore` LRU/TTL/clear, path sanitization, CSV/ZIP/EXIF-ZIP | Passed |
| `src/tests/test_api_batch_tags_export.py` | 3 | `/classify/batch` error isolation, `/tags` CRUD + guards, `/export` overrides & zero-retention purge | Passed |

All 16 existing Step 1–3 test files (`40` tests) also passed with zero regressions.

---

## How to Review the Complete HR Workflow Backend

1. Start the local backend server from the repository root:
   ```powershell
   .\src\.venv\Scripts\python.exe -m uvicorn app.main:app --app-dir src --reload --host 127.0.0.1 --port 8000
   ```
2. Open **`http://127.0.0.1:8000/docs`** to test:
   - **`POST /api/classify/batch`** → upload multiple documents at once and inspect `results[]`, `needs_review_count`, and per-file errors.
   - **`GET /api/tags` & `PUT /api/tags/{tag_id}`** → inspect or add custom HR tags dynamically.
   - **`POST /api/export`** → download sorted `zip_folders`, `csv`, or `exif_zip` directly from RAM with automatic zero-retention purge.

---

## Conclusion — What Has Been Done

**Step 4 (`S4-T1` → `S4-T5`) is complete and verified.** The full 3-stage pipeline (`9` OpenCV preprocessors → `hybrid_ensemble` offline AI classifier → `tag_selector` + `confidence_gate`) plus batch processing, dynamic tag CRUD, and zero-retention RAM-only ZIP/CSV/EXIF exports are live and verified by **48 passing automated tests across 19 test files** (zero failures, zero warnings). The backend is ready for **Step 5** (`local_offline` vs `demo_sandbox` dual-mode & synthetic judge samples).
