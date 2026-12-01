# Step 4 Implementation & Testing Guide (Stage 3: Post-Processors, Batch, Tags CRUD & Zero-Retention Export)

> **Scope:** Design, implement, and verify Stage 3 post-processors (`tag_selector`, `confidence_gate`), batch classification (`POST /api/classify/batch`), dynamic HR tag management (`GET/PUT/DELETE /api/tags`), and zero-retention in-memory HR export (`POST /api/export` + `DELETE /api/session/clear`) (`S4-T1` → `S4-T5`).
> **Prerequisites:** Steps 1–3 complete (`40 passed` across 16 test files). No additional external packages required (uses Python stdlib `zipfile`, `csv`, `io.BytesIO`, `re`, `time`, `collections.OrderedDict` + existing Pillow/FastAPI/Pydantic/PyYAML).

---

## 1. Step 4 Goals & Architecture Invariants

1. **Stage 3 Modular Post-Processors (`@register_postprocessor`):**
   - `tag_selector`: selects `primary_tag` and `final_tags` (`single` or `multi` mode) with safe `"Unclassified"` fallback when `predictions` is empty.
   - `confidence_gate`: flags ambiguous, low-confidence, or severely blurry captures with `needs_review = True` and structured `review_reasons` while keeping `primary_tag` intact for one-click HR confirmation.
2. **Batch Classification (`POST /api/classify/batch`):**
   - Processes multi-file HR uploads with per-file error isolation (one corrupt image records an entry in `errors[]` without failing the batch) and supports `debug=true` and `pipeline_override`.
3. **Dynamic HR Tag Management (`GET/PUT/DELETE /api/tags`):**
   - Lets HR add, update, or remove document tags (keywords, visual prompts, regex rules) via API, validates regex patterns at save time, persists to `tags.yaml`, and refreshes `app.state.orchestrator` immediately (while reusing cached RapidOCR & OpenCLIP models).
4. **Zero-Retention HR Export (`POST /api/export` & `DELETE /api/session/clear`):**
   - Uploaded raw image bytes are held strictly in a bounded-size, TTL-expiring in-memory `EphemeralDocumentStore` (never written to disk).
   - Supports three export formats built purely in RAM (`BytesIO`):
     - `zip_folders`: `<final_tag>/<filename>` (or `Needs_Review/<filename>` when unreviewed) + `summary.csv`.
     - `csv`: UTF-8-BOM (`utf-8-sig`) spreadsheet summary without any raw OCR PII text.
     - `exif_zip`: embeds `HR_TAG:<final_tag>` into JPEG EXIF (`ImageDescription` tag `270` & `XPKeywords` tag `40094`) or PNG `PngInfo` (`HR_Tag`, `Description`), organized into folders + `summary.csv`.
   - Respects HR's UI `manual_override` (a manually verified/re-tagged item exports into its chosen `<final_tag>/` folder even if AI originally flagged `needs_review=True`).
   - With `clear_after_export=True` (default), immediately purges exported `image_id`s from `EphemeralDocumentStore` once the export payload is built.

---

## 2. Target File Layout Inside `src/`

```text
src/
├── app/
│   ├── main.py                              # Updated: registers postprocessors, doc_store, tags_cfg_path, routers & handlers
│   ├── api/
│   │   ├── schemas.py                       # Updated: Batch, Tag CRUD, Export & SessionClear schemas
│   │   ├── routes_classify.py               # Updated: stores bytes in doc_store + adds POST /api/classify/batch
│   │   ├── routes_tags.py                   # S4-T4: GET /api/tags, PUT/DELETE /api/tags/{tag_id}
│   │   └── routes_export.py                 # S4-T5: POST /api/export, DELETE /api/session/clear
│   ├── core/
│   │   └── exporter.py                      # S4-T2: EphemeralDocumentStore, ExportError, CSV/ZIP/EXIF builders
│   ├── postprocessors/
│   │   ├── __init__.py                      # Updated: imports & exports register_all_postprocessors()
│   │   ├── tag_selector.py                  # S4-T1: @register_postprocessor("tag_selector")
│   │   └── confidence_gate.py               # S4-T1: @register_postprocessor("confidence_gate")
│   └── config/
│       └── pipeline.yaml                    # Updated: enables tag_selector & confidence_gate
└── tests/
    ├── test_postprocessors.py               # S4-T1 paired tests
    ├── test_exporter.py                     # S4-T2 paired tests
    ├── test_api_batch_tags_export.py        # S4-T3/T4/T5 API integration tests (isolated tmp_path tags.yaml)
    ├── test_config_loader.py                # Updated: imports app.postprocessors & checks default postprocessors
    ├── test_orchestrator.py                 # Updated: imports app.postprocessors
    ├── test_api_skeleton.py                 # Updated: checks tag_selector & confidence_gate in available_postprocessors
    ├── test_step2_pipeline_e2e.py           # Updated: imports app.postprocessors & expects 12 traces
    └── test_step3_classifiers_e2e.py        # Updated: imports app.postprocessors
```

---

## 3. Task-by-Task Module Specifications (`S4-T1` → `S4-T5`)

### Task `S4-T1`: Stage 3 Post-Processors (`src/app/postprocessors/`)
1. **`tag_selector.py` (`@register_postprocessor("tag_selector")`):**
   - Params: `mode: str = "single"` (`"single"` | `"multi"`), `max_tags: int = 2`, `secondary_threshold: float = 0.45`, `secondary_ratio: float = 0.70`, `fallback_tag: str = "Unclassified"`.
   - Behavior:
     - If `ctx.predictions` is empty: sets `ctx.primary_tag = fallback_tag`, `ctx.final_tags = [fallback_tag]`, `ctx.needs_review = True`.
     - Otherwise sets `ctx.primary_tag = ctx.predictions[0].tag`.
     - In `"single"` mode: `ctx.final_tags = [ctx.primary_tag]`.
     - In `"multi"` mode: includes additional top tags up to `max_tags` where `pred.confidence >= secondary_threshold` and `pred.confidence >= top_conf * secondary_ratio`.
     - Records `ctx.metadata["tag_selection_mode"]`.
2. **`confidence_gate.py` (`@register_postprocessor("confidence_gate")`):**
   - Params: `min_confidence: float = 0.50`, `min_margin: float = 0.10`, `flag_on_blur: bool = True`, `flag_on_dark: bool = False`, `review_label: str = "Needs_Review"`.
   - Behavior:
     - Computes `top_conf` and `margin = (p0 - p1)` (or `p0` if only 1 prediction).
     - Evaluates review reasons:
       - Empty predictions → `"no_predictions"`
       - `top_conf < min_confidence` → `"low_confidence"`
       - `len(predictions) >= 2 and margin < min_margin` → `"ambiguous_margin"`
       - `flag_on_blur and ctx.metadata.get("is_blurry")` → `"severe_blur"`
       - `flag_on_dark and ctx.metadata.get("is_dark")` → `"too_dark"`
     - If any reason triggers, sets `ctx.needs_review = True` (preserving `ctx.primary_tag` so HR sees the top recommendation).
     - Records `ctx.metadata["review_reasons"]`, `ctx.metadata["confidence_margin"]`, `ctx.metadata["confidence_gate_applied"] = True`, and `ctx.metadata["review_label"]`.

### Task `S4-T2`: Zero-Retention Exporter (`src/app/core/exporter.py`)
- **`ExportError(Exception)`:** `code`, `message`, `status_code=400`, `details`.
- **`StoredDocument` & `EphemeralDocumentStore`:**
  - In-memory `OrderedDict` (`max_items=100`, `ttl_seconds=900`).
  - Automatic TTL pruning on access/write and LRU eviction beyond `max_items`.
  - Methods: `put(image_id, filename, raw_bytes)`, `get(image_id)`, `delete(image_id)`, `delete_many(image_ids)`, `clear() -> int`, `__len__()`.
- **`sanitize_path_segment(name, fallback="Unclassified")`:** Prevents path traversal (`..`, `/`, `\`) and strips Windows forbidden characters (`<>:"/\|?*`).
- **`build_csv_export(items)`:** Returns UTF-8-BOM (`utf-8-sig`) bytes with columns `image_id,filename,predicted_tag,final_tag,manual_override,confidence,needs_review,review_reasons` (zero raw OCR PII).
- **`build_zip_folders_export(items, separate_review_folder=True)`:**
  - Routes `item` to `Needs_Review/<safe_filename>` when `item.needs_review and separate_review_folder and not item.manual_override`, else `<safe_final_tag>/<safe_filename>`.
  - Deduplicates duplicate filenames inside the same folder (`file.png`, `file_2.png`).
  - Writes `summary.csv` at ZIP root.
- **`build_exif_zip_export(items, separate_review_folder=True)`:**
  - Embeds `HR_TAG:<final_tag>` into JPEG EXIF `ImageDescription` (`270`) + `XPKeywords` (`40094`) or PNG `PngInfo` (`HR_Tag`, `Description`), with safe fallback to raw bytes if an image cannot be re-encoded.

### Task `S4-T3`: Batch Classification (`src/app/api/routes_classify.py` & `schemas.py`)
- `POST /api/classify` stores uploaded `(ctx.image_id, filename, raw_bytes)` in `request.app.state.doc_store`.
- `POST /api/classify/batch?debug=false`:
  - Accepts `files: list[UploadFile] = File(...)` and optional `pipeline_override: str | None = Form(default=None)`.
  - Rejects empty list with HTTP `400` (`NO_FILES_PROVIDED`) and validates `pipeline_override` upfront.
  - Processes each file independently; catches `InvalidImageError` per file into `errors[]` without aborting valid files; caches valid images in `doc_store`; returns `BatchClassifyResponse(total, succeeded, failed, needs_review_count, results, errors)`.

### Task `S4-T4`: Dynamic HR Tag Management (`src/app/api/routes_tags.py`)
- `TagManagementError(Exception)` carrying `code`, `message`, `status_code`, `details`.
- `GET /api/tags` → returns `TagsListResponse(tags=...)`.
- `PUT /api/tags/{tag_id}` → validates `tag_id` (`^[A-Za-z0-9][A-Za-z0-9_\-]{0,63}$`) -> `400 INVALID_TAG_ID`, validates every regex in `regex_patterns` via `re.compile(...)` -> `400 INVALID_REGEX_PATTERN`, updates `app.state.tags_cfg`, persists via `save_tags_config(app.state.tags_cfg_path, app.state.tags_cfg)`, rebuilds `app.state.orchestrator = PipelineOrchestrator(app.state.pipeline_cfg, app.state.tags_cfg)`, returns `TagResponse(tag_id, config, created)`.
- `DELETE /api/tags/{tag_id}` → `404 TAG_NOT_FOUND` if missing, `400 CANNOT_DELETE_LAST_TAG` if `len(tags) <= 1`, deletes & persists & refreshes orchestrator, returns `TagDeleteResponse(deleted_tag_id, remaining_count)`.

### Task `S4-T5`: Export & Session Clear Endpoints (`src/app/api/routes_export.py` & `main.py`)
- `POST /api/export`: accepts `ExportRequest(format="zip_folders"|"csv"|"exif_zip", items=[...], separate_review_folder=True, clear_after_export=True)`.
  - Validates `items` non-empty (`400 EMPTY_EXPORT_ITEMS`).
  - Looks up `raw_bytes` from `app.state.doc_store` for `zip_folders` / `exif_zip` (`404 DOCUMENT_NOT_FOUND` if missing/expired).
  - Builds in-memory payload, deletes exported `image_id`s from `doc_store` if `clear_after_export=True`, returns binary `Response` (`application/zip` or `text/csv; charset=utf-8`) with `Content-Disposition: attachment; filename=...`.
- `DELETE /api/session/clear`: clears `app.state.doc_store` and returns `SessionClearResponse(cleared_count=...)`.
- `src/app/config/pipeline.yaml` enables `tag_selector` and `confidence_gate` under `postprocessors`.

---

## 4. Pre-Coding Recheck Checklist

- [x] **Step 1–3 Regression Compatibility:**
  - `test_config_loader.py`, `test_orchestrator.py`, `test_step2_pipeline_e2e.py`, and `test_step3_classifiers_e2e.py` import `app.postprocessors` so default `pipeline.yaml` resolves `tag_selector` and `confidence_gate`.
  - `test_step2_pipeline_e2e.py` trace count updated from `10` to `12` (`9` preprocessors + `1` classifier + `2` postprocessors).
  - `test_api_skeleton.py` checks `needs_review is False` on crisp `mykad_rgb` (`hybrid_ensemble` top confidence `~0.99 >= 0.50`, margin `>= 0.10`, `is_blurry=False`), and asserts `tag_selector` & `confidence_gate` in `available_postprocessors`.
- [x] **Test Isolation for `tags.yaml`:** `test_api_batch_tags_export.py` copies `tags.yaml` to `tmp_path` and initializes `create_app(tags_cfg_path=tmp_tags_path)` so repository `src/app/config/tags.yaml` is never mutated during tests.
- [x] **Zero-Retention & PDPA Safety:** `EphemeralDocumentStore` never touches disk, `clear_after_export=True` purges images after download, and `summary.csv` / `csv` exports contain zero raw OCR text.
