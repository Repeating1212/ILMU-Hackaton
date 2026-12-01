# Step 5 Implementation & Testing Guide (Dual-Mode Execution & Synthetic Demo Sandbox)

> **Scope:** Implement and verify **Dual-Mode Execution (`local_offline` vs `demo_sandbox`)**, runtime privacy/bind-host hardening, upload/batch safety limits, a 100% synthetic 6-document demo catalog (`/api/demo/*`), and a mode-aware server launcher (`S5-T1` → `S5-T4`).
> **Prerequisites:** Steps 1–4 complete (`48 passed` across 19 test files, zero warnings). No additional packages needed.

---

## 1. Step 5 Goals & Dual-Mode Architecture Invariants

| Capability | `APP_MODE=local_offline` *(Default for Real HR)* | `APP_MODE=demo_sandbox` *(Public Judge Live Link)* |
|---|---|---|
| Default Bind Host | `127.0.0.1` *(non-loopback hosts rejected)* | `0.0.0.0` *(publicly hostable)* |
| `offline_verified` | `True` (`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`) | `False` *(synthetic sandbox)* |
| `/api/demo/*` Endpoints | **Disabled** (HTTP `403 DEMO_MODE_DISABLED`) | **Enabled** (`6` 100% synthetic zero-PII samples) |
| Tag CRUD (`PUT`/`DELETE /api/tags`) | Persists to `tags.yaml` + live reload | Ephemeral in-memory only (`persist_tag_changes=False`) |
| Upload / Batch Limits | `15 MB` per file / `50` files per batch | `10 MB` per file / `15` files per batch |

---

## 2. Target File Layout Inside `src/`

```text
src/
├── scripts/
│   └── run_server.py                        # S5-T4: Mode-aware uvicorn launcher with bind guard
├── app/
│   ├── main.py                              # Updated: app_mode arg, RuntimePolicy, DemoModeError handler, demo router
│   ├── api/
│   │   ├── schemas.py                       # Updated: additive HealthResponse fields + DemoSample schemas
│   │   ├── routes_health.py                 # Updated: exposes policy flags in GET /api/health
│   │   ├── routes_classify.py               # Updated: upload size & batch count guards
│   │   ├── routes_tags.py                   # Updated: respects persist_tag_changes policy
│   │   └── routes_demo.py                   # S5-T3: GET /samples, GET /image, POST /classify, POST /classify-all
│   └── core/
│       ├── runtime_mode.py                  # S5-T1: AppMode, RuntimePolicy, resolve/build/env/bind checks
│       └── demo_samples.py                  # S5-T2: 6 programmatic synthetic HR demo samples + thumbnails
└── tests/
    ├── test_runtime_mode.py                 # S5-T1 paired tests
    ├── test_demo_samples.py                 # S5-T2 paired tests
    └── test_api_dual_mode.py                # S5-T3/T4 dual-mode API & 2-click judge workflow tests
```

---

## 3. Task-by-Task Module Specifications (`S5-T1` → `S5-T4`)

### Task `S5-T1`: Runtime Mode Policy & Offline Guard (`src/app/core/runtime_mode.py`)
- **`AppMode = Literal["local_offline", "demo_sandbox"]`**
- **`RuntimePolicy` (frozen dataclass):**
  - `mode: AppMode`
  - `offline_verified: bool`
  - `demo_samples_enabled: bool`
  - `local_files_only: bool`
  - `persist_tag_changes: bool`
  - `default_bind_host: str`
  - `max_upload_mb: int`
  - `max_upload_bytes: int`
  - `max_batch_files: int`
- **Functions:**
  - `resolve_app_mode(explicit_mode: str | None = None) -> AppMode`: checks `explicit_mode`, then `APP_MODE` env var; safely defaults unknown values to `"local_offline"`.
  - `build_runtime_policy(explicit_mode: str | None = None) -> RuntimePolicy`: constructs policy with optional `MAX_UPLOAD_MB` and `MAX_BATCH_FILES` env overrides.
  - `apply_offline_environment(policy: RuntimePolicy) -> None`: sets `HF_HUB_OFFLINE="1"` and `TRANSFORMERS_OFFLINE="1"` when `policy.mode == "local_offline"`.
  - `validate_bind_host(host: str, mode: AppMode) -> None`: raises `ValueError` if `mode == "local_offline"` and `host.strip().lower()` is not in `{"127.0.0.1", "localhost", "::1"}`.

### Task `S5-T2`: Self-Contained 100% Synthetic Demo Samples (`src/app/core/demo_samples.py`)
- **`DemoModeError(Exception)`:** `code`, `message`, `status_code=403`, `details`.
- **`DemoSampleEntry` (frozen dataclass):** `sample_id`, `title`, `description`, `filename`, `content_type`, `expected_tag`, `expected_needs_review`, `challenge_tags`, `preview_thumbnail_b64`, `raw_bytes`.
- **6 Programmatic Zero-PII Samples** (generated in memory via Pillow/OpenCV/NumPy without importing `src/tests/`):
  1. `sample_mykad_tilted` (`IC_MyKad`, tilted `8°` on desk background + specular glare hotspot, PNG)
  2. `sample_passport_rotated` (`Passport`, EXIF Orientation `6` = 90° CW + maroon header + fake MRZ, JPEG)
  3. `sample_receipt_clean` (`Receipt`, Malaysian tax invoice with `RM 20.67`, PNG)
  4. `sample_mc_clean` (`Medical_Certificate`, bilingual clinic MC slip, PNG)
  5. `sample_bank_statement` (`Bank_Statement`, formal account statement with balances, PNG)
  6. `sample_blurry_review` (`Receipt`, `expected_needs_review=True`, heavily blurred `ksize=21`, PNG)
- **Functions:** `list_demo_samples() -> list[DemoSampleEntry]` (cached), `get_demo_sample(sample_id: str) -> DemoSampleEntry` (raises `404 DEMO_SAMPLE_NOT_FOUND` if missing).

### Task `S5-T3`: Demo Sandbox Routes & Hardening (`src/app/api/routes_demo.py` + updates)
- **`GET /api/demo/samples`:** Lists all 6 synthetic samples (metadata + `preview_thumbnail_b64`). Blocked with `403 DEMO_MODE_DISABLED` in `local_offline`.
- **`GET /api/demo/samples/{sample_id}/image`:** Streams raw sample image bytes.
- **`POST /api/demo/classify/{sample_id}?debug=false`:** Optional `pipeline_override` form field; decodes sample via `decode_image_with_metadata()`, runs 3-stage `orchestrator.run()`, stores bytes in `doc_store` for immediate demo export, returns `ClassifyResponse`.
- **`POST /api/demo/classify-all?debug=false`:** Optional `pipeline_override` form field; runs all 6 samples through the pipeline, stores bytes in `doc_store`, returns `BatchClassifyResponse`.
- **Upload & Batch Safety Guards (`routes_classify.py`):**
  - `POST /api/classify`: rejects files exceeding `runtime_policy.max_upload_bytes` with HTTP `413 FILE_TOO_LARGE`.
  - `POST /api/classify/batch`: rejects batch counts exceeding `runtime_policy.max_batch_files` with HTTP `400 BATCH_TOO_LARGE`, and isolates per-file oversized uploads as `FILE_TOO_LARGE` entries in `errors[]`.
- **Tag Persistence Guard (`routes_tags.py`):** Only writes `tags.yaml` to disk when `runtime_policy.persist_tag_changes` is `True`.
- **Health Capability Exposure (`routes_health.py`, `schemas.py`):** Adds `demo_samples_enabled`, `persist_tag_changes`, `max_upload_mb`, and `max_batch_files` to `HealthResponse`.

### Task `S5-T4`: Dual-Mode Server Launcher (`src/scripts/run_server.py`) & E2E Tests
- CLI flags: `--mode {local_offline,demo_sandbox}`, `--host`, `--port`, `--reload`.
- Enforces `validate_bind_host(host, mode)` before starting `uvicorn`, preventing accidental `0.0.0.0` exposure in `local_offline`.

---

## 4. Pre-Coding Recheck Checklist

- [x] **Zero Coupling to `src/tests/`:** `demo_samples.py` generates all 6 synthetic images using Pillow/OpenCV/NumPy directly inside `src/app/core/`, so production/demo deployments never import `tests.*`.
- [x] **Backwards Compatibility with Steps 1–4:** `create_app()` defaults to `local_offline` (`15 MB` / `50` files / `persist_tag_changes=True` / `offline_verified=True`), keeping all 48 existing tests passing unchanged.
- [x] **Real AI Verification on Demo Samples:** `sample_mykad_tilted` and `sample_blurry_review` are generated cleanly enough for the full 9-step OpenCV + `hybrid_ensemble` + Stage 3 pipeline to classify `sample_mykad_tilted` as `IC_MyKad` and flag `sample_blurry_review` with `needs_review=True` (`severe_blur`).
