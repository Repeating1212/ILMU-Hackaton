# Step 5 Implementation Report

> **Audience:** Human readers only. Agents are instructed via `AGENTS.md` not to read `reports/`.

---

## Introduction — What Needs to Be Done

The goal of **Step 5** is to implement **Dual-Mode Execution (`local_offline` vs `demo_sandbox`)**, privacy/security hardening, and a **100% synthetic zero-PII demo catalog** (`S5-T1` → `S5-T4`) so the same backend serves both real HR users privately offline and hackathon judges safely on a hosted live link. Specifically, Step 5 needs to:

1. **Plan & Recheck Design First (`Implementation_Doc/Step5_Dual_Mode_And_Demo_Sandbox_Guide.md`):** Document runtime policy rules, loopback host guards, upload/batch limits, synthetic demo catalog design, and backwards compatibility before coding.
2. **`S5-T1` — Runtime Mode Policy (`src/app/core/runtime_mode.py`):** Resolve `APP_MODE` safely (defaulting to `local_offline`), enforce `HF_HUB_OFFLINE=1` / `TRANSFORMERS_OFFLINE=1`, set per-mode upload/batch limits, and reject non-loopback bind hosts in `local_offline` mode.
3. **`S5-T2` — Self-Contained Synthetic Demo Catalog (`src/app/core/demo_samples.py`):** Generate 6 realistic, 100% synthetic zero-PII HR documents (`sample_mykad_tilted`, `sample_passport_rotated`, `sample_receipt_clean`, `sample_mc_clean`, `sample_bank_statement`, `sample_blurry_review`) with preview thumbnails directly inside `src/app/core/` (zero coupling to `src/tests/`).
4. **`S5-T3` — Demo Sandbox Endpoints & Hardening (`src/app/api/routes_demo.py` + updates):** Expose `/api/demo/samples`, `/api/demo/samples/{sample_id}/image`, `/api/demo/classify/{sample_id}`, and `/api/demo/classify-all` strictly in `demo_sandbox` (returning HTTP `403 DEMO_MODE_DISABLED` in `local_offline`), enforce `FILE_TOO_LARGE` / `BATCH_TOO_LARGE`, expose policy capabilities in `/api/health`, and keep `demo_sandbox` tag edits ephemeral in RAM.
5. **`S5-T4` — Dual-Mode Server Launcher (`src/scripts/run_server.py`) & E2E Tests:** Add a mode-aware CLI launcher enforcing loopback binding in `local_offline`, and verify both modes end-to-end via automated `pytest` suites.

---

## Status Summary

| Task | Scope | Status |
|---|---|---|
| Step 5 Planning Doc | `Implementation_Doc/Step5_Dual_Mode_And_Demo_Sandbox_Guide.md` written & rechecked | Completed |
| `S5-T1` | `runtime_mode.py` (`RuntimePolicy`, offline flags, bind guard) + `test_runtime_mode.py` | Completed |
| `S5-T2` | `demo_samples.py` (6 synthetic zero-PII HR samples) + `test_demo_samples.py` | Completed |
| `S5-T3` | `routes_demo.py`, `routes_health.py`, `routes_classify.py`, `routes_tags.py`, `schemas.py`, `main.py` | Completed |
| `S5-T4` | `scripts/run_server.py` + `test_api_dual_mode.py` (offline guard + 2-click judge workflow) | Completed |

---

## Implementation Details

### 1. Runtime Mode & Privacy Policy (`S5-T1`)
- **`src/app/core/runtime_mode.py`:** Defines `RuntimePolicy` with distinct defaults:
  - `local_offline` *(default)*: `offline_verified=True`, `demo_samples_enabled=False`, `local_files_only=True`, `persist_tag_changes=True`, `default_bind_host="127.0.0.1"`, `15 MB` upload cap, `50` files/batch.
  - `demo_sandbox`: `offline_verified=False`, `demo_samples_enabled=True`, `persist_tag_changes=False`, `default_bind_host="0.0.0.0"`, `10 MB` upload cap, `15` files/batch.
- Enforces `HF_HUB_OFFLINE=1` & `TRANSFORMERS_OFFLINE=1` via `apply_offline_environment()` and blocks non-loopback hosts in `local_offline` via `validate_bind_host()`.

### 2. Synthetic Zero-PII Demo Catalog (`S5-T2`)
- **`src/app/core/demo_samples.py`:** Programmatically generates 6 cached synthetic documents covering all 5 HR tags plus a blurry review case (`sample_mykad_tilted`, `sample_passport_rotated` with EXIF Orientation 6, `sample_receipt_clean`, `sample_mc_clean`, `sample_bank_statement`, and `sample_blurry_review`) along with 240px JPEG preview thumbnails.

### 3. Demo Endpoints, API Hardening & Server Launcher (`S5-T3` & `S5-T4`)
- **`src/app/api/routes_demo.py`:** Serves `/api/demo/samples`, `/api/demo/samples/{sample_id}/image`, `/api/demo/classify/{sample_id}`, and `/api/demo/classify-all` in `demo_sandbox` mode while returning HTTP `403 DEMO_MODE_DISABLED` in `local_offline` mode.
- **`src/app/api/routes_classify.py`, `routes_tags.py`, `routes_health.py` & `main.py`:** Enforces `413 FILE_TOO_LARGE` and `400 BATCH_TOO_LARGE` limits, keeps tag edits ephemeral in RAM when `persist_tag_changes=False`, and exposes runtime policy capabilities in `GET /api/health`.
- **`src/scripts/run_server.py`:** Mode-aware Uvicorn launcher validating bind hosts before starting the server.

---

## Testing & Verification

1. **Zero-Network Unit & Offline ML Suite (Inside Restricted Sandbox):**
   ```powershell
   .\src\.venv\Scripts\python.exe -m pytest -c src/pytest.ini --ignore=src/tests/test_api_skeleton.py --ignore=src/tests/test_step2_pipeline_e2e.py --ignore=src/tests/test_step3_classifiers_e2e.py --ignore=src/tests/test_api_batch_tags_export.py --ignore=src/tests/test_api_dual_mode.py -v
   ```
   Result: **`40 passed in 42.70s`**

2. **Full Step 1–5 Suite (Outside Sandbox for Windows `TestClient` Loopback Socket):**
   ```powershell
   .\src\.venv\Scripts\python.exe -m pytest -c src/pytest.ini -v
   ```
   Result: **`54 passed in 119.11s`** (zero failures, zero warnings) across all 22 test files, including the 3 new Step 5 test files:

| New Step 5 Test File | Tests | Scope Verified | Result |
|---|---|---|---|
| `src/tests/test_runtime_mode.py` | 2 | Mode defaults/overrides, HF offline env flags, loopback bind guard | Passed |
| `src/tests/test_demo_samples.py` | 2 | 6 synthetic samples decode cleanly (EXIF=6, blur<80, thumbnails), 404 check | Passed |
| `src/tests/test_api_dual_mode.py` | 2 | `local_offline` 403/413/400 guards + `demo_sandbox` 2-click flow & ephemeral tags | Passed |

All 19 existing Step 1–4 test files (`48` tests) also passed with zero regressions.

---

## How to Launch Either Mode

- **Real HR Local Offline Mode (`127.0.0.1:8000`, demo routes disabled):**
  ```powershell
  .\src\.venv\Scripts\python.exe src/scripts/run_server.py --mode local_offline --reload
  ```
- **Public Judge Demo Sandbox Mode (6 synthetic samples enabled at `/api/demo/*`):**
  ```powershell
  .\src\.venv\Scripts\python.exe src/scripts/run_server.py --mode demo_sandbox --port 8000
  ```

---

## Conclusion — What Has Been Done

**Step 5 (`S5-T1` → `S5-T4`) is complete and verified.** The backend now cleanly supports both `local_offline` privacy mode (loopback-enforced, offline env flags, `/api/demo/*` blocked with `403`, persistent `tags.yaml`) and `demo_sandbox` mode (6 programmatic zero-PII synthetic challenge documents, ephemeral RAM tag edits, 2-click classify-all + ZIP export). All **54 tests across 22 test files pass** with zero warnings, and `IMPLEMENTATION.md` is updated. The backend is complete and ready for **Step 6** (Frontend Web UI & final polish).
