# Step 2 Implementation Report

> **Audience:** Human readers only. Agents are instructed via `AGENTS.md` not to read `reports/`.

---

## Introduction — What Needs to Be Done

The goal of **Step 2** is to implement the **9 modular Stage 1 OpenCV/PIL image preprocessors** inside `src/app/preprocessors/` and wire them into the pipeline orchestrator and FastAPI upload flow (`S2-T1` → `S2-T6`). Specifically, Step 2 needs to:

1. **Plan & Recheck Design First (`Implementation_Doc/Step2_OpenCV_Preprocessors_Guide.md`):** Specify every preprocessor plugin, EXIF metadata hook, parameter default, edge-case fallback, and paired test suite before writing code.
2. **`S2-T1` — EXIF Metadata & Orientation (`exif_orient`):** Extract EXIF Orientation (`tag 274`) cleanly on image decode (`decode_image_with_metadata`), pass `initial_metadata` into `PipelineOrchestrator.run()`, and transpose orientations `1..8` losslessly and idempotently.
3. **`S2-T2` — Normalization & Quality Metrics (`resize_normalize`, `quality_check`):** Preserve aspect ratio within `max_side`/`min_side` bounds and compute `blur_score`, `brightness`, `glare_ratio`, and `quality_flags` non-destructively.
4. **`S2-T3` — Geometric Cleanup (`document_crop`, `deskew`):** Automatically locate and perspective-warp uncropped documents while protecting already-framed documents and headers, and straighten tilted captures (`0.5°`–`20.0°`) safely.
5. **`S2-T4` — Enhancement (`denoise`, `illumination_glare_fix`, `clahe_contrast`):** Reduce sensor noise, suppress localized specular glare and uneven illumination, and enhance contrast strictly in CIE LAB `L`-channel so document color cues (`IC_MyKad` blue, `Passport` maroon, `Medical_Certificate` teal, `Receipt` bright paper) remain intact.
6. **`S2-T5` — Multi-View OCR Branch (`ocr_binarize`):** Produce a high-contrast 2D `{0, 255}` binary array in `ctx.views["ocr"]` without mutating `ctx.current_rgb` or `ctx.original_rgb`.
7. **`S2-T6` — Wiring, Config & End-to-End Verification:** Export `register_all_preprocessors()`, enable the 9-step chain in `src/app/config/pipeline.yaml`, and verify all Step 1 + Step 2 unit and FastAPI integration tests pass.

---

## Status Summary

| Task | Scope | Status |
|---|---|---|
| Step 2 Planning Doc | `Implementation_Doc/Step2_OpenCV_Preprocessors_Guide.md` written & rechecked | Completed |
| `S2-T1` | `image_io.py`, `orchestrator.py`, `routes_classify.py`, `orientation.py` + `test_prep_orientation.py` | Completed |
| `S2-T2` | `resize.py`, `quality.py` + `test_prep_resize_quality.py` | Completed |
| `S2-T3` | `crop.py`, `deskew.py` + `test_prep_geometry.py` | Completed |
| `S2-T4` | `denoise.py`, `illumination.py`, `contrast.py` + `test_prep_enhance.py` | Completed |
| `S2-T5` | `ocr_view.py` + `test_prep_ocr_view.py` | Completed |
| `S2-T6` | `preprocessors/__init__.py`, `main.py`, `pipeline.yaml`, `test_step2_pipeline_e2e.py` | Completed |

---

## Implementation Details

### 1. EXIF Metadata Integration (`S2-T1`)
- **`src/app/core/image_io.py`:** Added `decode_image_with_metadata(raw_bytes)` extracting EXIF Orientation (`tag 274`, defaulting safely to `1`), while keeping `decode_image_bytes(raw_bytes)` backwards-compatible.
- **`src/app/core/orchestrator.py` & `src/app/api/routes_classify.py`:** Added optional `initial_metadata` to `PipelineOrchestrator.run()` and passed decoded EXIF metadata from `POST /api/classify`.
- **`src/app/preprocessors/orientation.py` (`exif_orient`):** Implements all 8 EXIF transposes matching `PIL.ImageOps.exif_transpose`, idempotency (`exif_orientation_applied`), dimension metadata updates, and safe no-op on invalid tags.

### 2. Normalization & Quality Inspection (`S2-T2`)
- **`src/app/preprocessors/resize.py` (`resize_normalize`):** Downscales with `cv2.INTER_AREA` when exceeding `max_side=1600`, optionally upscales with `cv2.INTER_CUBIC` below `min_side`, and skips images already in bounds.
- **`src/app/preprocessors/quality.py` (`quality_check`):** Computes Laplacian `blur_score`, `brightness`, `glare_ratio`, and `quality_flags` (`"blurry"`, `"too_dark"`, `"high_glare"`) without mutating pixels.

### 3. Geometric Cleanup (`S2-T3`)
- **`src/app/preprocessors/crop.py` (`document_crop`):** Combines downscaled Canny+morphology and Otsu masks to detect outer document boundaries, orders 4 corners, and applies `cv2.warpPerspective`. Includes a `>= 3` frame-border-touch guard so colored headers on already-framed documents (such as Passport maroon and MC teal headers) are never cropped off.
- **`src/app/preprocessors/deskew.py` (`deskew`):** Estimates tilt via length-weighted median of `HoughLinesP` angles (with `minAreaRect` contour fallback) and rotates within `[0.5°, 20.0°]` using median border padding.

### 4. Color-Safe Noise, Glare & Contrast Enhancement (`S2-T4`)
- **`src/app/preprocessors/denoise.py` (`denoise`):** Supports `bilateral` (default), `median`, and `nlmeans` with safe fallback.
- **`src/app/preprocessors/illumination.py` (`illumination_glare_fix`):** Operates strictly in CIE LAB `L`-channel (`A`/`B` untouched) with a `max_glare_area_ratio=0.45` guard so localized glare hotspots are suppressed while uniformly bright white paper receipts stay bright.
- **`src/app/preprocessors/contrast.py` (`clahe_contrast`):** Applies `cv2.createCLAHE` strictly to the CIE LAB `L`-channel to boost contrast without distorting document colors.

### 5. Multi-View OCR Binarization & Wiring (`S2-T5` & `S2-T6`)
- **`src/app/preprocessors/ocr_view.py` (`ocr_binarize`):** Generates a 2D `(H, W)` `uint8` `{0, 255}` view (`adaptive_gaussian`, `adaptive_mean`, or `otsu`) exclusively in `ctx.views["ocr"]`, leaving `ctx.current_rgb` and `ctx.original_rgb` untouched.
- **`src/app/preprocessors/__init__.py`, `src/app/main.py` & `src/app/config/pipeline.yaml`:** Exposed `register_all_preprocessors()` (registering all 10 preprocessors: `passthrough` + 9 OpenCV steps) and activated the 9-step default OpenCV pipeline in `pipeline.yaml`.

---

## Testing & Verification

1. **Non-`TestClient` Unit Tests (Sandboxed):**
   ```powershell
   .\src\.venv\Scripts\python.exe -m pytest -c src/pytest.ini --ignore=src/tests/test_api_skeleton.py --ignore=src/tests/test_step2_pipeline_e2e.py -v
   ```
   Result: **`21 passed in 2.05s`**

2. **Full Step 1 + Step 2 Suite (Outside Sandbox for Windows `TestClient` Loopback Socket):**
   ```powershell
   .\src\.venv\Scripts\python.exe -m pytest -c src/pytest.ini -v
   ```
   Result: **`27 passed, 1 warning in 3.37s`** across all 11 test files:

| Test File | Tests | Scope Verified | Result |
|---|---|---|---|
| `src/tests/test_fixtures_smoke.py` | 2 | Synthetic HR document generators & helpers (Step 1) | Passed |
| `src/tests/test_interfaces_registry.py` | 2 | `PipelineContext` isolation & registries (Step 1) | Passed |
| `src/tests/test_config_loader.py` | 3 | YAML load/save & 9-step `pipeline.yaml` validation | Passed |
| `src/tests/test_orchestrator.py` | 2 | Step order, overrides & debug thumbnails (Step 1) | Passed |
| `src/tests/test_api_skeleton.py` | 3 | FastAPI `/api/health`, `/components`, `/classify`, errors (Step 1) | Passed |
| `src/tests/test_prep_orientation.py` | 3 | EXIF metadata decode, 1–8 transposes, idempotency | Passed |
| `src/tests/test_prep_resize_quality.py` | 2 | Aspect-ratio resize & non-destructive blur/dark/glare checks | Passed |
| `src/tests/test_prep_geometry.py` | 2 | Tilted doc crop, `+8°`/`-7°` deskew, safe fallbacks | Passed |
| `src/tests/test_prep_enhance.py` | 3 | Denoise methods, LAB glare reduction, CLAHE color preservation | Passed |
| `src/tests/test_prep_ocr_view.py` | 2 | 2D `{0, 255}` `views["ocr"]` & color buffer immutability | Passed |
| `src/tests/test_step2_pipeline_e2e.py` | 3 | Full 9-step pipeline on 4 HR docs, degraded inputs & EXIF API | Passed |

---

## How to Review the Step 2 Pipeline Prototype

1. Start the backend server from the repository root:
   ```powershell
   .\src\.venv\Scripts\python.exe -m uvicorn app.main:app --app-dir src --reload --host 127.0.0.1 --port 8000
   ```
2. Open **`http://127.0.0.1:8000/docs`**:
   - **`GET /api/pipeline/components`** → verify all 10 registered preprocessors (`passthrough` + 9 OpenCV modules) and the active 9-step sequence.
   - **`POST /api/classify?debug=true`** → upload any rotated, tilted, glared, or low-contrast test photo to inspect `metadata` (`exif_oriented`, `blur_score`, `doc_cropped`, `deskew_angle_deg`, `glare_pixels_before`/`after`, `ocr_view_created`) and all 9 preprocessor base64 debug thumbnails (including the binarized `ocr_binarize` view).

---

## Conclusion — What Has Been Done

**Step 2 (`S2-T1` → `S2-T6`) is complete and verified.** All 9 modular Stage 1 OpenCV/PIL preprocessors (`exif_orient`, `resize_normalize`, `quality_check`, `document_crop`, `deskew`, `denoise`, `illumination_glare_fix`, `clahe_contrast`, `ocr_binarize`) are implemented, wired into `src/app/config/pipeline.yaml` and `POST /api/classify`, documented in `IMPLEMENTATION.md`, and verified by **27 passing automated tests** across all 11 test files with zero regressions. The backend is ready for **Step 3** (Stage 2 offline OCR, zero-shot visual, and hybrid ensemble classifiers).
