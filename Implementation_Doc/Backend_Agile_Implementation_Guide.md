# Backend Agile Implementation Guide & Frontend Synergy Plan

> **Project:** 100% Local Offline HR Document Classifier & Modular Image Processing Pipeline  
> **Build Window:** 1 – 7 December 2026 (Submissions due **8 Dec, 12:00 PM**)  
> **Companion Doc:** [Backend_Modular_Pipeline_Plan.md](../Backend_Modular_Pipeline_Plan.md)

---

## 1. Agile Workflow, Rules & Definition of Done (DoD)

To ship reliably in 7 days while keeping the backend cleanly testable and ready for frontend integration from Day 1, every backend feature follows a **vertical thin-slice Agile rule**:

1. **One Function/Module → One Test File:** Never write 5 modules before testing. Implement one function or class (`app/<layer>/<module>.py`), immediately write its dedicated `pytest` suite (`backend/tests/test_<module>.py`), and pass it before starting the next task.
2. **Contract-First Frontend Synergy:** Lock the JSON/TypeScript API schemas in **Sprint 1** so the frontend can integrate against live endpoints (starting with a stubbed classifier on Day 1) without waiting for the ML models on Day 3.
3. **Zero-PII Test Fixtures:** Generate synthetic HR document images (mock MyKad, mock Passport MRZ, mock Receipt, mock MC, rotated/blurry/glare variants) **programmatically in memory** via `tests/conftest.py` using Pillow + NumPy. **Never commit real ICs, passports, or personal receipts to Git.**
4. **Offline Guarantee:** Core unit tests (`pytest -m "not slow"`) must pass with **zero network access** and zero external API calls.

### Definition of Done (Per Task)
- [ ] Module/function implemented with type hints and concise docstrings.
- [ ] Dedicated `pytest` file created with happy-path, edge-case, and fallback assertions.
- [ ] All tests pass locally (`pytest tests/test_<name>.py -v` and `pytest -m "not slow"`).
- [ ] If it exposes or changes an API field, the schema in `app/api/schemas.py` and the TypeScript contract in Section 2 match.
- [ ] Committed cleanly to Git within the **1 – 7 Dec 2026** commit window.

### Core `backend/requirements.txt`

```text
fastapi>=0.115.0
uvicorn[standard]>=0.32.0
pydantic>=2.9.0
pyyaml>=6.0.2
python-multipart>=0.0.12
numpy>=1.26.0
opencv-python-headless>=4.10.0
pillow>=10.4.0
piexif>=1.1.3
rapidocr-onnxruntime>=1.3.24
open-clip-torch>=2.26.1
torch>=2.4.0
pytest>=8.3.0
httpx>=0.27.2
```

---

## 2. Frontend–Backend Synergy Contract (Locked Before Coding)

### 2.1 Dual-Mode Execution & CORS

To satisfy **both** your HR user's privacy requirement and the hackathon's **live link** requirement, the backend reads one environment variable:

| Env Var | Value | Behavior |
|---|---|---|
| `APP_MODE` | `local_offline` *(default)* | Runs strictly on `127.0.0.1`. `offline_verified=true`. Disables `/api/demo/samples`. Forces `local_files_only=True` when loading cached HuggingFace/OpenCLIP weights. |
| `APP_MODE` | `demo_sandbox` | Hosted live demo mode for hackathon judges. Enables `GET /api/demo/samples` with synthetic mock HR docs so judges can test in 1 click. |

- **CORS (`app/main.py`):** Allow `http://localhost:3000`, `http://localhost:5173`, `http://127.0.0.1:3000`, plus `FRONTEND_ORIGIN` env var for the deployed live URL.

---

### 2.2 Locked JSON & TypeScript Contracts

Share these exact interfaces with the frontend (e.g., `frontend/src/types/api.ts`) on Day 1:

```ts
// frontend/src/types/api.ts

export interface HealthResponse {
  status: "ok";
  mode: "local_offline" | "demo_sandbox";
  offline_verified: boolean;
  loaded_classifier: string;
  available_tags_count: number;
}

export interface PredictionItem {
  tag: string;              // e.g. "IC_MyKad"
  display_name: string;     // e.g. "IC / MyKad"
  confidence: number;       // 0.0 - 1.0
  source: string;           // "hybrid_ensemble" | "ocr_rules" | "clip_zeroshot"
  reasons: string[];        // e.g. ["Matched NRIC pattern", "CLIP visual similarity: 0.84"]
}

export interface StepTraceItem {
  step_name: string;        // e.g. "clahe_contrast"
  stage: "preprocessor" | "classifier" | "postprocessor";
  duration_ms: number;
  notes: Record<string, unknown>;
  debug_image_b64?: string | null; // Returned only when ?debug=true
}

export interface ClassifyResponse {
  image_id: string;
  filename: string;
  primary_tag: string;      // Top tag or "Needs Review"
  final_tags: string[];
  needs_review: boolean;
  confidence: number;
  predictions: PredictionItem[];
  metadata: {
    width: number;
    height: number;
    blur_score?: number;
    is_blurry?: boolean;
    brightness?: number;
    ocr_text_preview?: string;
    [key: string]: unknown;
  };
  traces: StepTraceItem[];
}

export interface BatchClassifyResponse {
  total: number;
  succeeded: number;
  failed: number;
  results: Array<
    | { ok: true; data: ClassifyResponse }
    | { ok: false; filename: string; error: ApiErrorEnvelope["error"] }
  >;
}

export interface PipelineComponentsResponse {
  preprocessors: Array<{
    name: string;
    enabled: boolean;
    params: Record<string, unknown>;
  }>;
  available_preprocessors: string[];
  classifier: {
    name: string;
    params: Record<string, unknown>;
  };
  available_classifiers: string[];
  postprocessors: Array<{
    name: string;
    enabled: boolean;
    params: Record<string, unknown>;
  }>;
}

export interface TagConfigSchema {
  id: string;               // e.g. "IC_MyKad"
  display_name: string;
  visual_prompts: string[];
  keywords: string[];
  regex_patterns: string[];
}

export interface ApiErrorEnvelope {
  error: {
    code: string;           // e.g. "INVALID_IMAGE" | "UNKNOWN_PREPROCESSOR" | "EXPORT_FAILED"
    message: string;
    details?: unknown;
  };
}
```

#### Endpoint Summary
- `GET /api/health` → `HealthResponse` (drives the UI's `🔒 Local Offline Mode` badge).
- `POST /api/classify?debug=false` (multipart `file` + optional JSON string `pipeline_override`) → `ClassifyResponse`.
- `POST /api/classify/batch?debug=false` (multipart `files[]` + optional `pipeline_override`) → `BatchClassifyResponse`.
- `GET /api/pipeline/components` → `PipelineComponentsResponse` (lets the frontend auto-render OpenCV pipeline toggles).
- `GET /api/tags`, `POST /api/tags`, `DELETE /api/tags/{tag_id}` → Manage `tags.yaml` dynamically from UI.
- `POST /api/export` → Accepts files + **HR's final/corrected tags** (`overrides: Record<filename, tag>`), returns a downloadable `.zip` (`zip_folders`, `exif_zip`, or `csv` summary).
- `GET /api/demo/samples` → Only enabled when `APP_MODE=demo_sandbox`.

---

### 2.3 Frontend Integration Unlock Matrix (Parallel Work)

| After Sprint | Backend Ready | Frontend Work Unlocked Immediately |
|---|---|---|
| **Sprint 1 (Day 1)** | Health, Pipeline list, Stubbed `/api/classify` | App shell, `🔒 Local Offline Mode` badge, upload dropzone, API client & TypeScript wiring |
| **Sprint 2 (Day 2)** | All OpenCV Preprocessors + `?debug=true` snapshots | **Pipeline Inspector** drawer (before/after image slider, blur warning badge, step timing chart) |
| **Sprint 3 (Day 3)** | Real Offline Classifiers (OCR + CLIP + Hybrid) | Live confidence bars, OCR snippet preview, classification `reasons[]` pills |
| **Sprint 4 (Day 4)** | Confidence Gate, Batch API, Dynamic Tags, `pipeline_override` | Multi-file batch table, live OpenCV toggle switches, custom tag creator modal |
| **Sprint 5 (Day 5)** | Export (ZIP/CSV/EXIF), Privacy cleanup, Demo samples | 1-click manual tag override + Export ZIP/CSV buttons + live sandbox "Load Sample Docs" button |
| **Sprint 6 (Day 6)** | Benchmark metrics, E2E verified, Launcher + Dockerfile | Final polish, HR user test session, 2-min demo video |

---

## 3. Agile Sprint Backlog (Function-by-Function + Test Files)

### Sprint 1 (Day 1 — 1 Dec): Core Interfaces, Config, Orchestrator & Skeleton API

> **Sprint Goal:** Stand up the testable pipeline engine and locked API skeleton so frontend integration can begin on Day 1.

| Task ID | Target File(s) | Functions / Classes to Implement | Dedicated Test File & Key Assertions |
|---|---|---|---|
| **S1-T1** | `backend/pytest.ini`<br>`backend/tests/conftest.py` | Create synthetic HR image generators (`make_mykad_img()`, `make_passport_img()`, `make_receipt_img()`, `make_mc_img()`, `make_rotated_img()`, `make_blurry_img()`, `make_glare_img()`, `make_tilted_doc_img()`) returning RGB NumPy arrays / PNG bytes. | `tests/test_fixtures_smoke.py`<br>Verify every fixture returns valid `(H, W, 3) uint8` RGB arrays and decodable bytes without external files. |
| **S1-T2** | `app/core/interfaces.py` | Implement `Prediction`, `StepTrace`, `PipelineContext` (`original_rgb`, `current_rgb`, `views`, `metadata`, `predictions`, `final_tags`, `needs_review`, `traces`, `debug`), `BasePreprocessor`, `BaseClassifier`, `BasePostprocessor`, plus `PREPROCESSOR_REGISTRY`, `CLASSIFIER_REGISTRY`, `POSTPROCESSOR_REGISTRY` and `@register_*` decorators. | `tests/test_interfaces_registry.py`<br>Verify decorator registration, duplicate-name guard/error, and clean isolation of `original_rgb` vs. `current_rgb`. |
| **S1-T3** | `app/core/config_loader.py`<br>`app/config/pipeline.yaml`<br>`app/config/tags.yaml` | Implement Pydantic config models (`PipelineConfig`, `TagsFileConfig`) and `load_pipeline_config()`, `load_tags_config()`, `save_tags_config()`. | `tests/test_config_loader.py`<br>Verify valid YAML loads cleanly, invalid step names or missing required fields raise clear `ValidationError`, and `save_tags_config()` round-trips safely. |
| **S1-T4** | `app/core/orchestrator.py` | Implement `PipelineOrchestrator.run(filename, image_rgb, debug=False, pipeline_override=None)` + helper `encode_debug_thumbnail(rgb_or_gray)` (`max_side=480` base64 JPEG). Ensure step ordering, timing (`duration_ms`), and `debug=False` omitting base64 strings. | `tests/test_orchestrator.py`<br>Use mock/dummy preprocessors & classifiers to verify execution order, `traces[]` timing, `debug=True` snapshot generation, `pipeline_override` toggling, and exception wrapping. |
| **S1-T5** | `app/main.py`<br>`app/api/schemas.py`<br>`app/api/routes_health.py`<br>`app/api/routes_pipeline.py`<br>`app/api/routes_classify.py` | Wire FastAPI app, CORS, standard `ApiErrorEnvelope` exception handlers, `GET /api/health`, `GET /api/pipeline/components`, and initial `POST /api/classify` (using a `DummyEchoClassifier` if real models aren't loaded yet). | `tests/test_api_skeleton.py`<br>Use FastAPI `TestClient` to verify status `200`, JSON keys matching Section 2.2 TypeScript contract, and `400 INVALID_IMAGE` error envelope on corrupt bytes. |

---

### Sprint 2 (Day 2 — 2 Dec): Modular Image Preprocessors (One by One)

> **Sprint Goal:** Implement every OpenCV/PIL image processing step as an independent, safely-degrading plugin with visual & numeric unit tests.

| Task ID | Target File(s) | Functions / Classes to Implement | Dedicated Test File & Key Assertions |
|---|---|---|---|
| **S2-T1** | `app/core/image_io.py`<br>`app/preprocessors/orient.py` | `decode_image_bytes(raw_bytes) -> np.ndarray` (RGB) and `@register_preprocessor("exif_orient") ExifOrientPreprocessor.process(ctx)` using `ImageOps.exif_transpose`. | `tests/test_prep_orient.py`<br>Feed a JPEG with EXIF Orientation tag `6` (`90°` CW) and assert width/height swap correctly into upright orientation; reject non-image bytes cleanly. |
| **S2-T2** | `app/preprocessors/resize.py` | `@register_preprocessor("resize_normalize") ResizeNormalizePreprocessor` (`max_dim: 1600`, `INTER_AREA` downscale only—never upscale small docs). | `tests/test_prep_resize.py`<br>Assert a `3200x2400` image resizes to `1600x1200` preserving aspect ratio, while an `800x600` image stays `800x600`. |
| **S2-T3** | `app/preprocessors/quality.py` | `@register_preprocessor("quality_check") QualityCheckPreprocessor` computing Laplacian variance (`blur_score`) and mean luminance (`brightness`), setting `ctx.metadata["is_blurry"]` and `ctx.metadata["is_dark"]`. | `tests/test_prep_quality.py`<br>Assert crisp synthetic text doc passes (`is_blurry=False`) while Gaussian-blurred fixture flags `is_blurry=True` with lower `blur_score`. |
| **S2-T4** | `app/preprocessors/document_crop.py` | `@register_preprocessor("document_crop") DocumentCropPreprocessor` (Canny edges → largest 4-point contour → `order_points` → `getPerspectiveTransform` warp, plus safe area/aspect fallback). | `tests/test_prep_document_crop.py`<br>Assert a card placed on a noisy desk background crops cleanly to card bounds; assert blank/cluttered image without a quad falls back gracefully (`ctx.current_rgb` unchanged, `notes["skipped"]` recorded). |
| **S2-T5** | `app/preprocessors/deskew.py` | `@register_preprocessor("deskew") DeskewPreprocessor` estimating text/edge tilt angle and applying `cv2.warpAffine` within `max_angle_deg` bounds. | `tests/test_prep_deskew.py`<br>Rotate a synthetic receipt by `+8°`, run `deskew`, and verify `abs(detected_angle)` decreases toward `0°` and output shape stays valid. |
| **S2-T6** | `app/preprocessors/denoise.py`<br>`app/preprocessors/glare.py` | `@register_preprocessor("denoise") DenoisePreprocessor` (`cv2.bilateralFilter`) and `@register_preprocessor("illumination_glare_fix") GlareFixPreprocessor` (morphological illumination normalization / HSV V-channel suppression). | `tests/test_prep_denoise_glare.py`<br>Assert noisy image variance drops while edge sharpness remains; assert synthetic bright hotspot on MyKad reduces peak glare contrast without crashing on uniform images. |
| **S2-T7** | `app/preprocessors/clahe.py`<br>`app/preprocessors/ocr_binarize.py` | `@register_preprocessor("clahe_contrast") ClaheContrastPreprocessor` (LAB L-channel only) and `@register_preprocessor("ocr_binarize") OcrBinarizePreprocessor` (grayscale + adaptive Gaussian threshold writing **only** to `ctx.views["ocr"]`). | `tests/test_prep_clahe_ocr.py`<br>Assert `clahe_contrast` increases local contrast on washed-out image while preserving RGB shape; assert `ocr_binarize` creates 2D binary `ctx.views["ocr"]` **without mutating** color `ctx.current_rgb`. |

---

### Sprint 3 (Day 3 — 3 Dec): Offline Local Classifiers

> **Sprint Goal:** Replace the dummy classifier with real 100% local offline OCR + Vision + Hybrid Ensemble engines.

| Task ID | Target File(s) | Functions / Classes to Implement | Dedicated Test File & Key Assertions |
|---|---|---|---|
| **S3-T1** | `app/classifiers/ocr_rules.py` | `@register_classifier("ocr_rules") OcrKeywordClassifier`: runs `RapidOCR` on `ctx.views.get("ocr", ctx.current_rgb)`, stores `ctx.metadata["ocr_text"]` & `ocr_text_preview`, scores keywords + compiled Malaysian regexes (`\d{6}-\d{2}-\d{4}`, `P<[A-Z]{3}`, `RM\s?\d+\.\d{2}`), and outputs `reasons[]`. | `tests/test_clf_ocr_rules.py`<br>Verify synthetic MyKad image scores `IC_MyKad` highest with NRIC regex reason; synthetic Passport MRZ scores `Passport`; synthetic Receipt scores `Receipt`; empty blank image returns low-confidence scores cleanly without throwing. |
| **S3-T2** | `app/classifiers/clip_zeroshot.py` | `@register_classifier("clip_zeroshot") ClipZeroShotClassifier`: loads cached OpenCLIP/SigLIP model (`local_files_only` in `local_offline` mode), pre-computes & caches text prompt embeddings per tag from `tags.yaml`, computes normalized softmax similarity over `ctx.current_rgb`. | `tests/test_clf_clip_zeroshot.py`<br>Fast unit test (mocked/tiny embedding check for prompt normalization & cache invalidation when `tags.yaml` changes) + `@pytest.mark.slow` integration test verifying local model inference works with zero network. |
| **S3-T3** | `app/classifiers/hybrid_ensemble.py` | `@register_classifier("hybrid_ensemble") HybridEnsembleClassifier`: combines `clip_zeroshot` and `ocr_rules` (`visual_weight * v + ocr_weight * o`), applies deterministic `rule_boost` on exact regex hits (MRZ / NRIC), and merges human-readable `reasons[]`. | `tests/test_clf_hybrid_ensemble.py`<br>Verify fusion math, deterministic regex tie-breaking (e.g., when CLIP is unsure between Receipt & MC, OCR keyword `"CUTI SAKIT"` wins), and sorted `Prediction[]` output. |
| **S3-T4** *(Optional)* | `app/classifiers/local_vlm.py` | `@register_classifier("local_vlm") OllamaVlmClassifier`: optional adapter querying `http://127.0.0.1:11434` only when confidence `< threshold`, with instant graceful fallback if Ollama is not running. | `tests/test_clf_local_vlm.py`<br>Mock local HTTP response + connection-refused test confirming graceful degradation without crashing the pipeline. |

---

### Sprint 4 (Day 4 — 4 Dec): Post-Processors, Batch Processing & Dynamic Tags

> **Sprint Goal:** Add confidence safety nets, multi-file batch classification, dynamic tag management, and live UI pipeline overrides.

| Task ID | Target File(s) | Functions / Classes to Implement | Dedicated Test File & Key Assertions |
|---|---|---|---|
| **S4-T1** | `app/postprocessors/confidence_gate.py`<br>`app/postprocessors/tag_selector.py` | `@register_postprocessor("confidence_gate")` (`needs_review = True` if top score `< min_confidence` or `is_blurry` with marginal confidence) and `@register_postprocessor("tag_selector")` (sets `primary_tag` and `final_tags`, supporting single or multi-label). | `tests/test_postprocessors.py`<br>Assert high-confidence prediction passes cleanly; low-confidence (`0.42`) sets `needs_review=True` and `primary_tag="Needs Review"`; multi-label returns top-k tags above threshold. |
| **S4-T2** | `app/api/routes_classify.py` | Implement `POST /api/classify/batch` accepting `files: list[UploadFile]`, validating image size/count limits, running `PipelineOrchestrator` safely per file so **one corrupt file never aborts the whole batch**. | `tests/test_api_batch.py`<br>Upload 3 valid synthetic HR docs + 1 corrupt `.txt` masquerading as `.jpg`; assert HTTP `200`, `succeeded=3`, `failed=1`, and per-item `ok: true/false` structure. |
| **S4-T3** | `app/api/routes_tags.py`<br>`app/core/orchestrator.py` | Implement `GET /api/tags`, `POST /api/tags`, `DELETE /api/tags/{tag_id}` (persisting to `tags.yaml` + triggering classifier prompt cache refresh), plus validation of `pipeline_override` in `/api/classify`. | `tests/test_api_tags_pipeline.py`<br>Add a custom `"Offer_Letter"` tag via API, assert `GET /api/tags` returns it and classifier recognizes it; assert unknown preprocessor in `pipeline_override` returns `400 UNKNOWN_PREPROCESSOR`. |

---

### Sprint 5 (Day 5 — 5 Dec): HR Export Synergy, Privacy Cleanup & Demo Mode

> **Sprint Goal:** Complete the real-world HR workflow (manual overrides → sorted folder/CSV/EXIF export) and prepare the sandboxed live demo endpoint.

| Task ID | Target File(s) | Functions / Classes to Implement | Dedicated Test File & Key Assertions |
|---|---|---|---|
| **S5-T1** | `app/postprocessors/exporter.py` | Implement `build_zip_folders(items)` (`IC_MyKad/IC_001.jpg`, etc., respecting HR's UI manual overrides), `build_csv_report(items)`, and `embed_exif_tags(image_bytes, tag)` via `piexif`. | `tests/test_exporter.py`<br>Verify ZIP contains expected subfolders (`IC_MyKad/`, `Receipt/`, `Needs_Review/`), manual tag overrides supersede model prediction, CSV rows match counts, and EXIF UserComment/ImageDescription parses back accurately. |
| **S5-T2** | `app/api/routes_export.py` | Implement `POST /api/export` accepting uploaded images + metadata/overrides JSON (`export_format: zip_folders | csv | exif_zip`), streaming response, and `finally:` zero-retention cleanup of any temp buffers. | `tests/test_api_export.py`<br>Call `POST /api/export` with synthetic batch + manual override; inspect returned `.zip` stream in memory; verify zero leftover temp files on disk. |
| **S5-T3** | `app/api/routes_demo.py`<br>`backend/demo_samples/` | Implement `GET /api/demo/samples` & `GET /api/demo/samples/{name}` serving pre-generated **100% synthetic** mock Malaysian HR docs—strictly gated to `APP_MODE=demo_sandbox` (returns `404` in `local_offline` mode). | `tests/test_api_demo_samples.py`<br>Assert `APP_MODE=local_offline` returns `404`; `APP_MODE=demo_sandbox` returns valid sample metadata and image bytes. |

---

### Sprint 6 (Day 6 — 6 Dec): Benchmarking, Full E2E Test & Dual Packaging

> **Sprint Goal:** Quantify how much your modular image processing improves accuracy, verify the full end-to-end flow, and package both Local Offline & Live Demo builds.

| Task ID | Target File(s) | Functions / Classes to Implement | Dedicated Test File & Key Assertions |
|---|---|---|---|
| **S6-T1** | `backend/scripts/evaluate.py` | Implement CLI benchmark script running multiple `pipeline.yaml` presets (`raw_clip`, `raw_ocr`, `full_modular_hybrid`) on a local synthetic/anonymized folder and outputting Accuracy, Per-Tag F1 / Confusion Matrix, and Avg `ms/image`. | `tests/test_evaluate_script.py`<br>Run evaluator against a temporary directory of synthetic fixtures and assert JSON/markdown report metrics (`accuracy`, `confusion_matrix`, `avg_ms`) compute cleanly. |
| **S6-T2** | `tests/test_e2e_workflow.py` | Full end-to-end backend test simulating the exact frontend user journey: `/health` → `/pipeline/components` → `/classify?debug=true` → `/classify/batch` → manual override → `/export`. | `tests/test_e2e_workflow.py`<br>Verify every step succeeds cohesively against the real FastAPI app with zero mocks on the pipeline path. |
| **S6-T3** | `start_local.bat` / `start_local.sh`<br>`backend/Dockerfile` | One-click local offline launcher (starts backend in `APP_MODE=local_offline` + opens local UI) and `Dockerfile` (pre-bakes OpenCLIP + RapidOCR weights inside image for `demo_sandbox` live link). | Manual Offline Verification:<br>Turn off Wi-Fi, run `start_local.bat`, upload batch of test images, verify `GET /api/health` shows `offline_verified=true` and classification + ZIP export succeed in `< 2s/image`. |

*(Day 7 — **7 Dec**: Real HR user test session on local offline build, capture screenshot/quote/photo proof of usage, record 2-minute demo video, final Git commit check before **8 Dec, 12:00 PM**.)*

---

## 4. Test Commands, Pytest Markers & Git Commit Conventions

### Running Tests During Development

```bash
# 1. Run just the single task test you just wrote (fast feedback loop)
pytest tests/test_prep_document_crop.py -v

# 2. Run all fast unit tests (excludes heavy local model downloads/inference)
pytest -m "not slow" -v

# 3. Run the complete backend suite including local CLIP/OCR integration tests
pytest -v
```

### `backend/pytest.ini`

```ini
[pytest]
testpaths = tests
markers =
    slow: tests that load full OpenCLIP/RapidOCR weights into memory
```

### Clean Agile Git Commits (1 – 7 Dec 2026 Only)

Keep commits granular per task so judges reviewing your GitHub repo can clearly see steady, real engineering progress during Build Week:

```text
feat(core): add PipelineContext and plugin registries (S1-T2)
feat(prep): implement exif_orient preprocessor with rotation tests (S2-T1)
feat(prep): add document_crop 4-pt perspective warp and fallback (S2-T4)
feat(clf): implement offline OcrKeywordClassifier with Malaysian regexes (S3-T1)
feat(api): add batch classify and ZIP/CSV export endpoints (S4-T2, S5-T2)
```
