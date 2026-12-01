# Step 2 Implementation & Testing Guide (Stage 1: Modular OpenCV Preprocessors)

> **Scope:** Design, implement, and verify the 9 modular Stage 1 OpenCV/PIL image preprocessors (`S2-T1` → `S2-T6`) and EXIF-aware pipeline integration inside `src/`, maintaining strict multi-view isolation and safe fallbacks.
> **Prerequisites:** Step 1 (`S1-T1` → `S1-T5`) completed and verified (`12 passed` in `src/tests/`).

---

## 1. Step 2 Goals & Architecture Invariants

By the end of Step 2, Stage 1 of the 3-stage pipeline will normalize messy mobile/WhatsApp document captures before classification while preserving all Step 1 invariants:

1. **Multi-View `PipelineContext` Invariant:**
   - `ctx.original_rgb`: Immutable `(H, W, 3)` `uint8` RGB array decoded from input bytes (never modified by any preprocessor).
   - `ctx.current_rgb`: Cleaned, upright, cropped, deskewed, glare-reduced **color** `(H, W, 3)` `uint8` RGB array consumed by visual classifiers (preserving color cues such as blue MyKad, maroon Passport header, teal/green Medical Certificate header, and bright neutral paper Receipt).
   - `ctx.views["ocr"]`: 2D `(H, W)` `uint8` binary `{0, 255}` high-contrast view created by `ocr_binarize` without mutating `ctx.current_rgb`.
2. **Modular Plugin Registration (`@register_preprocessor`):**
   - Keep `passthrough` (`src/app/preprocessors/noop.py`) registered for debugging and `pipeline_override` testing.
   - Add 9 OpenCV/PIL preprocessors registered under Stage 1:
     `exif_orient`, `resize_normalize`, `quality_check`, `document_crop`, `deskew`, `denoise`, `illumination_glare_fix`, `clahe_contrast`, `ocr_binarize`.
3. **Safe Fallbacks (Zero Crashes):**
   - Blank, uniform, tiny (`< 32px`), noisy, un-croppable, already tightly-framed, or missing/invalid-EXIF images must never raise unhandled exceptions; each step degrades gracefully and records structured notes in `ctx.metadata`.
4. **Compatibility with Step 1 & `StubClassifier`:**
   - `GET /api/health`, `GET /api/pipeline/components`, and `POST /api/classify` keep their locked schemas and error envelopes.
   - Default `quality_check` uses `flag_needs_review=False` so quality metrics are recorded without overriding Stage 3's review gating policy (and keeping Step 1 `test_api_skeleton.py` expectations green).

---

## 2. Target File Layout for Step 2

```text
src/
├── app/
│   ├── main.py                         # Updated: calls register_all_preprocessors()
│   ├── api/
│   │   └── routes_classify.py          # Updated: passes initial_metadata from EXIF decode
│   ├── core/
│   │   ├── image_io.py                 # Updated: adds decode_image_with_metadata()
│   │   └── orchestrator.py             # Updated: adds optional initial_metadata to run()
│   ├── preprocessors/
│   │   ├── __init__.py                 # Updated: imports all 10 preprocessors + register_all_preprocessors()
│   │   ├── noop.py                     # Existing: passthrough
│   │   ├── orientation.py              # S2-T1: exif_orient
│   │   ├── resize.py                   # S2-T2: resize_normalize
│   │   ├── quality.py                  # S2-T2: quality_check
│   │   ├── crop.py                     # S2-T3: document_crop
│   │   ├── deskew.py                   # S2-T3: deskew
│   │   ├── denoise.py                  # S2-T4: denoise
│   │   ├── illumination.py             # S2-T4: illumination_glare_fix
│   │   ├── contrast.py                 # S2-T4: clahe_contrast
│   │   └── ocr_view.py                 # S2-T5: ocr_binarize
│   └── config/
│       └── pipeline.yaml               # S2-T6: default 9-step OpenCV preprocessor chain
└── tests/
    ├── test_config_loader.py           # Updated: imports app.preprocessors & verifies 9-step pipeline.yaml
    ├── test_orchestrator.py            # Updated: imports app.preprocessors for default pipeline.yaml
    ├── test_prep_orientation.py        # S2-T1 tests
    ├── test_prep_resize_quality.py     # S2-T2 tests
    ├── test_prep_geometry.py           # S2-T3 tests
    ├── test_prep_enhance.py            # S2-T4 tests
    ├── test_prep_ocr_view.py           # S2-T5 tests
    └── test_step2_pipeline_e2e.py      # S2-T6 full 9-step + FastAPI E2E tests
```

---

## 3. Core Integration Contracts

### 3.1 `src/app/core/image_io.py`
- Add `decode_image_with_metadata(raw_bytes: bytes) -> tuple[np.ndarray, dict[str, Any]]`:
  - Validates non-empty `raw_bytes` and opens via `Pillow` (`img.load()`).
  - Reads EXIF tag `274` (Orientation) via `img.getexif().get(274, 1)`; coerces valid integer in `1..8`, defaulting to `1` on missing/non-integer/out-of-range EXIF values.
  - Does **not** auto-transpose inside `image_io.py` so `exif_orient` remains an inspectable, toggleable Stage 1 step in `traces[]` (`?debug=true`).
  - Converts to `"RGB"`, validates `(H, W, 3)` `uint8`, returns `(np.ascontiguousarray(arr), {"exif_orientation": orientation})`.
- Keep `decode_image_bytes(raw_bytes: bytes) -> np.ndarray` returning `decode_image_with_metadata(raw_bytes)[0]` for backwards compatibility.

### 3.2 `src/app/core/orchestrator.py`
- Update `PipelineOrchestrator.run(...)` signature to:
  ```python
  def run(
      self,
      filename: str,
      image_rgb: np.ndarray,
      debug: bool = False,
      pipeline_override: dict[str, Any] | None = None,
      initial_metadata: dict[str, Any] | None = None,
  ) -> PipelineContext:
  ```
- Initialize `metadata = {**(initial_metadata or {}), "width": width, "height": height}` so `exif_orientation` is available to `exif_orient` while keeping `width` and `height` authoritative.

### 3.3 `src/app/api/routes_classify.py`
- Replace `image_rgb = decode_image_bytes(raw_bytes)` with:
  ```python
  image_rgb, init_meta = decode_image_with_metadata(raw_bytes)
  ```
- Pass `initial_metadata=init_meta` to `request.app.state.orchestrator.run(...)`.

---

## 4. Task-by-Task Module & Test Specifications (`S2-T1` → `S2-T6`)

### Task `S2-T1`: EXIF Orientation (`src/app/preprocessors/orientation.py`)
- **Plugin Name:** `"exif_orient"` (`ExifOrientPreprocessor(BasePreprocessor)`)
- **Params:** None required (`**params` accepted).
- **Behavior:**
  - Checks `ctx.metadata.get("exif_orientation_applied")`: if `True`, skips re-rotation (idempotent) and returns `ctx`.
  - Reads `orientation = ctx.metadata.get("exif_orientation", 1)`.
  - Applies exact transpose matching `PIL.ImageOps.exif_transpose` for orientations `1..8`:
    - `1`: unchanged (`exif_oriented = False`)
    - `2`: `np.fliplr(img)`
    - `3`: `np.rot90(img, 2)`
    - `4`: `np.flipud(img)`
    - `5`: `np.transpose(img, (1, 0, 2))`
    - `6`: `np.rot90(img, 3)` (90° CW)
    - `7`: `np.rot90(np.fliplr(img), 3)` (transverse)
    - `8`: `np.rot90(img, 1)` (90° CCW)
  - Stores `np.ascontiguousarray(result)`, sets `ctx.metadata["exif_oriented"]` (`True` for `2..8`, `False` otherwise), `ctx.metadata["exif_orientation_applied"] = True`, and updates `ctx.metadata["width"]` / `ctx.metadata["height"]`.
  - Invalid/unknown values (e.g., `0`, `99`, `None`, `"bad"`) safely no-op (`exif_oriented = False`).
- **Paired Tests (`src/tests/test_prep_orientation.py`):**
  1. `decode_image_with_metadata` extracts EXIF tag `274` (`6`, `3`, `8`) from JPEG bytes and defaults to `1` on PNG bytes.
  2. All EXIF orientations `1..8` produce pixel-identical arrays to `PIL.ImageOps.exif_transpose` and update `width`/`height` properly.
  3. Idempotency (running twice does not rotate again), `original_rgb` stays untouched, and invalid EXIF orientation values degrade safely without errors.

---

### Task `S2-T2`: Resize Normalization & Quality Check

#### 4.2.1 `src/app/preprocessors/resize.py`
- **Plugin Name:** `"resize_normalize"` (`ResizeNormalizePreprocessor(BasePreprocessor)`)
- **Params:** `max_side: int = 1600`, `min_side: int = 0`
- **Behavior:**
  - Computes `longest = max(h, w)` and `shortest = min(h, w)`.
  - If `max_side > 0 and longest > max_side`: downscales preserving aspect ratio with `cv2.INTER_AREA`.
  - Else if `min_side > 0 and shortest < min_side`: upscales preserving aspect ratio with `cv2.INTER_CUBIC`.
  - Else: no resize (`resized = False`, `resize_scale = 1.0`).
  - Stores `np.ascontiguousarray(..., dtype=np.uint8)` in `ctx.current_rgb`; updates `width`, `height`, `resized`, `resize_scale`.
  - Guards against empty/zero-dim images safely.

#### 4.2.2 `src/app/preprocessors/quality.py`
- **Plugin Name:** `"quality_check"` (`QualityCheckPreprocessor(BasePreprocessor)`)
- **Params:**
  - `blur_threshold: float = 80.0`
  - `dark_threshold: float = 55.0`
  - `glare_pixel_threshold: int = 245`
  - `glare_ratio_threshold: float = 0.08`
  - `flag_needs_review: bool = False` *(default `False`; Stage 3 owns final `needs_review` policy)*
- **Behavior:**
  - Does **not** modify `ctx.current_rgb` or `ctx.original_rgb`.
  - Computes grayscale (`cv2.cvtColor(ctx.current_rgb, cv2.COLOR_RGB2GRAY)`):
    - `blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())`
    - `brightness = float(gray.mean())`
    - `glare_ratio = float(np.mean(gray >= glare_pixel_threshold))`
  - Sets `is_blurry`, `is_dark`, `is_overexposed`, and `quality_flags` list (`"blurry"`, `"too_dark"`, `"high_glare"`).
  - Only sets `ctx.needs_review = True` if `flag_needs_review=True` and any quality flag triggered.
- **Paired Tests (`src/tests/test_prep_resize_quality.py`):**
  1. `resize_normalize` downscales `2400x1200` → `1600x800` (`resized=True`, `resize_scale < 1.0`), skips resize when within bounds (`resized=False`), and upscales tiny images when `min_side > 0`.
  2. `quality_check` reports higher `blur_score` on sharp `mykad_rgb` than `make_blurry_img`, sets `is_blurry=True` on blurry image, `is_dark=True` on dark image, `is_overexposed=True` / `"high_glare"` on intense glare (`glare_pixel_threshold=240`, `glare_ratio_threshold=0.04`), and never modifies `current_rgb` or `original_rgb`.

---

### Task `S2-T3`: Geometric Cleanup — Document Crop & Deskew

#### 4.3.1 `src/app/preprocessors/crop.py`
- **Plugin Name:** `"document_crop"` (`DocumentCropPreprocessor(BasePreprocessor)`)
- **Params:** `min_area_ratio: float = 0.15`, `max_area_ratio: float = 0.95`, `min_output_dim: int = 64`
- **Behavior:**
  - Downscales working copy so longest side `<= 800` for fast edge/contour detection, scaling coordinates back to full resolution.
  - Builds two candidate binary foreground masks:
    1. Gaussian blur `(5, 5)` → Canny (`50, 150`) → `cv2.dilate` + `cv2.morphologyEx(..., MORPH_CLOSE)` to bridge document edges.
    2. Otsu thresholding (`THRESH_BINARY` and `THRESH_BINARY_INV`, keeping the polarity whose foreground border touches fewer frame corners or falls within `[min_area_ratio, max_area_ratio]`).
  - Evaluates contours sorted descending by area:
    - Computes `area_ratio = area / image_area`. Must lie inside `[min_area_ratio, max_area_ratio]`.
    - Rejects internal page regions whose bounding box touches `>= 3` outer frame edges (within 2% margin), preventing colored document headers (e.g., Passport maroon or MC teal bands) from being cropped off.
    - Tries `cv2.approxPolyDP(cnt, 0.02 * peri, True)`: accepts convex 4-point quad.
    - Fallback: if `solidity = area / hull_area >= 0.75`, uses `cv2.boxPoints(cv2.minAreaRect(cnt))`.
  - Orders 4 corners (`tl`, `tr`, `br`, `bl`), computes target `(out_w, out_h)`, rejects degenerate warps (`< min_output_dim` or extreme aspect ratio), applies `cv2.warpPerspective`, updates `ctx.current_rgb`, `width`, `height`, `doc_cropped=True`, `doc_crop_reason="cropped"`.
  - If no suitable boundary found (e.g., already-framed card `area_ratio > 0.95`, flat uniform image, tiny image), returns `ctx` unchanged with `doc_cropped=False` and descriptive `doc_crop_reason`.

#### 4.3.2 `src/app/preprocessors/deskew.py`
- **Plugin Name:** `"deskew"` (`DeskewPreprocessor(BasePreprocessor)`)
- **Params:** `min_angle: float = 0.5`, `max_angle: float = 20.0`
- **Behavior:**
  - Estimates dominant skew angle via helper `estimate_skew_angle(rgb: np.ndarray) -> float | None`:
    - Grayscale → Gaussian blur `(3, 3)` → Canny `(50, 150)` → `cv2.HoughLinesP`.
    - Keeps near-horizontal lines (`|angle| <= max_angle`, normalizing `dx < 0` so `dx > 0`), weights each line's angle `degrees(atan2(dy, dx))` by segment length, computes weighted median.
    - Fallback if too few horizontal Hough lines: `cv2.minAreaRect` on foreground contour (`THRESH_OTSU`) normalized to `[-45, +45]`.
  - Sign convention: in image coordinates (`y` downward), a counter-clockwise tilt of `+θ` produces lines with `atan2(dy, dx) = -θ`, so `cv2.getRotationMatrix2D(center, angle=detected_angle, scale=1.0)` restores horizontal alignment directly.
  - Skips if `angle is None`, `|angle| < min_angle`, or `|angle| > max_angle` (`deskew_applied = False`).
  - Rotates `ctx.current_rgb` with `cv2.INTER_LINEAR` and `borderValue` set to median border pixel color; records `deskew_applied = True` and `deskew_angle_deg`.
- **Paired Tests (`src/tests/test_prep_geometry.py`):**
  1. `document_crop` crops `make_tilted_doc_img(mykad_rgb, angle_deg=8.0)` cleanly (`doc_cropped=True`, output dimensions near original card and smaller than padded canvas, blue MyKad cue `b_mean > r_mean` preserved).
  2. `document_crop` safe fallbacks on already-framed `mykad_rgb`, uniform solid gray image, and tiny `20x20` image (`doc_cropped=False`, no crash, `original_rgb` untouched).
  3. `deskew` detects and straightens both `+8.0°` and `-7.0°` tilted documents (`deskew_applied=True`, residual tilt reduced below `2.0°`).
  4. `deskew` safe fallbacks on upright `mykad_rgb` and uniform blank image (`deskew_applied=False`, no crash).

---

### Task `S2-T4`: Denoise, Illumination/Glare Fix & CLAHE Contrast

#### 4.4.1 `src/app/preprocessors/denoise.py`
- **Plugin Name:** `"denoise"` (`DenoisePreprocessor(BasePreprocessor)`)
- **Params:** `method: str = "bilateral"`, `d: int = 5`, `sigma_color: float = 40.0`, `sigma_space: float = 40.0`, `median_ksize: int = 3`, `h: float = 6.0`
- **Behavior:**
  - Supports `"bilateral"` (default, edge-preserving), `"median"` (odd kernel >= 3), `"nlmeans"` (`fastNlMeansDenoisingColored`). Unknown method safely falls back to `"bilateral"`.
  - Records `denoise_applied = True` and `denoise_method`.

#### 4.4.2 `src/app/preprocessors/illumination.py`
- **Plugin Name:** `"illumination_glare_fix"` (`IlluminationGlareFixPreprocessor(BasePreprocessor)`)
- **Params:** `glare_threshold: int = 235`, `glare_suppression: float = 0.55`, `max_glare_area_ratio: float = 0.45`, `illumination_strength: float = 0.25`
- **Behavior:**
  - Converts `RGB -> CIE LAB` and operates **strictly on the `L` channel** (`A` and `B` chrominance channels remain untouched to preserve MyKad blue / Passport red / MC green cues).
  - Counts `glare_pixels_before = int(np.sum(l_channel >= glare_threshold))` and `glare_ratio = glare_pixels_before / total_pixels`.
  - **White-paper vs. localized-glare guard:** When `0 < glare_ratio <= max_glare_area_ratio` (localized specular hotspot rather than uniformly bright white paper such as a receipt or MC):
    - Computes target luminance from non-glare pixels (`min(210.0, float(np.percentile(l_channel[l_channel < glare_threshold], 75)))` if non-glare pixels exist, else `190.0`).
    - Builds a soft Gaussian-smoothed glare mask (`cv2.GaussianBlur`) and blends glare pixels smoothly toward `target_l` weighted by `glare_suppression`, reducing `glare_pixels_after < glare_pixels_before`.
  - Optionally applies gentle uneven-illumination flattening when `illumination_strength > 0` and large-kernel blurred background `bg.std() > 10.0` (skipped on uniform/flat backgrounds so white receipts remain bright `> 215`).
  - Records `glare_fix_applied`, `glare_pixels_before`, `glare_pixels_after`.

#### 4.4.3 `src/app/preprocessors/contrast.py`
- **Plugin Name:** `"clahe_contrast"` (`ClaheContrastPreprocessor(BasePreprocessor)`)
- **Params:** `clip_limit: float = 2.0`, `tile_grid_size: int = 8`
- **Behavior:**
  - Converts `RGB -> CIE LAB`, applies `cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile_grid_size, tile_grid_size))` **only to the `L` channel**, merges `L, A, B` back to RGB.
  - Skips safely on tiny (`< 16px`) or invalid images (`clahe_applied = False`); otherwise sets `clahe_applied = True`.
- **Paired Tests (`src/tests/test_prep_enhance.py`):**
  1. `denoise` reduces synthetic noise variance across `"bilateral"`, `"median"`, and `"nlmeans"` while keeping valid `(H, W, 3)` `uint8` shape and handling unknown method fallback.
  2. `illumination_glare_fix` reduces glare pixel count (`glare_pixels_after < glare_pixels_before`, `glare_fix_applied=True`) on `make_glare_img(mykad_rgb)`, preserves MyKad blue color cue (`b_mean > r_mean + 15`), and does not darken white `receipt_rgb` below `StubClassifier`'s bright paper threshold.
  3. `clahe_contrast` increases luminance std on a low-contrast synthetic image while preserving MyKad blue and Passport maroon color cues and handling tiny images safely.

---

### Task `S2-T5`: Multi-View OCR Binarization (`src/app/preprocessors/ocr_view.py`)
- **Plugin Name:** `"ocr_binarize"` (`OcrBinarizePreprocessor(BasePreprocessor)`)
- **Params:** `method: str = "adaptive_gaussian"`, `block_size: int = 31`, `c_const: int = 10`, `blur_ksize: int = 3`
- **Behavior:**
  - Converts `ctx.current_rgb` to grayscale (`cv2.cvtColor(..., cv2.COLOR_RGB2GRAY)`), applies optional Gaussian blur.
  - Computes binary `(H, W)` `uint8` `{0, 255}` array using:
    - `"adaptive_gaussian"` *(default)*: `cv2.adaptiveThreshold(..., ADAPTIVE_THRESH_GAUSSIAN_C, THRESH_BINARY, odd_block_size, c_const)`
    - `"adaptive_mean"`: `cv2.adaptiveThreshold(..., ADAPTIVE_THRESH_MEAN_C, THRESH_BINARY, odd_block_size, c_const)`
    - `"otsu"`: `cv2.threshold(..., 0, 255, THRESH_BINARY + THRESH_OTSU)`
  - Ensures `block_size` is clamped odd `>= 3` and `<= min(h, w)` (falling back to Otsu on tiny images `< 3px`).
  - Writes binary image **exclusively** to `ctx.views["ocr"]` — **never modifies `ctx.current_rgb` or `ctx.original_rgb`**.
  - Records `ocr_view_created = True` and `ocr_binarize_method`.
- **Paired Tests (`src/tests/test_prep_ocr_view.py`):**
  1. Verifies `ctx.views["ocr"]` is 2D `(H, W)` `uint8` with values subset of `{0, 255}` for `"adaptive_gaussian"`, `"adaptive_mean"`, and `"otsu"`.
  2. Strictly asserts `np.array_equal(ctx.current_rgb, before_current)` and `np.array_equal(ctx.original_rgb, before_original)` remain `True`, plus safe fallback on tiny images.

---

### Task `S2-T6`: Registry Wiring, Default `pipeline.yaml` & End-to-End Tests
- **Files Updated/Created:**
  1. `src/app/preprocessors/__init__.py`: imports all 10 preprocessor modules and exposes `register_all_preprocessors()`.
  2. `src/app/main.py`: calls `register_all_preprocessors()` before loading configs.
  3. `src/app/config/pipeline.yaml`: configures all 9 OpenCV preprocessors in sequence:
     `exif_orient` → `resize_normalize` → `quality_check` → `document_crop` → `deskew` → `denoise` → `illumination_glare_fix` → `clahe_contrast` → `ocr_binarize` (`classifier: stub_classifier`, `postprocessors: []`).
  4. `src/tests/test_config_loader.py`: imports `app.preprocessors` and verifies the 9-step default `pipeline.yaml` loads and validates cleanly.
  5. `src/tests/test_orchestrator.py`: imports `app.preprocessors` in `test_orchestrator_raises_on_unknown_override_and_encodes_grayscale` so `load_pipeline_config()` resolves all 9 registered preprocessors.
  6. `src/tests/test_step2_pipeline_e2e.py`:
     - Runs full 9-step `PipelineOrchestrator` on all 4 synthetic HR documents (`mykad_rgb` → `IC_MyKad`, `passport_rgb` → `Passport`, `receipt_rgb` → `Receipt`, `mc_rgb` → `Medical_Certificate`), checking `original_rgb` immutability, 3-channel color `current_rgb`, 2D binary `views["ocr"]`, and 10 traces (`9` preprocessors + `1` classifier).
     - Runs full 9-step pipeline on degraded images: tilted (`make_tilted_doc_img`), glared (`make_glare_img`), blurry (`make_blurry_img` → `is_blurry=True`), and blank solid image (zero crashes).
     - Runs FastAPI `TestClient` checks on `GET /api/pipeline/components` (all 10 preprocessors registered) and `POST /api/classify?debug=true` with EXIF-rotated JPEG bytes (`orientation=6` → `exif_oriented=True`, upright `width > height`, `primary_tag="IC_MyKad"`, base64 debug thumbnails on all 9 preprocessor traces including `ocr_binarize`).

---

## 5. Pre-Coding Recheck Checklist

- [x] **Step 1 Regression Compatibility:** `test_api_skeleton.py` asserts `body["needs_review"] is False` and `body["primary_tag"] == "IC_MyKad"` on `mykad_rgb`, and `"passthrough"` in `available_preprocessors` — satisfied by `quality_check` (`flag_needs_review=False`), LAB `L`-channel color preservation, and keeping `noop.py` registered.
- [x] **`StubClassifier` Color Cues Preserved Across Full 9-Step Pipeline:** Verified that `illumination_glare_fix` distinguishes uniform white paper (`receipt_rgb` / `mc_rgb`, `glare_ratio > 0.65`) from localized glare hotspots (`make_glare_img`), and LAB `A`/`B` channels stay untouched in both `illumination_glare_fix` and `clahe_contrast`.
- [x] **Orchestrator Debug Branching:** Confirmed `src/app/core/orchestrator.py` already inspects `ctx.views["ocr"]` when `step.name == "ocr_binarize"` and `debug=True`, and `encode_debug_thumbnail` supports both 3D RGB and 2D grayscale arrays.
- [x] **Windows `TestClient` Execution Rule:** Pure unit tests run sandboxed; full suite including `TestClient` endpoints (`test_api_skeleton.py`, `test_step2_pipeline_e2e.py`) runs via `.\src\.venv\Scripts\python.exe -m pytest -c src/pytest.ini -v` with `BypassSandbox: true`.
