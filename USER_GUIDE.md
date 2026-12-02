# User Guide — HR Local Offline Document Classifier & Tagger

Welcome to the **HR Local Offline Document Classifier & Tagger**—a privacy-first, zero-training-data application for automatically sorting, reviewing, and exporting Malaysian HR documents without uploading sensitive employee records to external cloud AI APIs.

---

## 1. Overview & Built-In HR Document Categories

Every uploaded document passes through a **3-Stage Modular Pipeline**:
1. **Stage 1 — OpenCV Preprocessing (`9` steps):** Fixes EXIF rotation, normalizes resolution, measures blur/darkness/glare quality, crops desk backgrounds, deskews tilted scans, reduces noise, suppresses specular glare, enhances contrast (CLAHE), and builds a separate high-contrast binary OCR view without overwriting the color image (`current_rgb`).
2. **Stage 2 — Zero-Training-Data Offline AI (`hybrid_ensemble`):** Combines offline bilingual OCR & regex matching (`RapidOCR`) with zero-shot visual understanding (`OpenCLIP ViT-B-32`, cached locally).
3. **Stage 3 — Post-Processing & Confidence Gate:** Selects primary/optional secondary tags and flags blurry, ambiguous, or low-confidence captures (`Needs_Review`) for human verification.

### Default Categories (`src/app/config/tags.yaml`)

| Tag ID | Display Name | What It Recognizes |
|---|---|---|
| `IC_MyKad` | Malaysian MyKad (IC) | Blue Malaysian MyKad visual appearance, keywords (`KAD PENGENALAN`, `MYKAD`, `WARGANEGARA`, `MALAYSIA`), and `\b\d{6}-\d{2}-\d{4}\b` NRIC pattern. |
| `Passport` | Passport | Maroon/biodata passport page visual appearance, keywords (`PASPORT`, `PASSPORT`, `IMIGRESEN`, `SURNAME`, `GIVEN NAMES`), and `P<[A-Z]{3}[A-Z<]+` MRZ pattern. |
| `Receipt` | Expense Receipt | Thermal retail store receipt visual cues, keywords (`TAX INVOICE`, `RESIT`, `TOTAL`, `SUBTOTAL`, `TERIMA KASIH`), and `RM` currency patterns. |
| `Medical_Certificate` | Medical Certificate (MC) | Clinic sick leave slip visual layout and bilingual keywords (`MEDICAL CERTIFICATE`, `CUTI SAKIT`, `UNFIT FOR DUTY`, `KLINIK`, `HOSPITAL`). |
| `Bank_Statement` | Bank Statement | Formal statement table visual cues and keywords (`BANK STATEMENT`, `PENYATA AKAUN`, `ACCOUNT NUMBER`, `OPENING BALANCE`, `CLOSING BALANCE`). |

> **PDPA & Zero-Retention Privacy Guarantee:** Uploaded documents are decoded and held strictly in **RAM** (`EphemeralDocumentStore`, max `100` items, `900s` TTL)—never written to disk. Classification reasons never echo raw extracted NRIC or Passport MRZ numbers, and RAM bytes are purged immediately upon export or clicking **Clear Session RAM**.

---

## 2. Choosing an Execution Mode (`local_offline` vs `demo_sandbox`)

| Capability / Policy | `local_offline` *(Default — Real HR Documents)* | `demo_sandbox` *(Public Demo / Judge Evaluation)* |
|---|---|---|
| **Default Bind Host** | `127.0.0.1` *(enforces loopback-only: rejects `0.0.0.0`)* | `0.0.0.0` |
| **Offline Model Loading** | Strict (`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `local_files_only=True`) | Cached models allowed (`offline_verified: false`) |
| **Synthetic Demo Gallery (`/api/demo/*`)** | **Disabled** (hidden in UI; API returns `403 DEMO_MODE_DISABLED`) | **Enabled** (6 built-in zero-PII synthetic samples) |
| **Tag Edits Persistence** | Saved immediately to `src/app/config/tags.yaml` | Ephemeral in RAM only (`tags.yaml` on disk is untouched) |
| **Upload & Batch Limits** | `15 MB` per file, up to `50` files per batch *(env overridable)* | `10 MB` per file, up to `15` files per batch |

---

## 3. First-Time Setup (Windows / PowerShell)

Open PowerShell in the repository root (`ILMU-Hackaton/`):

1. **Create the virtual environment inside `src/` (inherits system `numpy`, `opencv-python`, `pillow`, `torch`, etc.):**
   ```powershell
   python -m venv src\.venv --system-site-packages
   ```
2. **Install core web & test dependencies and offline ML packages:**
   ```powershell
   .\src\.venv\Scripts\python.exe -m pip install -r src\requirements-core.txt
   .\src\.venv\Scripts\python.exe -m pip install -r src\requirements-ml.txt
   ```
3. **Pre-cache offline model weights once (while online):**
   ```powershell
   .\src\.venv\Scripts\python.exe src\scripts\download_models.py
   ```
   This verifies bundled `RapidOCR` ONNX models and caches OpenCLIP `ViT-B-32` (`laion2b_s34b_b79k`) locally so `local_offline` mode runs cleanly with zero internet access.

---

## 4. Launching the Application

Use `src/scripts/run_server.py`—a single command starts both the FastAPI backend (`/api/*`) and the self-hosted Web UI (`/`):

- **For Real HR Operations (`local_offline`, default):**
  ```powershell
  .\src\.venv\Scripts\python.exe src\scripts\run_server.py --mode local_offline --reload
  ```
- **For Public Demo / Testing with 6 Synthetic Samples (`demo_sandbox`):**
  ```powershell
  .\src\.venv\Scripts\python.exe src\scripts\run_server.py --mode demo_sandbox --port 8000
  ```

Open your browser to: **`http://127.0.0.1:8000/`**
*(Optional interactive API docs are available at `http://127.0.0.1:8000/docs`.)*

---

## 5. Using the Web Interface — Step by Step

### 5.1 Top Status Bar & Privacy Banner
At the top of the screen:
- **Mode Pill:** Shows **Local Offline Verified • Zero Cloud Calls** (green) in `local_offline`, or **Demo Sandbox • Synthetic Docs Only** (amber) in `demo_sandbox`.
- **Live Counters:** Displays active Stage 2 classifier (`hybrid_ensemble`), number of configured HR tags, and **RAM Queue** (count of unprocessed-purge files currently held in backend memory).
- **Clear Session RAM:** Immediately calls `DELETE /api/session/clear` to wipe all uploaded image bytes from server memory.

---

### 5.2 Tab 1: `Classify & Review`

#### A. Running the Preloaded Synthetic Demo Suite (`demo_sandbox` only)
When launched with `--mode demo_sandbox`, the **Preloaded Synthetic HR Test Suite** appears automatically at the top with 6 zero-PII test cases (`Tilted & Glared Synthetic MyKad`, `EXIF-Rotated Synthetic Passport`, `Synthetic Retail Expense Receipt`, `Synthetic Clinic Medical Certificate`, `Synthetic Bank Account Statement`, and `Severely Blurry Capture (Needs Review)`):
- Click **Classify Sample** on an individual card, or click **Run All 6 Synthetic Samples** to process all 6 at once into the HR Review Queue.

#### B. Uploading Your Own Documents (`local_offline` & `demo_sandbox`)
1. Toggle **Debug Pipeline Inspector (`?debug=true`)** (checked by default) if you want step-by-step OpenCV thumbnails and stage latency metrics captured.
2. *(Optional)* Expand **Live Pipeline Override (Per-Request A/B Configuration)** to test changes without editing YAML config files:
   - Enable/disable individual Stage 1 preprocessors (`exif_orient` → `ocr_binarize`).
   - Switch Stage 2 engine across registered classifiers (`hybrid_ensemble`, `ocr_keyword`, `clip_zeroshot`, `ollama_vlm`, `stub_classifier`).
   - Adjust the Stage 3 `Min Confidence Threshold` slider (`0.10`–`0.95`), or click **Reset to YAML Defaults**.
3. Drag & drop one or multiple images (`JPEG`, `PNG`, `BMP`, `TIFF`, `WebP`) onto the upload dropzone—or click **browse files from computer**.
   - Single files post to `POST /api/classify`; multi-file selections post to `POST /api/classify/batch` with per-file error isolation (invalid or oversized files appear in a red warning box without discarding valid results).

#### C. Reviewing, Overriding & Inspecting Results
In **HR Review Queue**:
- **KPI Strip:** Tracks `Total Processed`, `Auto-Ready`, `Needs Review`, and `Manual Overrides`.
- **Filter Controls:** Filter by review status (`All`, `Needs Review`, `Ready`, `Overridden`) or by specific HR tag.
- **On Each Document Card:**
  - Inspect predicted tag, confidence bar, status badge (`Ready`, `Needs Review`, or `Verified by HR`), review trigger chips (e.g., `low_confidence`, `ambiguous_margin`, `severe_blur`), and top PDPA-safe explanation reasons.
  - **Manual Tag Override:** Pick the correct category from the dropdown if the model needs correction (automatically marks the item verified).
  - **Mark Reviewed / Re-open Review Flag:** Confirm a `Needs Review` item after human inspection.
  - **Inspect Pipeline:** Opens the **Visual OpenCV Pipeline Inspector** modal.

#### D. Using the Visual OpenCV Pipeline Inspector Modal
Click **Inspect Pipeline** on any queue card (close via **Close (Esc)**, backdrop click, or `Esc` key):
- **Pipeline Quality & Preprocessing Telemetry:** Shows total latency (`ms`), `Blur Score / Blurry`, `EXIF Orientation`, `Document Auto-Crop`, `Deskew Angle`, `Glare Pixels (Before → After)`, `OCR View & Chars`, `Ensemble Weights` (`OCR` vs `Visual`), and `Confidence Margin`.
- **Stage 1 Filmstrip:** Displays each executed OpenCV preprocessor thumbnail in sequence. Notice `ocr_binarize` carries a **`Parallel OCR View — current_rgb color preserved`** badge, confirming color cues stayed intact for visual classification.
- **Stage 2 & Stage 3 Breakdown:** Full ranked confidence table across all HR tags with explainability bullets and Stage 3 confidence gate outcome.

#### E. Exporting Sorted Files (`HR Export Bar`)
1. Choose an **Export Format**:
   - **Sorted Folders + `summary.csv` (`.zip`):** Organizes images into `<Tag>/` folders (`IC_MyKad/`, `Passport/`, etc.) plus an audit `summary.csv`.
   - **EXIF / PNG Metadata-Tagged (`.zip`):** Embeds classification tags (`ImageDescription` EXIF metadata for JPEG; `HR_Tag` / `HR_Confidence` / `HR_NeedsReview` text chunks for PNG) into exported files.
   - **Classification Audit Report (`.csv` only):** Downloads tabular results including `predicted_tag`, `final_tag`, `manual_override`, `confidence`, `needs_review`, and `review_reasons`.
2. Toggle export options:
   - **Route low-confidence items to `Needs_Review/`** *(checked by default)*.
   - **Zero-retention RAM purge after export** *(checked by default — deletes source bytes from backend RAM right after generating the ZIP/CSV)*.
3. Click **Export Classified Batch** to download immediately. Purged items display a `RAM Purged` badge in the queue.

---

### 5.3 Tab 2: `HR Tag Manager` (Zero-Retraining Custom Categories)

Create or customize document categories on the fly without retraining any ML model:
1. Check the top banner to confirm persistence behavior (`tags.yaml` in `local_offline` vs RAM-only session edits in `demo_sandbox`).
2. Select an existing tag on the left or click **+ New Tag**.
3. Fill in:
   - **Tag ID:** Folder/API identifier (`^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$`, e.g., `Offer_Letter`).
   - **Display Name:** Friendly label shown in the UI.
   - **OCR Keywords:** One per line or comma-separated (supports English & Bahasa Malaysia terms).
   - **Zero-Shot Visual Prompts:** Descriptive sentences for OpenCLIP visual matching (one per line).
   - **Regex Patterns:** **Strictly one regex per line** (so comma quantifiers like `\d{1,4}` are preserved intact).
4. Click **Save Tag Rules** (or **Delete Tag**—note the system blocks deleting the final remaining tag). Both `RapidOCR` rules and `OpenCLIP` text embeddings refresh immediately for the next classification.

---

### 5.4 Tab 3: `System & Privacy`

Displays live telemetry from `GET /api/health` and `GET /api/pipeline/components`, including active runtime policy limits, registered plugins across all 3 stages, and a PDPA compliance summary.

---

## 6. REST API Quick Reference

For programmatic integration or scripts, interactive Swagger docs are served at `http://127.0.0.1:8000/docs` and structured errors use `{"error": {"code", "message", "details"}}`:

- `GET /api/health` — Mode, offline status, loaded classifier, tag count, size/batch limits.
- `GET /api/pipeline/components` — Active config and registered preprocessors/classifiers/post-processors.
- `POST /api/classify?debug=false` & `POST /api/classify/batch?debug=false` — Classify upload(s) with optional `pipeline_override` JSON form field.
- `GET/PUT/DELETE /api/tags` — List, create/update, or delete HR tag rules.
- `POST /api/export` & `DELETE /api/session/clear` — Generate ZIP/CSV/EXIF-ZIP export in RAM or purge session bytes.
- `GET /api/demo/samples`, `POST /api/demo/classify/{sample_id}`, `POST /api/demo/classify-all` — Available only in `demo_sandbox`.

---

## 7. Troubleshooting & FAQ

- **Why do some documents appear under `Needs Review`?**
  Stage 3 (`confidence_gate`) flags a document when top confidence is below `0.50` (`low_confidence`), the gap between top-1 and top-2 predictions is under `0.10` (`ambiguous_margin`), or image Laplacian blur variance falls below `80.0` (`severe_blur`). Inspect the capture in **Inspect Pipeline**, override the tag if needed, or click **Mark Reviewed**.
- **Why can't I export a ZIP again after exporting once?**
  With **Zero-retention RAM purge after export** enabled (or after clicking **Clear Session RAM**), backend source image bytes are erased for PDPA safety (`RAM Purged` badge). You can still export the **`.csv` Audit Report** from browser queue state, or re-upload / re-classify the documents.
- **Why does `GET /api/demo/*` return `403 DEMO_MODE_DISABLED`?**
  Demo sample endpoints are intentionally locked in `local_offline` mode. Restart with `--mode demo_sandbox` to test synthetic samples.
- **Why did `--host 0.0.0.0` fail to start in `local_offline` mode?**
  `local_offline` enforces loopback binding (`127.0.0.1`, `localhost`, or `::1`) so private HR documents cannot be exposed across external networks.
- **My regex like `\b\d{2,4}\b` rejected or behaved unexpectedly?**
  Enter regex patterns strictly **one per line** in the HR Tag Manager without trailing quotes; invalid Python regex syntax is caught immediately with `[INVALID_REGEX_PATTERN]`.
