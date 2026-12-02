# HR Local Offline Document Classifier & Tagger

**A privacy-first, zero-training-data document classification and tagging workstation built for HR teams under PDPA constraints (ILMUcode: Jom Bina Hackathon).**

Classify Malaysian MyKads, Passports, Medical Certificates, Expense Receipts, Bank Statements, and custom HR document categories **100% offline in RAM**—combining a **9-step modular OpenCV preprocessor**, an offline **RapidOCR + OpenCLIP (`ViT-B-32`) hybrid ensemble**, human-in-the-loop **review & confidence gating**, and a **zero-build self-hosted Web UI**.

---

## Why This Project Exists

HR departments routinely process sensitive scans and smartphone captures (national IDs, passports, sick-leave slips, claims receipts, bank statements). Uploading employee documents to external cloud AI APIs introduces serious **PDPA compliance and data-leakage risks**, while messy real-world captures suffer from camera glare, 8°–15° tilt, EXIF orientation rotation, and blur.

This system solves both challenges with:
- **Zero Cloud Calls (`local_offline` default):** Binds strictly to loopback (`127.0.0.1`), locks model loading to local cache (`HF_HUB_OFFLINE=1`, `local_files_only=True`), and serves a self-hosted Web UI with zero external CDNs or fonts.
- **Zero-Training-Data Customizability:** Add or edit HR document tags live (`GET/PUT/DELETE /api/tags`) via bilingual keywords, OpenCLIP visual prompts, and line-delimited regex patterns—no model retraining required.
- **Public Judge Sandbox (`demo_sandbox`):** Ships with 6 self-contained, 100% synthetic zero-PII documents (`sample_mykad_tilted`, `sample_passport_rotated`, `sample_receipt_clean`, `sample_mc_clean`, `sample_bank_statement`, `sample_blurry_review`) so anyone can evaluate the full pipeline safely without uploading real personal records.

---

## Dual-Mode Execution Comparison

| Capability / Policy | `local_offline` *(Default — Real HR)* | `demo_sandbox` *(Public Demo / Evaluation)* |
|---|---|---|
| **Default Bind Host** | `127.0.0.1` *(enforces loopback guard; rejects `0.0.0.0`)* | `0.0.0.0` |
| **Offline Model Enforcement** | Strict (`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `local_files_only=True`) | Cached weights (`offline_verified: false`) |
| **Demo Gallery (`/api/demo/*`)** | **Disabled** (hidden in UI; API returns `403 DEMO_MODE_DISABLED`) | **Enabled** (6 preloaded synthetic zero-PII samples) |
| **Tag Edits Persistence** | Saved to `src/app/config/tags.yaml` | Ephemeral in RAM (`tags.yaml` on disk untouched) |
| **Upload & Batch Limits** | `15 MB` per file, up to `50` files per batch | `10 MB` per file, up to `15` files per batch |

---

## 3-Stage Modular Pipeline Architecture

Every image passes through a multi-view `PipelineContext` that keeps `original_rgb` immutable, enhances `current_rgb` in color (preserving critical visual cues such as blue MyKad vs maroon Passport headers), and maintains a parallel high-contrast grayscale/binarized `views["ocr"]` branch exclusively for OCR.

```mermaid
flowchart LR
    IN["Uploaded Image Bytes (RAM Only)"] --> S1["Stage 1: 9 OpenCV Preprocessors (exif_orient to ocr_binarize)"]
    S1 -->|"current_rgb (Color RGB)"| VIS["OpenCLIP ViT-B-32 Zero-Shot Visual"]
    S1 -->|"views.ocr (Parallel Binary)"| OCR["RapidOCR ONNX Keywords and Regex"]
    VIS --> ENS["Stage 2: hybrid_ensemble Fusion + Regex Boost"]
    OCR --> ENS
    ENS --> S3["Stage 3: tag_selector to confidence_gate"]
    S3 -->|"High Confidence and Sharp"| READY["HR Review Queue and ZIP / EXIF-ZIP / CSV Export"]
    S3 -->|"Blur / Ambiguous / Low Conf"| REV["Needs_Review Folder and Manual Override"]
```

### Registered Components (`GET /api/pipeline/components`)
- **Stage 1 Preprocessors (`10`):** `passthrough`, `exif_orient`, `resize_normalize`, `quality_check`, `document_crop`, `deskew`, `denoise`, `illumination_glare_fix`, `clahe_contrast`, `ocr_binarize`
- **Stage 2 Classifiers (`5`):** `stub_classifier`, `ocr_keyword`, `clip_zeroshot`, `hybrid_ensemble` *(default)*, `ollama_vlm` *(loopback-only in `local_offline`)*
- **Stage 3 Post-Processors (`2`):** `tag_selector`, `confidence_gate`

---

## Default Malaysian HR Document Tags

Configured in [`src/app/config/tags.yaml`](src/app/config/tags.yaml) and editable live from the **HR Tag Manager** tab:

| Tag ID | Display Name | Signals Combined |
|---|---|---|
| `IC_MyKad` | Malaysian MyKad (IC) | Blue card & smart-chip visual prompts + `KAD PENGENALAN`, `MYKAD`, `WARGANEGARA`, `MALAYSIA` + `\b\d{6}-\d{2}-\d{4}\b` |
| `Passport` | Passport | Maroon passport biodata page & MRZ visual prompts + `PASPORT`, `PASSPORT`, `IMIGRESEN`, `SURNAME`, `GIVEN NAMES` + `P<[A-Z]{3}[A-Z<]+` |
| `Receipt` | Expense Receipt | Retail tax-invoice visual prompts + `TAX INVOICE`, `RESIT`, `TOTAL`, `SUBTOTAL`, `TERIMA KASIH` + `RM` currency regex |
| `Medical_Certificate` | Medical Certificate (MC) | Clinic MC slip visual prompts + `MEDICAL CERTIFICATE`, `CUTI SAKIT`, `UNFIT FOR DUTY`, `KLINIK`, `HOSPITAL` |
| `Bank_Statement` | Bank Statement | Transaction table statement prompts + `BANK STATEMENT`, `PENYATA AKAUN`, `ACCOUNT NUMBER`, `OPENING BALANCE`, `CLOSING BALANCE` |

---

## Quick Start (Windows / PowerShell)

### 1. Create Environment & Install Dependencies
Python `3.13.5` is used with `--system-site-packages` inside `src/.venv`:

```powershell
python -m venv src\.venv --system-site-packages
.\src\.venv\Scripts\python.exe -m pip install -r src\requirements-core.txt
.\src\.venv\Scripts\python.exe -m pip install -r src\requirements-ml.txt
```

### 2. Pre-Cache Offline Models (One-Time Online Step)
Verifies bundled `RapidOCR` ONNX models and caches OpenCLIP `ViT-B-32` (`laion2b_s34b_b79k`) locally:

```powershell
.\src\.venv\Scripts\python.exe src\scripts\download_models.py
```

### 3. Launch Backend + Self-Hosted Web UI
One process serves both the FastAPI REST API (`/api/*`) and the zero-build Web UI (`/`) at **`http://127.0.0.1:8000/`**:

- **Local Offline Mode (Default — Real HR Documents):**
  ```powershell
  .\src\.venv\Scripts\python.exe src\scripts\run_server.py --mode local_offline --reload
  ```
- **Demo Sandbox Mode (6 Preloaded Synthetic Samples):**
  ```powershell
  .\src\.venv\Scripts\python.exe src\scripts\run_server.py --mode demo_sandbox --port 8000
  ```

Open **`http://127.0.0.1:8000/`** for the Web UI, or **`http://127.0.0.1:8000/docs`** for interactive Swagger API documentation.

---

## Repository Structure

```text
ILMU-Hackaton/
├── AGENTS.md                        # Agent governance & PDPA safety rules
├── IMPLEMENTATION.md                # Living map of implemented modules, endpoints & tests
├── README.md                        # This file
├── USER_GUIDE.md                    # Detailed step-by-step HR user & judge guide
└── src/
    ├── pytest.ini                   # Pytest config (testpaths = tests, pythonpath = .)
    ├── requirements-core.txt        # FastAPI, Uvicorn, Pydantic, OpenCV, Pillow, pytest, httpx
    ├── requirements-ml.txt          # rapidocr-onnxruntime, open-clip-torch
    ├── scripts/
    │   ├── download_models.py       # Pre-cache offline RapidOCR & OpenCLIP weights
    │   └── run_server.py            # Dual-mode Uvicorn launcher with loopback guard
    ├── app/
    │   ├── main.py                  # FastAPI create_app(), CORS, exception envelopes, static UI serving
    │   ├── api/                     # Route handlers & Pydantic schemas (/api/*)
    │   ├── core/                    # Interfaces, config loader, orchestrator, image I/O, RAM exporter, runtime mode, demo catalog
    │   ├── preprocessors/           # 10 registered Stage 1 OpenCV modules
    │   ├── classifiers/             # 5 registered Stage 2 offline AI classifiers
    │   ├── postprocessors/          # 2 registered Stage 3 post-processors
    │   └── config/                  # pipeline.yaml & tags.yaml
    ├── frontend/                    # Zero-build modular ES Web UI (index.html, styles.css, assets/js/*.js)
    └── tests/                       # 24 pytest files (61 zero-PII automated tests)
```

---

## API & Web Endpoints

| Endpoint | Purpose |
|---|---|
| `GET /` & `/assets/*` | Self-hosted zero-build Web UI (served without shadowing `/api/*` or `/docs`) |
| `GET /api/health` | Runtime mode (`local_offline` \| `demo_sandbox`), offline verification status, loaded classifier, tag count, size/batch limits |
| `GET /api/pipeline/components` | Active YAML pipeline configuration and all registered plugins across Stages 1–3 |
| `POST /api/classify?debug=false` | Classify a single image upload with optional per-request `pipeline_override` JSON |
| `POST /api/classify/batch?debug=false` | Batch classify uploads with per-file error isolation |
| `GET/PUT/DELETE /api/tags` | Inspect, create/update, or delete HR tag rules with regex validation & live orchestrator reload |
| `POST /api/export` | Export `zip_folders` (`<Tag>/` + `summary.csv`), `exif_zip` (embedded JPEG EXIF / PNG chunks), or `csv` directly from RAM |
| `DELETE /api/session/clear` | Immediately purge all ephemeral uploaded document bytes from RAM |
| `GET/POST /api/demo/*` | List, view, and classify the 6 synthetic demo samples *(strictly `demo_sandbox`; `403 DEMO_MODE_DISABLED` in `local_offline`)* |

---

## Verification & Automated Tests

All tests use 100% synthetic in-memory PIL/NumPy document generators—zero real PII or sample files are committed.

1. **ES Module JS Syntax Check (`9/9 OK`):**
   ```powershell
   Get-ChildItem "src\frontend\assets\js\*.js" | ForEach-Object { Get-Content $_.FullName -Raw | node --input-type=module --check; if ($LASTEXITCODE -ne 0) { throw "Syntax error in $($_.Name)" }; "OK $($_.Name)" }
   ```
2. **Offline Unit, ML & Frontend Asset Suite (zero-network, non-`TestClient`):**
   ```powershell
   .\src\.venv\Scripts\python.exe -m pytest -c src/pytest.ini --ignore=src/tests/test_api_skeleton.py --ignore=src/tests/test_step2_pipeline_e2e.py --ignore=src/tests/test_step3_classifiers_e2e.py --ignore=src/tests/test_api_batch_tags_export.py --ignore=src/tests/test_api_dual_mode.py --ignore=src/tests/test_frontend_serving.py -v
   ```
   Verified result: **`43 passed in 28.48s`**.
3. **Full Step 1–6 Test Suite (including FastAPI `TestClient` integration tests):**
   ```powershell
   .\src\.venv\Scripts\python.exe -m pytest -c src/pytest.ini -v
   ```
   Verified result: **`61 passed in 83.72s`** across all 24 test files (zero failures, zero warnings).

---

## PDPA & Privacy Architecture Highlights

- **RAM-Only Storage:** `EphemeralDocumentStore` holds uploaded bytes strictly in memory (bounded LRU, max `100` items, `900s` TTL) and purges immediately on export (`clear_after_export=True`) or via `DELETE /api/session/clear`.
- **PDPA-Safe Explainability:** Classification `reasons[]` report rule/regex categories without echoing raw NRIC or Passport MRZ numbers.
- **Air-Gapped UI Verification:** `test_frontend_zero_external_network_assets` enforces zero `http://` or `https://` links anywhere in `src/frontend/`.
- **Safe Fallbacks:** Unreadable, uniform, or severely blurred captures never crash the pipeline—they degrade cleanly into `Needs_Review`.

---

## Further Reading

- **[USER_GUIDE.md](USER_GUIDE.md)** — Complete step-by-step manual for HR reviewers and hackathon judges (UI tabs, OpenCV Pipeline Inspector, Demo Sandbox walkthrough, Tag Manager, Export formats, and Troubleshooting).
- **[IMPLEMENTATION.md](IMPLEMENTATION.md)** — Living technical map of implemented modules, API schemas, design decisions, and verified commands.
