# AGENTS.md — Project Guidelines & Agent Operating Rules

## 1. Source of Truth (READ FIRST)

1. **Actual code (`src/` — including `src/app/` and `src/tests/`)** is the ultimate ground truth.
2. **`IMPLEMENTATION.md`** is the living map of the current repository structure, implemented modules, endpoints, config files, and design updates. **Read `IMPLEMENTATION.md` first** to orient yourself before exploring files.
3. **DO NOT read `Implementation_Doc/` to understand existing code or current architecture.** `Implementation_Doc/` contains initial design documents only and may not reflect later implementation changes. Only open files in `Implementation_Doc/` if the user explicitly asks you to reference a specific section.
4. **DO NOT read `reports/`.** The `reports/` folder is strictly for human reading (agents may only write reports there when requested, never read them to understand code, architecture, or project state).

---

## 2. Workflow Rules (Mandatory)

- **Confirm Before Coding or Installing:** When the user asks *how* something works or *how* to test, explain clearly—do **not** scaffold code, edit files, or run `pip install` without explicit confirmation.
- **Agile Function-by-Function + Paired Tests:** Implement one module/function at a time, immediately paired with its `pytest` file (`src/tests/test_*.py`), and verify tests pass before moving to the next task.
- **Keep `IMPLEMENTATION.md` Current:** After completing and verifying each task, update `IMPLEMENTATION.md` to record only newly implemented files, symbols, endpoints, test mappings, and any design updates/deviations. Never document unbuilt files as if they exist.
- **Human Report Structure (`reports/`):** When writing or updating a human-readable report in `reports/`, always include an **Introduction** describing what needs to be done in the implementation and a **Conclusion** summarizing what has been done (plus verified test results). Keep report filenames and headings date-free (step numbers only), and never read files from `reports/`.
- **Date-Free Tracking:** GitHub Milestones, Issues, Labels, and Git Tags must use step numbers only (e.g., `Step 1`, `[Step 1.1]`, `step-1`)—**never include dates**.
- **PDPA & Privacy Safety:** Never commit real IC, passport, medical, or personal HR images. Keep `Git_Ignore/` and `data/private/` untracked. All automated tests must use in-memory synthetic PIL/NumPy image generators.

---

## 3. Core Architecture Invariants

- **Dual-Mode Execution:**
  - `APP_MODE=local_offline` *(default)*: Binds to `127.0.0.1`, zero external network calls, `local_files_only=True` for cached models, demo sample endpoints disabled.
  - `APP_MODE=demo_sandbox`: Runs the same pipeline with 100% synthetic sample documents for public demos.
- **3-Stage Modular Pipeline:** `Preprocessors` (`@register_preprocessor`) → `Classifiers` (`@register_classifier`) → `Post-processors` (`@register_postprocessor`), configured via YAML (`pipeline.yaml`, `tags.yaml`) with optional per-request overrides.
- **Multi-View `PipelineContext`:**
  - `original_rgb`: Immutable decoded input image.
  - `current_rgb`: Cleaned color RGB image for visual classifiers (must preserve color cues such as blue MyKad vs. red Passport).
  - `views["ocr"]`: Grayscale/binarized high-contrast branch for OCR; never overwrite `current_rgb` with binarized data.
- **Safe Fallbacks:** Unreadable, blurry, or un-croppable images must never crash the pipeline; degrade gracefully and record traces/flags.

---

## 4. Environment & Commands (Windows / PowerShell)

- **Python:** `Python 3.13.5` (`py.exe` and `gh` CLI are not installed).
- **Virtual Environment:** Create `src/.venv` with `--system-site-packages` (system already provides `numpy`, `opencv-python`, `pillow`, `PyYAML`, `torch`, `torchvision`, `scikit-learn`, `scipy`, `PyGithub`).
- **Running Commands:** Prefer invoking the venv Python directly to avoid PowerShell `Activate.ps1` execution-policy issues:
  - Tests: `.\src\.venv\Scripts\python.exe -m pytest -c src/pytest.ini -v` (or inside `src/`: `.\.venv\Scripts\python.exe -m pytest -v`)
  - Server: `.\src\.venv\Scripts\python.exe -m uvicorn app.main:app --app-dir src --reload --host 127.0.0.1 --port 8000`
