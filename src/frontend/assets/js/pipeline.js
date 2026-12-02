/**
 * Live per-request 3-stage pipeline override drawer (S6-T2).
 */

import { escapeHtml } from "./dom.js";
import {
  isPipelineCustomized,
  notify,
  resetPipelineDraft,
  state,
} from "./state.js";

const _CLASSIFIER_LABELS = {
  hybrid_ensemble: "hybrid_ensemble (OCR + OpenCLIP ViT-B-32)",
  ocr_keyword: "ocr_keyword (RapidOCR + Regex/Keyword)",
  clip_zeroshot: "clip_zeroshot (OpenCLIP Visual Only)",
  ollama_vlm: "ollama_vlm (Local Ollama Loopback)",
  stub_classifier: "stub_classifier (Deterministic Test Stub)",
};

export function renderPipelineOverride() {
  const container = document.getElementById("pipeline-override-body");
  const badge = document.getElementById("override-status-badge");
  if (!container || !badge) {
    return;
  }

  if (!state.pipeline || !state.pipelineDraft) {
    container.innerHTML = `<p class="muted">Pipeline metadata unavailable.</p>`;
    return;
  }

  const customized = isPipelineCustomized();
  badge.textContent = customized ? "Custom Override Active" : "Using YAML Defaults";
  badge.className = `badge ${customized ? "badge-info" : "badge-neutral"}`;

  const prepCheckboxes = state.pipelineDraft.preprocessors
    .map(
      (step, index) => `
        <label class="toggle-control">
          <input
            type="checkbox"
            data-prep-index="${index}"
            ${step.enabled ? "checked" : ""}
          />
          <span><code>${escapeHtml(step.name)}</code></span>
        </label>
      `,
    )
    .join("");

  const availableClfs = state.pipeline.available_classifiers || [state.pipeline.classifier.name];
  const clfOptions = availableClfs
    .map((name) => {
      const label = _CLASSIFIER_LABELS[name] || name;
      const selected = name === state.pipelineDraft.classifierName ? "selected" : "";
      return `<option value="${escapeHtml(name)}" ${selected}>${escapeHtml(label)}</option>`;
    })
    .join("");

  const minConf = Number(state.pipelineDraft.minConfidence);

  container.innerHTML = `
    <div class="override-grid">
      <div class="override-group">
        <h3>Stage 1 — OpenCV Preprocessors</h3>
        <div class="prep-checklist">
          ${prepCheckboxes}
        </div>
      </div>

      <div class="override-group">
        <h3>Stage 2 — Zero-Training-Data Classifier</h3>
        <label class="field-stack">
          <span>Active Engine</span>
          <select id="override-classifier-select">
            ${clfOptions}
          </select>
        </label>

        <h3 style="margin-top: 14px;">Stage 3 — Confidence Gate</h3>
        <label class="field-stack">
          <span>Min Confidence Threshold: <strong id="override-min-conf-val">${minConf.toFixed(2)}</strong></span>
          <input
            id="override-min-conf-range"
            type="range"
            min="0.10"
            max="0.95"
            step="0.05"
            value="${minConf.toFixed(2)}"
          />
        </label>
      </div>
    </div>

    <div class="form-actions">
      <button
        id="btn-reset-override"
        type="button"
        class="btn btn-secondary btn-sm"
        ${customized ? "" : "disabled"}
      >
        Reset to YAML Defaults
      </button>
    </div>
  `;

  container.querySelectorAll("input[data-prep-index]").forEach((input) => {
    input.addEventListener("change", (event) => {
      const idx = Number(event.target.dataset.prepIndex);
      if (state.pipelineDraft && state.pipelineDraft.preprocessors[idx]) {
        state.pipelineDraft.preprocessors[idx].enabled = Boolean(event.target.checked);
        notify();
      }
    });
  });

  const clfSelect = document.getElementById("override-classifier-select");
  if (clfSelect) {
    clfSelect.addEventListener("change", (event) => {
      if (state.pipelineDraft) {
        state.pipelineDraft.classifierName = event.target.value;
        notify();
      }
    });
  }

  const confRange = document.getElementById("override-min-conf-range");
  if (confRange) {
    confRange.addEventListener("input", (event) => {
      if (state.pipelineDraft) {
        state.pipelineDraft.minConfidence = Number(event.target.value);
        const valEl = document.getElementById("override-min-conf-val");
        if (valEl) {
          valEl.textContent = Number(event.target.value).toFixed(2);
        }
        notify();
      }
    });
  }

  const resetBtn = document.getElementById("btn-reset-override");
  if (resetBtn) {
    resetBtn.addEventListener("click", () => {
      resetPipelineDraft();
    });
  }
}
