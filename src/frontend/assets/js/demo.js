/**
 * Conditional synthetic Demo Sandbox gallery and 1-click evaluation actions (S6-T4).
 */

import { classifyAllDemoSamples, classifyDemoSample } from "./api.js";
import { escapeHtml, showToast } from "./dom.js";
import {
  addResultsToQueue,
  buildPipelineOverride,
  notify,
  setBusy,
  state,
} from "./state.js";

function scrollToReviewQueue() {
  const section = document.getElementById("review-section");
  if (section) {
    section.scrollIntoView({ behavior: "smooth", block: "start" });
  }
}

async function handleRunSingleSample(sampleId) {
  const sample = state.demoSamples.find((entry) => entry.sample_id === sampleId);
  const sampleTitle = sample ? sample.title : sampleId;
  try {
    setBusy(`Classifying synthetic sample "${sampleTitle}"...`);
    const result = await classifyDemoSample(sampleId, {
      debug: state.debugEnabled,
      pipelineOverride: buildPipelineOverride(),
    });
    const previewUrl = sample ? sample.preview_thumbnail_b64 : "";
    addResultsToQueue([result], [{ url: previewUrl, ownedObjectUrl: false }], "demo");
    showToast(`Classified ${result.filename} as ${result.primary_tag}`, "success");
    scrollToReviewQueue();
  } catch (err) {
    showToast(err.message || `Failed to classify demo sample ${sampleId}.`, "error");
  } finally {
    setBusy(null);
  }
}

async function handleRunAllDemoSamples() {
  try {
    setBusy("Running 3-stage pipeline on all 6 synthetic HR samples...");
    const batch = await classifyAllDemoSamples({
      debug: state.debugEnabled,
      pipelineOverride: buildPipelineOverride(),
    });
    state.batchErrors = batch.errors || [];

    const byFilename = new Map(
      state.demoSamples.map((s) => [s.filename, s.preview_thumbnail_b64]),
    );
    const previews = (batch.results || []).map((res) => ({
      url: byFilename.get(res.filename) || "",
      ownedObjectUrl: false,
    }));

    addResultsToQueue(batch.results || [], previews, "demo");
    notify();
    showToast(
      `Processed ${batch.succeeded}/${batch.total} synthetic samples (${batch.needs_review_count} flagged for review).`,
      "success",
    );
    scrollToReviewQueue();
  } catch (err) {
    showToast(err.message || "Failed to classify all synthetic samples.", "error");
  } finally {
    setBusy(null);
  }
}

export function initDemoSection() {
  const runAllBtn = document.getElementById("btn-demo-run-all");
  if (runAllBtn) {
    runAllBtn.addEventListener("click", handleRunAllDemoSamples);
  }
}

export function renderDemoGallery() {
  const section = document.getElementById("demo-section");
  const grid = document.getElementById("demo-grid");
  const runAllBtn = document.getElementById("btn-demo-run-all");
  if (!section || !grid) {
    return;
  }

  const demoEnabled = Boolean(state.health && state.health.demo_samples_enabled);
  section.classList.toggle("is-hidden", !demoEnabled);
  if (!demoEnabled) {
    grid.innerHTML = "";
    return;
  }

  if (runAllBtn) {
    runAllBtn.disabled = Boolean(state.busyMessage) || state.demoSamples.length === 0;
  }

  if (state.demoSamples.length === 0) {
    grid.innerHTML = `<p class="muted">No synthetic samples returned by backend.</p>`;
    return;
  }

  grid.innerHTML = state.demoSamples
    .map((sample) => {
      const challengeBadges = (sample.challenge_tags || [])
        .map((tag) => `<span class="badge badge-neutral">${escapeHtml(tag)}</span>`)
        .join("");

      const expectedBadge = sample.expected_needs_review
        ? `<span class="badge badge-warn">Expects: Needs Review</span>`
        : `<span class="badge badge-teal">Expects: ${escapeHtml(sample.expected_tag)}</span>`;

      return `
        <article class="demo-item">
          <div class="demo-thumb-wrap">
            <img src="${escapeHtml(sample.preview_thumbnail_b64)}" alt="${escapeHtml(sample.title)}" />
          </div>
          <div class="demo-item-body">
            <h3 class="demo-item-title">${escapeHtml(sample.title)}</h3>
            <p class="demo-item-desc">${escapeHtml(sample.description)}</p>
            <div class="chip-row">
              ${expectedBadge}
              ${challengeBadges}
            </div>
            <button
              type="button"
              class="btn btn-secondary btn-sm"
              data-demo-sample-id="${escapeHtml(sample.sample_id)}"
              ${state.busyMessage ? "disabled" : ""}
            >
              Classify Sample
            </button>
          </div>
        </article>
      `;
    })
    .join("");

  grid.querySelectorAll("button[data-demo-sample-id]").forEach((btn) => {
    btn.addEventListener("click", () => {
      handleRunSingleSample(btn.dataset.demoSampleId);
    });
  });
}
