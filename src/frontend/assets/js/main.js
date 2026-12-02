/**
 * Application bootstrap, header/privacy mode shell, tab navigation, and System view (S6-T1).
 */

import {
  clearSessionRam,
  fetchDemoSamples,
  fetchHealth,
  fetchPipelineComponents,
  fetchTags,
} from "./api.js";
import { initDemoSection, renderDemoGallery } from "./demo.js";
import { escapeHtml, showToast } from "./dom.js";
import { initInspectorModal, renderInspectorModal } from "./inspector.js";
import { renderPipelineOverride } from "./pipeline.js";
import { initReviewSection, renderReviewQueue } from "./review.js";
import {
  markItemsRamPurged,
  notify,
  resetPipelineDraft,
  setBusy,
  state,
  subscribe,
} from "./state.js";
import { initTagManager, renderTagManager, syncInitialTagForm } from "./tags.js";

function renderHeaderAndTabs() {
  const modePill = document.getElementById("mode-pill");
  const modePillText = document.getElementById("mode-pill-text");
  const hdrClassifier = document.getElementById("hdr-classifier");
  const hdrTagsCount = document.getElementById("hdr-tags-count");
  const hdrRamCount = document.getElementById("hdr-ram-count");
  const busyBanner = document.getElementById("busy-banner");
  const busyBannerText = document.getElementById("busy-banner-text");

  if (state.health && modePill && modePillText) {
    if (state.health.mode === "local_offline") {
      modePill.className = "mode-pill mode-offline";
      modePillText.textContent = "Local Offline Verified • Zero Cloud Calls";
    } else {
      modePill.className = "mode-pill mode-sandbox";
      modePillText.textContent = "Demo Sandbox • Synthetic Docs Only";
    }
    if (hdrClassifier) hdrClassifier.textContent = state.health.loaded_classifier || "—";
    if (hdrTagsCount) hdrTagsCount.textContent = String(state.health.available_tags_count ?? 0);
  }

  if (hdrRamCount) {
    const activeInRam = state.queue.filter((item) => !item.ramPurged).length;
    hdrRamCount.textContent = String(activeInRam);
  }

  if (busyBanner && busyBannerText) {
    busyBanner.classList.toggle("is-hidden", !state.busyMessage);
    if (state.busyMessage) {
      busyBannerText.textContent = state.busyMessage;
    }
  }

  document.querySelectorAll(".tab-btn[data-tab]").forEach((btn) => {
    const isActive = btn.dataset.tab === state.activeTab;
    btn.classList.toggle("is-active", isActive);
    btn.setAttribute("aria-selected", isActive ? "true" : "false");
  });

  ["classify", "tags", "system"].forEach((tabName) => {
    const panel = document.getElementById(`panel-${tabName}`);
    if (panel) {
      panel.classList.toggle("is-hidden", tabName !== state.activeTab);
    }
  });
}

function renderSystemTab() {
  const healthCard = document.getElementById("system-health-card");
  const pipelineCard = document.getElementById("system-pipeline-card");

  if (healthCard) {
    if (!state.health) {
      healthCard.innerHTML = `<p class="muted">Health telemetry unavailable.</p>`;
    } else {
      const h = state.health;
      const rows = [
        ["Execution Mode", h.mode],
        ["Offline Env Verified", h.offline_verified ? "True (HF_HUB_OFFLINE=1)" : "Demo Sandbox Mode"],
        ["Loaded Classifier", h.loaded_classifier],
        ["Configured Tags Count", String(h.available_tags_count)],
        ["Demo Samples Endpoint", h.demo_samples_enabled ? "Enabled (/api/demo/*)" : "Disabled (403 Locked)"],
        ["Tag Edits Persistence", h.persist_tag_changes ? "Writes to tags.yaml" : "Ephemeral RAM Only"],
        ["Max Upload Size", `${h.max_upload_mb} MB per file`],
        ["Max Batch Files", `${h.max_batch_files} files per request`],
      ];
      healthCard.innerHTML = rows
        .map(
          ([k, v]) => `
            <div class="system-kv-row">
              <span class="muted" style="margin:0;">${escapeHtml(k)}</span>
              <strong>${escapeHtml(v)}</strong>
            </div>
          `,
        )
        .join("");
    }
  }

  if (pipelineCard) {
    if (!state.pipeline) {
      pipelineCard.innerHTML = `<p class="muted">Pipeline metadata unavailable.</p>`;
    } else {
      const p = state.pipeline;
      const enabledPreps = (p.preprocessors || [])
        .filter((s) => s.enabled)
        .map((s) => s.name)
        .join(", ");
      const enabledPosts = (p.postprocessors || [])
        .filter((s) => s.enabled)
        .map((s) => s.name)
        .join(", ");
      const rows = [
        ["Active Stage 1 Preprocessors", enabledPreps || "None"],
        ["Registered Preprocessors", (p.available_preprocessors || []).join(", ")],
        ["Active Stage 2 Classifier", p.classifier.name],
        ["Registered Classifiers", (p.available_classifiers || []).join(", ")],
        ["Active Stage 3 Post-Processors", enabledPosts || "None"],
        ["Registered Post-Processors", (p.available_postprocessors || []).join(", ")],
      ];
      pipelineCard.innerHTML = rows
        .map(
          ([k, v]) => `
            <div class="system-kv-row">
              <span class="muted" style="margin:0;">${escapeHtml(k)}</span>
              <strong><code>${escapeHtml(v)}</code></strong>
            </div>
          `,
        )
        .join("");
    }
  }
}

function renderAll() {
  renderHeaderAndTabs();
  renderDemoGallery();
  renderPipelineOverride();
  renderReviewQueue();
  renderTagManager();
  renderSystemTab();
  renderInspectorModal();
}

async function handleClearSessionRam() {
  try {
    setBusy("Purging uploaded document bytes from RAM...");
    const resp = await clearSessionRam();
    markItemsRamPurged(null);
    showToast(`Cleared ${resp.cleared_count} document(s) from RAM.`, "success");
  } catch (err) {
    showToast(err.message || "Failed to clear session RAM.", "error");
  } finally {
    setBusy(null);
  }
}

async function bootstrap() {
  initDemoSection();
  initReviewSection();
  initInspectorModal();
  initTagManager();

  document.querySelectorAll(".tab-btn[data-tab]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.activeTab = btn.dataset.tab;
      notify();
    });
  });

  const clearRamBtn = document.getElementById("btn-clear-ram");
  if (clearRamBtn) {
    clearRamBtn.addEventListener("click", handleClearSessionRam);
  }

  subscribe(renderAll);

  try {
    const [health, pipeline, tagsResp] = await Promise.all([
      fetchHealth(),
      fetchPipelineComponents(),
      fetchTags(),
    ]);
    state.health = health;
    state.pipeline = pipeline;
    state.tags = tagsResp.tags || {};
    resetPipelineDraft();
    syncInitialTagForm();

    if (health.demo_samples_enabled) {
      const demoResp = await fetchDemoSamples();
      state.demoSamples = demoResp.samples || [];
    }
    notify();
  } catch (err) {
    showToast(err.message || "Failed to connect to backend API.", "error");
  }
}

document.addEventListener("DOMContentLoaded", bootstrap);
