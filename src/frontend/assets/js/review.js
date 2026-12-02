/**
 * Single & batch upload, HR review queue, manual tag override, and export actions (S6-T2 & S6-T4).
 */

import {
  classifyBatch,
  classifySingle,
  exportDocuments,
} from "./api.js";
import { downloadBlob, escapeHtml, formatPct, showToast } from "./dom.js";
import {
  addResultsToQueue,
  buildPipelineOverride,
  clearQueue,
  markItemsRamPurged,
  notify,
  setBusy,
  state,
  toggleItemReviewed,
  updateItemTag,
} from "./state.js";

async function processUploadedFiles(fileList) {
  const files = Array.from(fileList || []);
  if (files.length === 0) {
    return;
  }

  const maxBatch = state.health ? state.health.max_batch_files : 50;
  const maxMb = state.health ? state.health.max_upload_mb : 15;
  if (files.length > maxBatch) {
    showToast(
      `Selected ${files.length} files, exceeding current mode batch limit of ${maxBatch}.`,
      "error",
    );
    return;
  }

  const oversized = files.filter((f) => f.size > maxMb * 1024 * 1024);
  if (oversized.length === files.length && files.length === 1) {
    showToast(`File "${oversized[0].name}" exceeds ${maxMb} MB limit.`, "error");
    return;
  }

  const previewByName = new Map();
  for (const file of files) {
    previewByName.set(file.name, URL.createObjectURL(file));
  }

  try {
    state.batchErrors = [];
    const pipelineOverride = buildPipelineOverride();
    if (files.length === 1) {
      setBusy(`Classifying "${files[0].name}"...`);
      const singleRes = await classifySingle(files[0], {
        debug: state.debugEnabled,
        pipelineOverride,
      });
      addResultsToQueue(
        [singleRes],
        [{ url: previewByName.get(files[0].name) || "", ownedObjectUrl: true }],
        "upload",
      );
      showToast(`Classified ${singleRes.filename} as ${singleRes.primary_tag}`, "success");
    } else {
      setBusy(`Classifying batch of ${files.length} documents...`);
      const batchRes = await classifyBatch(files, {
        debug: state.debugEnabled,
        pipelineOverride,
      });
      state.batchErrors = batchRes.errors || [];
      const previews = (batchRes.results || []).map((res) => ({
        url: previewByName.get(res.filename) || "",
        ownedObjectUrl: true,
      }));
      addResultsToQueue(batchRes.results || [], previews, "upload");
      const usedUrls = new Set(previews.map((p) => p.url));
      for (const url of previewByName.values()) {
        if (!usedUrls.has(url)) {
          URL.revokeObjectURL(url);
        }
      }
      showToast(
        `Batch complete: ${batchRes.succeeded}/${batchRes.total} succeeded, ${batchRes.failed} failed.`,
        batchRes.failed > 0 ? "warn" : "success",
      );
    }
  } catch (err) {
    for (const url of previewByName.values()) {
      URL.revokeObjectURL(url);
    }
    showToast(err.message || "Classification failed.", "error");
  } finally {
    setBusy(null);
  }
}

async function handleExport() {
  if (state.queue.length === 0) {
    return;
  }

  const formatEl = document.getElementById("export-format");
  const separateReviewEl = document.getElementById("export-separate-review");
  const clearRamEl = document.getElementById("export-clear-ram");

  const format = formatEl ? formatEl.value : "zip_folders";
  const separateReviewFolder = separateReviewEl ? Boolean(separateReviewEl.checked) : true;
  const clearAfterExport = clearRamEl ? Boolean(clearRamEl.checked) : true;
  const needsBinary = format === "zip_folders" || format === "exif_zip";

  const exportable = needsBinary
    ? state.queue.filter((item) => !item.ramPurged)
    : state.queue;

  if (needsBinary && exportable.length === 0) {
    showToast(
      "All queued documents were already purged from RAM. Choose CSV summary export or re-classify documents.",
      "warn",
    );
    return;
  }

  const itemsPayload = exportable.map((item) => {
    const topPred = (item.result.predictions || [])[0];
    const reviewReasons = (item.result.metadata && item.result.metadata.review_reasons) || [];
    return {
      image_id: item.result.image_id,
      filename: item.result.filename,
      final_tag: item.finalTag,
      predicted_tag: item.result.primary_tag || item.finalTag,
      confidence: topPred ? Number(topPred.confidence) : 0.0,
      needs_review: Boolean(item.needsReview),
      manual_override: Boolean(item.manualOverride),
      review_reasons: reviewReasons,
    };
  });

  try {
    setBusy(`Building ${format.toUpperCase()} export in RAM...`);
    const { blob, filename } = await exportDocuments({
      format,
      items: itemsPayload,
      separate_review_folder: separateReviewFolder,
      clear_after_export: clearAfterExport,
    });
    downloadBlob(blob, filename);
    if (clearAfterExport) {
      markItemsRamPurged(itemsPayload.map((item) => item.image_id));
    }
    showToast(`Downloaded ${filename} (${itemsPayload.length} item(s)).`, "success");
  } catch (err) {
    showToast(err.message || "Export failed.", "error");
  } finally {
    setBusy(null);
  }
}

export function initReviewSection() {
  const dropzone = document.getElementById("dropzone");
  const fileInput = document.getElementById("file-input");
  const debugToggle = document.getElementById("toggle-debug-mode");
  const clearQueueBtn = document.getElementById("btn-clear-queue");
  const exportBtn = document.getElementById("btn-export");
  const tagFilterSelect = document.getElementById("tag-filter-select");

  if (debugToggle) {
    state.debugEnabled = Boolean(debugToggle.checked);
    debugToggle.addEventListener("change", (event) => {
      state.debugEnabled = Boolean(event.target.checked);
      notify();
    });
  }

  if (dropzone && fileInput) {
    dropzone.addEventListener("click", () => fileInput.click());
    dropzone.addEventListener("keydown", (event) => {
      if (event.key === "Enter" || event.key === " ") {
        event.preventDefault();
        fileInput.click();
      }
    });
    dropzone.addEventListener("dragover", (event) => {
      event.preventDefault();
      dropzone.classList.add("is-dragover");
    });
    dropzone.addEventListener("dragleave", () => {
      dropzone.classList.remove("is-dragover");
    });
    dropzone.addEventListener("drop", (event) => {
      event.preventDefault();
      dropzone.classList.remove("is-dragover");
      processUploadedFiles(event.dataTransfer.files);
    });
    fileInput.addEventListener("change", (event) => {
      processUploadedFiles(event.target.files);
      fileInput.value = "";
    });
  }

  document.querySelectorAll("#status-filter-pills button[data-status-filter]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.filters.status = btn.dataset.statusFilter;
      notify();
    });
  });

  if (tagFilterSelect) {
    tagFilterSelect.addEventListener("change", (event) => {
      state.filters.tag = event.target.value;
      notify();
    });
  }

  if (clearQueueBtn) {
    clearQueueBtn.addEventListener("click", () => {
      clearQueue();
      showToast("Cleared review queue list.", "info");
    });
  }

  if (exportBtn) {
    exportBtn.addEventListener("click", handleExport);
  }
}

export function renderReviewQueue() {
  const kpiTotal = document.getElementById("kpi-total");
  const kpiReady = document.getElementById("kpi-ready");
  const kpiReview = document.getElementById("kpi-review");
  const kpiOverridden = document.getElementById("kpi-overridden");
  const errorsEl = document.getElementById("batch-errors");
  const queueListEl = document.getElementById("queue-list");
  const clearQueueBtn = document.getElementById("btn-clear-queue");
  const exportBtn = document.getElementById("btn-export");
  const tagFilterSelect = document.getElementById("tag-filter-select");
  const policyHint = document.getElementById("upload-policy-hint");

  if (policyHint && state.health) {
    policyHint.textContent = `Images stay strictly in RAM — never written to disk. Mode limits: up to ${state.health.max_upload_mb} MB/file, ${state.health.max_batch_files} files/batch.`;
  }

  if (errorsEl) {
    if (state.batchErrors.length === 0) {
      errorsEl.classList.add("is-hidden");
      errorsEl.innerHTML = "";
    } else {
      errorsEl.classList.remove("is-hidden");
      const errList = state.batchErrors
        .map((e) => `<li><strong>${escapeHtml(e.filename)}</strong> [${escapeHtml(e.code)}]: ${escapeHtml(e.message)}</li>`)
        .join("");
      errorsEl.innerHTML = `<strong>Some files were skipped:</strong><ul style="margin:6px 0 0;padding-left:18px;">${errList}</ul>`;
    }
  }

  const totalCount = state.queue.length;
  const reviewCount = state.queue.filter((i) => i.needsReview).length;
  const readyCount = totalCount - reviewCount;
  const overriddenCount = state.queue.filter((i) => i.manualOverride).length;

  if (kpiTotal) kpiTotal.textContent = String(totalCount);
  if (kpiReady) kpiReady.textContent = String(readyCount);
  if (kpiReview) kpiReview.textContent = String(reviewCount);
  if (kpiOverridden) kpiOverridden.textContent = String(overriddenCount);

  if (clearQueueBtn) clearQueueBtn.disabled = totalCount === 0 || Boolean(state.busyMessage);
  if (exportBtn) exportBtn.disabled = totalCount === 0 || Boolean(state.busyMessage);

  document.querySelectorAll("#status-filter-pills button[data-status-filter]").forEach((btn) => {
    btn.classList.toggle("is-active", btn.dataset.statusFilter === state.filters.status);
  });

  if (tagFilterSelect) {
    const knownTagIds = Object.keys(state.tags);
    const queueTags = state.queue.map((i) => i.finalTag);
    const uniqueTags = Array.from(new Set([...knownTagIds, ...queueTags, "Unclassified"]));
    const currentFilter = state.filters.tag;
    tagFilterSelect.innerHTML = [
      `<option value="all" ${currentFilter === "all" ? "selected" : ""}>All Tags</option>`,
      ...uniqueTags.map(
        (tagId) => `<option value="${escapeHtml(tagId)}" ${currentFilter === tagId ? "selected" : ""}>${escapeHtml(tagId)}</option>`,
      ),
    ].join("");
  }

  if (!queueListEl) {
    return;
  }

  const filtered = state.queue.filter((item) => {
    if (state.filters.status === "needs_review" && !item.needsReview) return false;
    if (state.filters.status === "ready" && item.needsReview) return false;
    if (state.filters.status === "overridden" && !item.manualOverride) return false;
    if (state.filters.tag !== "all" && item.finalTag !== state.filters.tag) return false;
    return true;
  });

  if (filtered.length === 0) {
    queueListEl.innerHTML = `
      <div class="empty-state">
        <p>${totalCount === 0 ? "No documents classified in this session yet." : "No queued documents match the active filter."}</p>
        <p class="muted">${totalCount === 0 ? "Upload document images above or run the synthetic samples if in Demo Sandbox mode." : "Switch filter pills above to see all processed documents."}</p>
      </div>
    `;
    return;
  }

  const availableTagChoices = Array.from(
    new Set([...Object.keys(state.tags), ...state.queue.map((i) => i.finalTag), "Unclassified"]),
  );

  queueListEl.innerHTML = filtered
    .map((item) => {
      const res = item.result;
      const topPred = (res.predictions || [])[0];
      const confScore = topPred ? Number(topPred.confidence) : 0.0;
      const reviewReasons = (res.metadata && res.metadata.review_reasons) || [];
      const topReasons = topPred && topPred.reasons ? topPred.reasons.slice(0, 3) : [];

      const statusBadge = item.needsReview
        ? `<span class="badge badge-warn">Needs Review</span>`
        : item.reviewedByHuman
          ? `<span class="badge badge-teal">Verified by HR</span>`
          : `<span class="badge badge-success">Ready</span>`;

      const overrideBadge = item.manualOverride
        ? `<span class="badge badge-info">Overridden: ${escapeHtml(res.primary_tag)} → ${escapeHtml(item.finalTag)}</span>`
        : "";

      const ramBadge = item.ramPurged
        ? `<span class="badge badge-neutral">RAM Purged</span>`
        : "";

      const reviewReasonChips = reviewReasons
        .map((r) => `<span class="badge badge-warn">${escapeHtml(r)}</span>`)
        .join("");

      const tagOptions = availableTagChoices
        .map(
          (tagId) => `<option value="${escapeHtml(tagId)}" ${tagId === item.finalTag ? "selected" : ""}>${escapeHtml(tagId)}</option>`,
        )
        .join("");

      const thumbHtml = item.previewUrl
        ? `<img src="${escapeHtml(item.previewUrl)}" alt="${escapeHtml(res.filename)}" />`
        : `<span class="muted" style="font-size:0.75rem;color:#cbd5e1;">No preview</span>`;

      return `
        <article class="queue-item ${item.needsReview ? "is-needs-review" : "is-ready"}">
          <div class="queue-thumb">${thumbHtml}</div>
          <div class="queue-main">
            <div class="queue-title-row">
              <span class="queue-filename">${escapeHtml(res.filename)}</span>
              <span class="badge badge-teal">${escapeHtml(item.finalTag)}</span>
              ${statusBadge}
              ${overrideBadge}
              ${ramBadge}
            </div>

            <div class="confidence-row">
              <div class="confidence-track">
                <div class="confidence-fill ${confScore < 0.5 ? "is-low" : ""}" style="width: ${escapeHtml(formatPct(confScore))};"></div>
              </div>
              <strong>${escapeHtml(formatPct(confScore))}</strong>
              <span class="muted" style="margin:0;">Source: <code>${escapeHtml(topPred ? topPred.source : "—")}</code></span>
            </div>

            ${reviewReasonChips ? `<div class="chip-row">${reviewReasonChips}</div>` : ""}

            <ul class="reason-list">
              ${topReasons.map((r) => `<li>${escapeHtml(r)}</li>`).join("") || "<li>No explainability details returned.</li>"}
            </ul>
          </div>

          <div class="queue-actions">
            <label class="field-stack">
              <span>Manual Tag Override</span>
              <select data-override-select="${escapeHtml(item.id)}">
                ${tagOptions}
              </select>
            </label>

            <button
              type="button"
              class="btn btn-secondary btn-sm"
              data-inspect-id="${escapeHtml(item.id)}"
            >
              Inspect Pipeline (${(res.traces || []).length} traces)
            </button>

            <button
              type="button"
              class="btn btn-ghost btn-sm"
              data-toggle-review-id="${escapeHtml(item.id)}"
            >
              ${item.reviewedByHuman ? "Re-open Review Flag" : "Mark Reviewed"}
            </button>
          </div>
        </article>
      `;
    })
    .join("");

  queueListEl.querySelectorAll("select[data-override-select]").forEach((sel) => {
    sel.addEventListener("change", (event) => {
      updateItemTag(sel.dataset.overrideSelect, event.target.value);
    });
  });

  queueListEl.querySelectorAll("button[data-inspect-id]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.inspectorItemId = btn.dataset.inspectId;
      notify();
    });
  });

  queueListEl.querySelectorAll("button[data-toggle-review-id]").forEach((btn) => {
    btn.addEventListener("click", () => {
      toggleItemReviewed(btn.dataset.toggleReviewId);
    });
  });
}
