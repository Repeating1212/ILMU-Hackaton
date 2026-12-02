/**
 * Visual OpenCV 3-stage pipeline trace inspector modal (S6-T3).
 */

import { escapeHtml, formatMs, formatPct } from "./dom.js";
import { notify, state } from "./state.js";

function closeInspector() {
  if (!state.inspectorItemId) {
    return;
  }
  state.inspectorItemId = null;
  notify();
}

function buildTelemetryCards(result, totalMs) {
  const meta = result.metadata || {};
  const weights = meta.ensemble_weights || null;
  const glareBefore = meta.glare_pixels_before ?? "—";
  const glareAfter = meta.glare_pixels_after ?? "—";

  const items = [
    { label: "Total Pipeline Latency", value: formatMs(totalMs) },
    {
      label: "Blur Score / Blurry",
      value: meta.blur_score !== undefined
        ? `${Number(meta.blur_score).toFixed(1)} (${meta.is_blurry ? "Blurry" : "Sharp"})`
        : "—",
    },
    {
      label: "EXIF Orientation",
      value: meta.exif_orientation !== undefined
        ? `Tag ${meta.exif_orientation} (${meta.exif_oriented ? "Rotated" : "Normal"})`
        : "—",
    },
    {
      label: "Document Auto-Crop",
      value: `${meta.doc_cropped ? "Cropped" : "Kept"} (${meta.doc_crop_reason || "—"})`,
    },
    {
      label: "Deskew Angle",
      value: meta.deskew_angle_deg !== undefined ? `${meta.deskew_angle_deg}°` : "—",
    },
    {
      label: "Glare Pixels (Before → After)",
      value: `${glareBefore} → ${glareAfter}`,
    },
    {
      label: "OCR View & Chars",
      value: meta.ocr_char_count !== undefined
        ? `${meta.ocr_char_count} chars (${meta.ocr_view_used || "ocr"})`
        : "—",
    },
    {
      label: "Ensemble Weights",
      value: weights ? `OCR ${weights.ocr ?? 0} / Visual ${weights.visual ?? 0}` : "Single Engine",
    },
    {
      label: "Confidence Margin",
      value: meta.confidence_margin !== undefined
        ? Number(meta.confidence_margin).toFixed(3)
        : "—",
    },
  ];

  return items
    .map(
      (entry) => `
        <div class="telemetry-item">
          <span>${escapeHtml(entry.label)}</span>
          <strong>${escapeHtml(entry.value)}</strong>
        </div>
      `,
    )
    .join("");
}

export function initInspectorModal() {
  const modal = document.getElementById("inspector-modal");
  const closeBtn = document.getElementById("btn-close-inspector");

  if (closeBtn) {
    closeBtn.addEventListener("click", closeInspector);
  }

  if (modal) {
    modal.addEventListener("click", (event) => {
      if (event.target === modal) {
        closeInspector();
      }
    });
  }

  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape" && state.inspectorItemId) {
      closeInspector();
    }
  });
}

export function renderInspectorModal() {
  const modal = document.getElementById("inspector-modal");
  const titleEl = document.getElementById("inspector-title");
  const bodyEl = document.getElementById("inspector-body");
  if (!modal || !titleEl || !bodyEl) {
    return;
  }

  if (!state.inspectorItemId) {
    modal.classList.add("is-hidden");
    return;
  }

  const item = state.queue.find((entry) => entry.id === state.inspectorItemId);
  if (!item) {
    modal.classList.add("is-hidden");
    state.inspectorItemId = null;
    return;
  }

  modal.classList.remove("is-hidden");
  const res = item.result;
  const traces = res.traces || [];
  const prepTraces = traces.filter((t) => t.stage === "preprocessor");
  const totalMs = traces.reduce((acc, t) => acc + Number(t.duration_ms || 0), 0);
  const topPred = (res.predictions || [])[0];
  const reviewReasons = (res.metadata && res.metadata.review_reasons) || [];

  titleEl.textContent = `${res.filename} — ${item.finalTag}`;

  const prepCardsHtml = prepTraces.length
    ? prepTraces
        .map((trace, idx) => {
          const isOcrView = trace.step_name === "ocr_binarize";
          const imgHtml = trace.debug_image_b64
            ? `<img src="${escapeHtml(trace.debug_image_b64)}" alt="${escapeHtml(trace.step_name)} debug preview" />`
            : `<span class="muted" style="padding:12px;text-align:center;">Thumbnail not captured (enable Debug Mode)</span>`;
          const parallelBadge = isOcrView
            ? `<span class="badge badge-info">Parallel OCR View — current_rgb color preserved</span>`
            : `<span class="badge badge-teal">Color RGB Branch</span>`;

          return `
            <article class="trace-card">
              <div class="trace-img-wrap">${imgHtml}</div>
              <div class="trace-meta">
                <div class="trace-head">
                  <strong>${idx + 1}. <code>${escapeHtml(trace.step_name)}</code></strong>
                  <span class="badge badge-neutral">${escapeHtml(formatMs(trace.duration_ms))}</span>
                </div>
                ${parallelBadge}
              </div>
            </article>
          `;
        })
        .join("")
    : `<p class="muted">No Stage 1 preprocessor traces recorded.</p>`;

  const predRowsHtml = (res.predictions || [])
    .map((pred) => {
      const reasonsHtml = (pred.reasons || [])
        .map((r) => `<li>${escapeHtml(r)}</li>`)
        .join("");
      return `
        <tr>
          <td>
            <strong>${escapeHtml(pred.tag)}</strong>
            ${pred.display_name ? `<div class="muted" style="margin-top:0;">${escapeHtml(pred.display_name)}</div>` : ""}
          </td>
          <td>
            <strong>${escapeHtml(formatPct(pred.confidence))}</strong>
            <div class="confidence-track" style="width:110px;margin-top:4px;">
              <div class="confidence-fill ${pred.confidence < 0.5 ? "is-low" : ""}" style="width:${escapeHtml(formatPct(pred.confidence))};"></div>
            </div>
          </td>
          <td><code>${escapeHtml(pred.source)}</code></td>
          <td><ul class="reason-list">${reasonsHtml || "<li>No reason string recorded</li>"}</ul></td>
        </tr>
      `;
    })
    .join("");

  const reviewBannerHtml = item.needsReview || reviewReasons.length > 0
    ? `
      <div class="alert alert-warn">
        <strong>Stage 3 Confidence Gate:</strong>
        ${item.needsReview ? "Flagged for HR human review." : "Originally flagged, now overridden/reviewed."}
        ${reviewReasons.length ? ` Reasons: ${reviewReasons.map((r) => `<code>${escapeHtml(r)}</code>`).join(", ")}` : ""}
      </div>
    `
    : `<div class="alert alert-info"><strong>Stage 3 Confidence Gate:</strong> Auto-ready (high confidence and sharp quality).</div>`;

  bodyEl.innerHTML = `
    <div class="chip-row">
      <span class="badge badge-teal">Predicted: ${escapeHtml(res.primary_tag)}</span>
      <span class="badge ${item.manualOverride ? "badge-info" : "badge-neutral"}">
        Final Export Tag: ${escapeHtml(item.finalTag)}${item.manualOverride ? " (Manual Override)" : ""}
      </span>
      <span class="badge badge-neutral">Top Confidence: ${escapeHtml(topPred ? formatPct(topPred.confidence) : "—")}</span>
      <span class="badge badge-neutral">Image ID: <code>${escapeHtml(res.image_id)}</code></span>
    </div>

    ${reviewBannerHtml}

    <section>
      <h3 style="margin:0 0 10px;">Pipeline Quality &amp; Preprocessing Telemetry</h3>
      <div class="telemetry-grid">
        ${buildTelemetryCards(res, totalMs)}
      </div>
    </section>

    <section>
      <h3 style="margin:0 0 10px;">Stage 1 — OpenCV Modular Preprocessors Filmstrip (${prepTraces.length} steps)</h3>
      <div class="filmstrip-grid">
        ${prepCardsHtml}
      </div>
    </section>

    <section>
      <h3 style="margin:0 0 10px;">Stage 2 — Zero-Training-Data Classifier Ranked Predictions</h3>
      <table class="predictions-table">
        <thead>
          <tr>
            <th>HR Tag</th>
            <th>Confidence</th>
            <th>Source</th>
            <th>PDPA-Safe Explainability Reasons</th>
          </tr>
        </thead>
        <tbody>
          ${predRowsHtml || '<tr><td colspan="4" class="muted">No predictions returned.</td></tr>'}
        </tbody>
      </table>
    </section>
  `;
}
