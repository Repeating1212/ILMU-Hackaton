/**
 * Pure DOM, escaping, parsing, toast, and binary download utilities.
 */

const _HTML_ESCAPE_MAP = {
  "&": "&amp;",
  "<": "&lt;",
  ">": "&gt;",
  '"': "&quot;",
  "'": "&#39;",
};

export function escapeHtml(value) {
  if (value === null || value === undefined) {
    return "";
  }
  return String(value).replace(/[&<>"']/g, (ch) => _HTML_ESCAPE_MAP[ch]);
}

export function formatPct(score) {
  const num = Number(score);
  if (!Number.isFinite(num)) {
    return "0%";
  }
  return `${Math.round(Math.max(0, Math.min(1, num)) * 100)}%`;
}

export function formatMs(ms) {
  const num = Number(ms);
  if (!Number.isFinite(num)) {
    return "0 ms";
  }
  return `${num.toFixed(num >= 100 ? 0 : 1)} ms`;
}

export function parseKeywordList(text) {
  return String(text || "")
    .split(/[\r\n,]+/)
    .map((item) => item.trim())
    .filter(Boolean);
}

export function parseLineList(text) {
  return String(text || "")
    .split(/\r?\n/)
    .map((item) => item.trim())
    .filter(Boolean);
}

export function showToast(message, variant = "info", durationMs = 4200) {
  const container = document.getElementById("toast-container");
  if (!container) {
    return;
  }
  const el = document.createElement("div");
  el.className = `toast toast-${variant}`;
  el.textContent = String(message || "");
  container.appendChild(el);
  window.setTimeout(() => {
    el.remove();
  }, durationMs);
}

export function downloadBlob(blob, filename) {
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = filename || "hr_export";
  document.body.appendChild(anchor);
  anchor.click();
  anchor.remove();
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
}
