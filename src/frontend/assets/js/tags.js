/**
 * Dynamic HR Tag Manager CRUD UI (S6-T5).
 */

import { deleteTag, fetchHealth, fetchTags, putTag } from "./api.js";
import { escapeHtml, parseKeywordList, parseLineList, showToast } from "./dom.js";
import { notify, setBusy, state } from "./state.js";

function setFormError(message = "") {
  const el = document.getElementById("tag-form-error");
  if (!el) {
    return;
  }
  if (!message) {
    el.classList.add("is-hidden");
    el.textContent = "";
    return;
  }
  el.classList.remove("is-hidden");
  el.textContent = message;
}

function populateTagForm(tagId) {
  const headingEl = document.getElementById("tag-editor-heading");
  const idInput = document.getElementById("tag-id-input");
  const nameInput = document.getElementById("tag-display-name-input");
  const keywordsInput = document.getElementById("tag-keywords-input");
  const promptsInput = document.getElementById("tag-prompts-input");
  const regexInput = document.getElementById("tag-regex-input");
  const deleteBtn = document.getElementById("btn-delete-tag");

  setFormError("");
  const existing = tagId ? state.tags[tagId] : null;
  if (!existing) {
    if (headingEl) headingEl.textContent = "Create New HR Document Tag";
    if (idInput) {
      idInput.value = "";
      idInput.readOnly = false;
    }
    if (nameInput) nameInput.value = "";
    if (keywordsInput) keywordsInput.value = "";
    if (promptsInput) promptsInput.value = "";
    if (regexInput) regexInput.value = "";
    if (deleteBtn) deleteBtn.disabled = true;
    return;
  }

  if (headingEl) headingEl.textContent = `Edit Tag: ${tagId}`;
  if (idInput) {
    idInput.value = tagId;
    idInput.readOnly = true;
  }
  if (nameInput) nameInput.value = existing.display_name || "";
  if (keywordsInput) keywordsInput.value = (existing.keywords || []).join("\n");
  if (promptsInput) promptsInput.value = (existing.visual_prompts || []).join("\n");
  if (regexInput) regexInput.value = (existing.regex_patterns || []).join("\n");
  if (deleteBtn) deleteBtn.disabled = Object.keys(state.tags).length <= 1;
}

async function refreshTagsAndHealth() {
  const [tagsData, healthData] = await Promise.all([fetchTags(), fetchHealth()]);
  state.tags = tagsData.tags || {};
  state.health = healthData;
}

async function handleSaveTag(event) {
  event.preventDefault();
  setFormError("");

  const idInput = document.getElementById("tag-id-input");
  const nameInput = document.getElementById("tag-display-name-input");
  const keywordsInput = document.getElementById("tag-keywords-input");
  const promptsInput = document.getElementById("tag-prompts-input");
  const regexInput = document.getElementById("tag-regex-input");

  const tagId = idInput ? idInput.value.trim() : "";
  const displayName = nameInput ? nameInput.value.trim() : "";
  if (!tagId || !displayName) {
    setFormError("Both Tag ID and Display Name are required.");
    return;
  }

  const payload = {
    display_name: displayName,
    keywords: parseKeywordList(keywordsInput ? keywordsInput.value : ""),
    visual_prompts: parseLineList(promptsInput ? promptsInput.value : ""),
    // Split regex patterns strictly by newline to preserve {m,n} quantifiers cleanly.
    regex_patterns: parseLineList(regexInput ? regexInput.value : ""),
  };

  try {
    setBusy(`Saving tag "${tagId}"...`);
    const saved = await putTag(tagId, payload);
    await refreshTagsAndHealth();
    state.selectedTagId = saved.tag_id;
    populateTagForm(saved.tag_id);
    notify();
    showToast(
      saved.created ? `Created HR tag "${saved.tag_id}".` : `Updated HR tag "${saved.tag_id}".`,
      "success",
    );
  } catch (err) {
    const codePrefix = err.code ? `[${err.code}] ` : "";
    setFormError(`${codePrefix}${err.message || "Failed to save tag."}`);
  } finally {
    setBusy(null);
  }
}

async function handleDeleteTag() {
  const tagId = state.selectedTagId;
  if (!tagId) {
    return;
  }
  setFormError("");
  try {
    setBusy(`Deleting tag "${tagId}"...`);
    await deleteTag(tagId);
    await refreshTagsAndHealth();
    const remainingKeys = Object.keys(state.tags);
    state.selectedTagId = remainingKeys[0] || null;
    populateTagForm(state.selectedTagId);
    notify();
    showToast(`Deleted HR tag "${tagId}".`, "info");
  } catch (err) {
    const codePrefix = err.code ? `[${err.code}] ` : "";
    setFormError(`${codePrefix}${err.message || "Failed to delete tag."}`);
  } finally {
    setBusy(null);
  }
}

export function initTagManager() {
  const newBtn = document.getElementById("btn-new-tag");
  const form = document.getElementById("tag-editor-form");
  const deleteBtn = document.getElementById("btn-delete-tag");

  if (newBtn) {
    newBtn.addEventListener("click", () => {
      state.selectedTagId = null;
      populateTagForm(null);
      renderTagManager();
    });
  }

  if (form) {
    form.addEventListener("submit", handleSaveTag);
  }

  if (deleteBtn) {
    deleteBtn.addEventListener("click", handleDeleteTag);
  }
}

export function syncInitialTagForm() {
  if (!state.selectedTagId) {
    const keys = Object.keys(state.tags);
    if (keys.length > 0) {
      state.selectedTagId = keys[0];
      populateTagForm(state.selectedTagId);
    }
  }
}

export function renderTagManager() {
  const noticeEl = document.getElementById("tags-mode-notice");
  const listEl = document.getElementById("tags-sidebar-list");

  if (noticeEl && state.health) {
    if (state.health.persist_tag_changes) {
      noticeEl.className = "alert alert-info";
      noticeEl.textContent =
        "Local Offline Mode: tag changes immediately recompile OCR & OpenCLIP embeddings and persist to tags.yaml.";
    } else {
      noticeEl.className = "alert alert-warn";
      noticeEl.textContent =
        "Public Demo Sandbox Mode: tag edits apply live in RAM for this session without mutating disk tags.yaml.";
    }
  }

  if (!listEl) {
    return;
  }

  const tagEntries = Object.entries(state.tags);
  if (tagEntries.length === 0) {
    listEl.innerHTML = `<p class="muted">No tags loaded.</p>`;
    return;
  }

  listEl.innerHTML = tagEntries
    .map(([tagId, cfg]) => {
      const selectedClass = tagId === state.selectedTagId ? "is-selected" : "";
      const kwCount = (cfg.keywords || []).length;
      const promptCount = (cfg.visual_prompts || []).length;
      const rxCount = (cfg.regex_patterns || []).length;
      return `
        <button
          type="button"
          class="tag-list-btn ${selectedClass}"
          data-select-tag-id="${escapeHtml(tagId)}"
        >
          <strong>${escapeHtml(tagId)}</strong>
          <span>${escapeHtml(cfg.display_name)}</span>
          <span>${kwCount} keywords • ${promptCount} visual prompts • ${rxCount} regex</span>
        </button>
      `;
    })
    .join("");

  listEl.querySelectorAll("button[data-select-tag-id]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.selectedTagId = btn.dataset.selectTagId;
      populateTagForm(state.selectedTagId);
      renderTagManager();
    });
  });
}
