/**
 * Typed HTTP client wrappers for the FastAPI HR Document Classifier backend.
 */

export class ApiRequestError extends Error {
  constructor(status, code, message, details = {}) {
    super(message || code || `HTTP ${status}`);
    this.name = "ApiRequestError";
    this.status = status;
    this.code = code || "API_ERROR";
    this.details = details || {};
  }
}

async function parseApiError(response) {
  let payload = null;
  try {
    payload = await response.json();
  } catch {
    return new ApiRequestError(
      response.status,
      "HTTP_ERROR",
      `Request failed with HTTP ${response.status}`,
      {},
    );
  }

  if (payload && payload.error && typeof payload.error === "object") {
    return new ApiRequestError(
      response.status,
      payload.error.code || "API_ERROR",
      payload.error.message || `Request failed with HTTP ${response.status}`,
      payload.error.details || {},
    );
  }

  if (payload && payload.detail !== undefined) {
    const message =
      typeof payload.detail === "string"
        ? payload.detail
        : JSON.stringify(payload.detail);
    return new ApiRequestError(response.status, "VALIDATION_ERROR", message, {});
  }

  return new ApiRequestError(
    response.status,
    "HTTP_ERROR",
    `Request failed with HTTP ${response.status}`,
    {},
  );
}

async function requestJson(url, options = {}) {
  const response = await fetch(url, options);
  if (!response.ok) {
    throw await parseApiError(response);
  }
  return response.json();
}

export function fetchHealth() {
  return requestJson("/api/health");
}

export function fetchPipelineComponents() {
  return requestJson("/api/pipeline/components");
}

export function fetchTags() {
  return requestJson("/api/tags");
}

export function putTag(tagId, payload) {
  return requestJson(`/api/tags/${encodeURIComponent(tagId)}`, {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export function deleteTag(tagId) {
  return requestJson(`/api/tags/${encodeURIComponent(tagId)}`, {
    method: "DELETE",
  });
}

export function fetchDemoSamples() {
  return requestJson("/api/demo/samples");
}

export function classifySingle(file, { debug = true, pipelineOverride = null } = {}) {
  const form = new FormData();
  form.append("file", file, file.name);
  if (pipelineOverride) {
    form.append("pipeline_override", JSON.stringify(pipelineOverride));
  }
  return requestJson(`/api/classify?debug=${debug ? "true" : "false"}`, {
    method: "POST",
    body: form,
  });
}

export function classifyBatch(files, { debug = true, pipelineOverride = null } = {}) {
  const form = new FormData();
  for (const file of files) {
    form.append("files", file, file.name);
  }
  if (pipelineOverride) {
    form.append("pipeline_override", JSON.stringify(pipelineOverride));
  }
  return requestJson(`/api/classify/batch?debug=${debug ? "true" : "false"}`, {
    method: "POST",
    body: form,
  });
}

export function classifyDemoSample(sampleId, { debug = true, pipelineOverride = null } = {}) {
  const options = { method: "POST" };
  if (pipelineOverride) {
    const form = new FormData();
    form.append("pipeline_override", JSON.stringify(pipelineOverride));
    options.body = form;
  }
  return requestJson(
    `/api/demo/classify/${encodeURIComponent(sampleId)}?debug=${debug ? "true" : "false"}`,
    options,
  );
}

export function classifyAllDemoSamples({ debug = true, pipelineOverride = null } = {}) {
  const options = { method: "POST" };
  if (pipelineOverride) {
    const form = new FormData();
    form.append("pipeline_override", JSON.stringify(pipelineOverride));
    options.body = form;
  }
  return requestJson(
    `/api/demo/classify-all?debug=${debug ? "true" : "false"}`,
    options,
  );
}

function parseContentDispositionFilename(headerValue, fallbackFormat) {
  if (headerValue) {
    const match = /filename="?([^";]+)"?/i.exec(headerValue);
    if (match && match[1]) {
      return match[1];
    }
  }
  if (fallbackFormat === "csv") {
    return "hr_classification_summary.csv";
  }
  if (fallbackFormat === "exif_zip") {
    return "hr_documents_exif_tagged.zip";
  }
  return "hr_documents_sorted.zip";
}

export async function exportDocuments(payload) {
  const response = await fetch("/api/export", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!response.ok) {
    throw await parseApiError(response);
  }
  const blob = await response.blob();
  const filename = parseContentDispositionFilename(
    response.headers.get("Content-Disposition"),
    payload.format,
  );
  return { blob, filename };
}

export function clearSessionRam() {
  return requestJson("/api/session/clear", { method: "DELETE" });
}
