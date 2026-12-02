/**
 * Reactive client-side application state for classification queue, tags, and overrides.
 */

const _listeners = new Set();
let _nextQueueSeq = 1;

export const state = {
  activeTab: "classify",
  health: null,
  pipeline: null,
  pipelineDraft: null,
  tags: {},
  demoSamples: [],
  queue: [],
  batchErrors: [],
  filters: {
    status: "all",
    tag: "all",
  },
  debugEnabled: true,
  busyMessage: null,
  selectedTagId: null,
  inspectorItemId: null,
};

export function subscribe(listener) {
  _listeners.add(listener);
  return () => _listeners.delete(listener);
}

export function notify() {
  for (const listener of _listeners) {
    listener(state);
  }
}

export function setBusy(message) {
  state.busyMessage = message || null;
  notify();
}

export function resetPipelineDraft() {
  if (!state.pipeline) {
    state.pipelineDraft = null;
    notify();
    return;
  }
  const confGate = (state.pipeline.postprocessors || []).find(
    (step) => step.name === "confidence_gate",
  );
  const defaultMinConf = confGate && confGate.params && confGate.params.min_confidence !== undefined
    ? Number(confGate.params.min_confidence)
    : 0.5;

  state.pipelineDraft = {
    preprocessors: (state.pipeline.preprocessors || []).map((step) => ({
      name: step.name,
      enabled: Boolean(step.enabled),
      params: { ...(step.params || {}) },
    })),
    classifierName: state.pipeline.classifier.name,
    minConfidence: defaultMinConf,
  };
  notify();
}

export function isPipelineCustomized() {
  if (!state.pipeline || !state.pipelineDraft) {
    return false;
  }
  const origPreps = state.pipeline.preprocessors || [];
  const draftPreps = state.pipelineDraft.preprocessors || [];
  if (origPreps.length === draftPreps.length) {
    for (let i = 0; i < origPreps.length; i += 1) {
      if (Boolean(origPreps[i].enabled) !== Boolean(draftPreps[i].enabled)) {
        return true;
      }
    }
  }
  if (state.pipelineDraft.classifierName !== state.pipeline.classifier.name) {
    return true;
  }
  const confGate = (state.pipeline.postprocessors || []).find(
    (step) => step.name === "confidence_gate",
  );
  const defaultMinConf = confGate && confGate.params && confGate.params.min_confidence !== undefined
    ? Number(confGate.params.min_confidence)
    : 0.5;
  return Math.abs(Number(state.pipelineDraft.minConfidence) - defaultMinConf) > 1e-6;
}

export function buildPipelineOverride() {
  if (!isPipelineCustomized() || !state.pipeline || !state.pipelineDraft) {
    return null;
  }

  const preprocessors = state.pipelineDraft.preprocessors.map((step) => ({
    name: step.name,
    enabled: Boolean(step.enabled),
    params: { ...(step.params || {}) },
  }));

  const isDefaultClassifier =
    state.pipelineDraft.classifierName === state.pipeline.classifier.name;
  const classifier = isDefaultClassifier
    ? {
        name: state.pipeline.classifier.name,
        params: { ...(state.pipeline.classifier.params || {}) },
      }
    : {
        name: state.pipelineDraft.classifierName,
        params: {},
      };

  const postprocessors = (state.pipeline.postprocessors || []).map((step) => {
    const params = { ...(step.params || {}) };
    if (step.name === "confidence_gate") {
      params.min_confidence = Number(state.pipelineDraft.minConfidence);
    }
    return {
      name: step.name,
      enabled: Boolean(step.enabled),
      params,
    };
  });

  return { preprocessors, classifier, postprocessors };
}

function findFallbackPreviewUrl(result) {
  const traces = result.traces || [];
  for (let i = traces.length - 1; i >= 0; i -= 1) {
    if (traces[i].stage === "preprocessor" && traces[i].step_name !== "ocr_binarize" && traces[i].debug_image_b64) {
      return traces[i].debug_image_b64;
    }
  }
  return "";
}

export function addResultsToQueue(results, previewEntries = [], sourceType = "upload") {
  const newItems = [];
  for (let idx = 0; idx < results.length; idx += 1) {
    const result = results[idx];
    const previewInfo = previewEntries[idx] || {};
    const previewUrl = previewInfo.url || findFallbackPreviewUrl(result);
    const primaryTag = result.primary_tag || "Unclassified";
    newItems.push({
      id: `q-${_nextQueueSeq++}`,
      result,
      previewUrl,
      previewOwnedObjectUrl: Boolean(previewInfo.ownedObjectUrl),
      finalTag: primaryTag,
      manualOverride: false,
      needsReview: Boolean(result.needs_review),
      reviewedByHuman: false,
      ramPurged: false,
      sourceType,
    });
  }
  state.queue = [...newItems, ...state.queue];
  notify();
  return newItems;
}

export function updateItemTag(itemId, newTag) {
  const item = state.queue.find((entry) => entry.id === itemId);
  if (!item) {
    return;
  }
  const predicted = item.result.primary_tag || "Unclassified";
  item.finalTag = newTag;
  item.manualOverride = newTag !== predicted;
  if (item.manualOverride) {
    item.reviewedByHuman = true;
    item.needsReview = false;
  } else {
    item.needsReview = item.reviewedByHuman ? false : Boolean(item.result.needs_review);
  }
  notify();
}

export function toggleItemReviewed(itemId) {
  const item = state.queue.find((entry) => entry.id === itemId);
  if (!item) {
    return;
  }
  item.reviewedByHuman = !item.reviewedByHuman;
  item.needsReview = item.reviewedByHuman
    ? false
    : !item.manualOverride && Boolean(item.result.needs_review);
  notify();
}

export function markItemsRamPurged(imageIds = null) {
  const targetSet = imageIds ? new Set(imageIds) : null;
  for (const item of state.queue) {
    if (!targetSet || targetSet.has(item.result.image_id)) {
      item.ramPurged = true;
    }
  }
  notify();
}

export function clearQueue() {
  for (const item of state.queue) {
    if (item.previewOwnedObjectUrl && item.previewUrl) {
      URL.revokeObjectURL(item.previewUrl);
    }
  }
  state.queue = [];
  state.batchErrors = [];
  state.inspectorItemId = null;
  notify();
}
