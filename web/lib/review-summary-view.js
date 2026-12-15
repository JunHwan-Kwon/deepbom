import {formatMacEvidence} from "./review-summary.js";
const COUNT_FIELDS = Object.freeze([
  ["artifact_defect_count", "Artifact defects", "defect"],
  ["caution_count", "Cautions", "caution"],
  ["evidence_needed_count", "Evidence needed", "evidence"],
]);

export function renderReviewSummary(root, summary) {
  if (!root) return;
  if (!summary) {
    root.hidden = true;
    root.replaceChildren();
    return;
  }

  const doc = root.ownerDocument;
  const heading = doc.createElement("header");
  heading.className = "review-summary-head";
  const titleWrap = doc.createElement("div");
  const eyebrow = doc.createElement("span");
  eyebrow.textContent = "Static review result";
  const title = doc.createElement("h2");
  const high = Object.values(summary.findings || {}).flat().filter(row => ["high", "critical"].includes(row.severity)).length;
  const defects = summary.verdict.artifact_defect_count;
  title.textContent = `${defects} artifact defect${defects === 1 ? "" : "s"}${high ? ` · ${high} high-priority finding${high === 1 ? "" : "s"} to review` : summary.verdict.caution_count || summary.verdict.evidence_needed_count ? " · review findings and evidence gaps" : " observed in the applicable checks"}`;
  const scope = doc.createElement("p");
  scope.textContent = summary.verdict.scope;
  titleWrap.append(eyebrow, title, scope);
  const identity = doc.createElement("code");
  identity.textContent = shortDigest(summary.artifact.sha256);
  identity.title = summary.artifact.sha256;
  heading.append(titleWrap, identity);

  const counts = doc.createElement("div");
  counts.className = "review-summary-counts";
  counts.setAttribute("aria-label", "Review verdict counts");
  for (const [field, label, tone] of COUNT_FIELDS) {
    const item = doc.createElement("div");
    item.dataset.tone = tone;
    item.dataset.count = String(summary.verdict[field]);
    const value = doc.createElement("strong");
    value.textContent = String(summary.verdict[field]);
    const caption = doc.createElement("span");
    caption.textContent = label;
    item.append(value, caption);
    counts.append(item);
  }

  const coverage = doc.createElement("p");
  coverage.className = "review-summary-coverage";
  coverage.textContent = `${storageCopy(summary)} ${graphCopy(summary)} ${coverageCopy(summary)} ${targetCopy(summary)}`.replace(/\s+/g, " ").trim();

  const actions = doc.createElement("div");
  actions.className = "review-summary-actions";
  actions.append(
    actionButton(doc, "Inspect another model", "replace"),
    actionButton(doc, "Download BOM", "bom"),
    actionButton(doc, "Compare with a reference", "lineage"),
    actionButton(doc, "Review findings", "findings"),
    actionButton(doc, "Open report", "report"),
    actionButton(doc, "Why these counts?", "explain"),
  );

  const reproduction = reproductionBlock(doc, summary.reproduction);

  root.replaceChildren(heading, counts, coverage, actions, reproduction);
  root.hidden = false;
}

export function bindReviewSummaryActions(root, handlers = {}) {
  root?.addEventListener("click", (event) => {
    const button = event.target.closest("[data-review-summary-action]");
    if (!button || !root.contains(button)) return;
    handlers[button.dataset.reviewSummaryAction]?.();
  });
}

function actionButton(doc, label, action) {
  const button = doc.createElement("button");
  button.type = "button";
  button.className = "secondary-action";
  button.dataset.reviewSummaryAction = action;
  button.textContent = label;
  return button;
}

function reproductionBlock(doc, reproduction) {
  const section = doc.createElement("details");
  section.className = "review-summary-reproduction";
  const toggle=doc.createElement("summary");toggle.textContent="Reproduce this analysis";section.append(toggle);
  const text = doc.createElement("div");
  const label = doc.createElement("span");
  label.textContent = "Reproduce with a local AI agent or terminal";
  const command = doc.createElement("code");
  command.textContent = reproduction?.shell_command || "Reproduction command unavailable";
  text.append(label, command);
  const copy = doc.createElement("button");
  copy.type = "button";
  copy.className = "secondary-action";
  copy.textContent = "Copy command";
  copy.disabled = !reproduction?.shell_command;
  copy.addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(reproduction.shell_command);
      copy.textContent = "Copied";
      setTimeout(() => { copy.textContent = "Copy command"; }, 1400);
    } catch {
      copy.textContent = "Copy unavailable";
    }
  });
  section.append(text, copy);
  return section;
}

function targetCopy(summary) {
  const target = summary.target?.label || summary.target?.id;
  const binding = summary.target?.binding_source;
  if (!target) return "No target-specific cost profile was applied.";
  return `Target cost profile: ${target}${["default", "default_assumption"].includes(binding) ? " (default assumption)" : " (selected assumption)"}. Shared by ONNX and TFLite; this is not a detected device. Change the target above if needed.`;
}

// 셋은 evidence capability 의 상태 분포다. 세는 대상을 문장에 남겨 두어야
// "10 assessed, 2 partial, 1 need" 처럼 잘려 보이지 않는다.
function coverageCopy(summary) {
  const coverage = summary.coverage || {};
  const assessed = Number(coverage.assessed || 0);
  const partial = Number(coverage.partial || 0);
  const external = Number(coverage.unavailable ?? coverage.needs_external_evidence ?? 0);
  const total = assessed + partial + external;
  if (!total) return "";
  const parts = [`${assessed} assessed`];
  if (partial) parts.push(`${partial} partial`);
  parts.push(`${external} unavailable in this analysis`);
  return `Evidence capabilities: ${total} in scope — ${parts.join(", ")}.`;
}

function graphCopy(summary) {
  const graph = summary.graph || {};
  if (graph.operator_count == null && graph.mac_confidence === "not_applicable") return "Executable graph: not serialized by this artifact format.";
  if (graph.operator_count == null && graph.tensor_count == null) return "";
  const macs = formatMacEvidence(graph);
  return `Graph: ${graph.operator_count ?? "unknown"} operators, ${graph.tensor_count ?? "unknown"} tensors, ${macs}.`;
}

function storageCopy(summary) {
  const storage = summary.storage;
  if (!storage) return "";
  const encoded = storage.encodings.map((row) => `${row.dtype} ${row.tensor_count}`).join(", ") || "no dtype rows";
  const bytes = storage.unknown_byte_length_tensor_count > 0
    ? `${formatBytes(storage.declared_tensor_bytes)} known subtotal; ${storage.unknown_byte_length_tensor_count} tensor byte length(s) unknown`
    : formatBytes(storage.declared_tensor_bytes);
  return `Serialized storage: ${storage.tensor_count} tensors, ${bytes}, ${encoded}; integrity ${storage.numerical_integrity_status}.`;
}

function formatBytes(value) {
  const bytes = Number(value);
  if (!Number.isFinite(bytes)) return "unknown size";
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 ** 2) return `${(bytes / 1024).toFixed(1)} KiB`;
  return `${(bytes / 1024 ** 2).toFixed(1)} MiB`;
}

function shortDigest(value) {
  const digest = String(value || "");
  return digest.length > 16 ? `sha256:${digest.slice(0, 12)}...${digest.slice(-4)}` : digest;
}
