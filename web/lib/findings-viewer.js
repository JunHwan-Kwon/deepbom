import { artifactIrOperators, artifactIrValues } from "./artifact-ir-selectors.js";
import { buildArtifactEvidenceEnvelope } from "./artifact-evidence-envelope.js";
const KIND_LABELS = { artifact_defect: "Artifact defect", caution: "Caution", evidence_gap: "Evidence needed" };

// Parser findings are only a subset. Use the same register as the verdict.
export function findingsForReview(analysis, runtimeEvidence = null) {
  return buildArtifactEvidenceEnvelope(analysis, { runtimeEvidence }).findings.map(row => ({
    ...row,
    category: row.finding_kind,
    confidence: row.evidence_class,
    evidence_json_pointers: row.source_pointers,
    evidence: (row.source_pointers?.length ? row.source_pointers : ["/findings"]).map(source => ({ source, text: row.summary })),
    impact: row.interpretation || "Read the evidence and its stated limits before making a deployment decision.",
    actions: row.recommendation ? [row.recommendation] : [],
  }));
}
const EVIDENCE_PREVIEW_LIMIT = 420;
const EVIDENCE_SEGMENT_LIMIT = 3;

function evidenceTextNode(value) {
  const text = String(value ?? "");
  if (text.length <= EVIDENCE_PREVIEW_LIMIT) return document.createTextNode(text);

  const segments = text.split(/;\s+/).filter(Boolean);
  let preview = "";
  if (segments.length > EVIDENCE_SEGMENT_LIMIT) {
    preview = `${segments.slice(0, EVIDENCE_SEGMENT_LIMIT).join("; ")}; +${segments.length - EVIDENCE_SEGMENT_LIMIT} more evidence segments`;
  } else {
    const boundary = text.lastIndexOf(" ", EVIDENCE_PREVIEW_LIMIT);
    preview = `${text.slice(0, boundary > 280 ? boundary : EVIDENCE_PREVIEW_LIMIT).trim()}...`;
  }

  const fragment = document.createDocumentFragment();
  const summary = document.createElement("span");
  summary.className = "finding-evidence-preview";
  summary.textContent = preview;
  const detail = document.createElement("details");
  detail.className = "finding-evidence-detail";
  const control = document.createElement("summary");
  control.textContent = "View complete evidence";
  const full = document.createElement("p");
  full.textContent = text;
  detail.append(control, full);
  fragment.append(summary, detail);
  return fragment;
}

function appendEvidenceRow(table, source, text) {
  const tr = document.createElement("tr");
  const tdText = document.createElement("td");
  tdText.className = "ev-text";
  tdText.append(evidenceTextNode(text));
  tdText.colSpan = 2;
  const detail = document.createElement("details");
  detail.className = "finding-evidence-source";
  const label = document.createElement("summary");
  label.textContent = "View evidence paths";
  const paths = document.createElement("code");
  paths.textContent = source;
  detail.append(label, paths);
  tdText.append(detail);
  tr.append(tdText);
  table.append(tr);
}

export function renderFindings(findingsBody, analysis, { onSelectEvidence = null, onExplain = null, onCompareReference = null, runtimeEvidence = null } = {}) {
  if (!findingsBody) return;

  const findings = findingsForReview(analysis, runtimeEvidence);
  if (!findings.length) {
    const p = document.createElement("p");
    p.className = "findings-empty";
    p.textContent = "No findings were emitted by the applicable checks. Review the analysis scope before drawing conclusions.";
    findingsBody.replaceChildren(p);
    return;
  }

  const SEV_LABEL = { high: "HIGH", medium: "MED", low: "LOW", informational: "INFO" };
  const CAT_LABEL = {
    delegation: "Delegation",
    quant: "Quantization",
    memory: "Memory",
    latency: "Latency",
    input: "Input Contract",
  };

  const compact = typeof window !== "undefined" && window.matchMedia?.("(max-width: 720px)").matches;
  const cards = findings.map((f, index) => {
    const card = document.createElement("details");
    card.className = `finding-card finding-${f.severity} finding-cat-${f.category}`;
    card.dataset.findingId = f.id;
    card.dataset.findingKind = f.finding_kind;
    card.open = findingDisplayGroup(f) === "action" && (!compact || index === 0);

    // Header row: severity badge + category + title
    const hdr = document.createElement("summary");
    hdr.className = "finding-card-header";
    const sevBadge = document.createElement("span");
    sevBadge.className = `finding-sev finding-sev-${f.severity}`;
    sevBadge.textContent = SEV_LABEL[f.severity] || f.severity.toUpperCase();
    const catBadge = document.createElement("span");
    catBadge.className = "finding-cat-badge";
    catBadge.textContent = KIND_LABELS[f.finding_kind] || CAT_LABEL[f.category] || f.category;
    const title = document.createElement("h4");
    title.className = "finding-title";
    title.textContent = f.title;
    hdr.append(sevBadge, catBadge, title);
    hdr.addEventListener("click", () => onSelectEvidence?.({
      finding_id: f.id,
      report_anchor: `finding:${f.id}`,
    }));

    // Evidence table
    const evTable = document.createElement("table");
    evTable.className = "finding-evidence";
    const evidenceRows = new Map();
    for (const ev of f.evidence) {
      const sources = evidenceRows.get(ev.text) || new Set(); sources.add(ev.source); evidenceRows.set(ev.text, sources);
    }
    for (const [text, sources] of evidenceRows) {
      appendEvidenceRow(evTable, [...sources].join('\n'), text.trim() === f.title.trim() ? '' : text);
    }

    // Impact
    const impactRow = document.createElement("p");
    impactRow.className = "finding-impact";
    const impactLabel = document.createElement("strong");
    impactLabel.textContent = "Possible effect: ";
    impactRow.append(impactLabel, document.createTextNode(f.impact));

    // Actions
    const actionList = document.createElement("ul");
    actionList.className = "finding-actions";
    for (const action of f.actions) {
      const li = document.createElement("li");
      li.textContent = action;
      actionList.append(li);
    }

    const references = findingReferences(f, analysis);
    const evidenceActions = document.createElement("div");
    evidenceActions.className = "finding-evidence-actions";
    for (const opIndex of references.opIndices.slice(0, 4)) {
      const inspect = document.createElement("button");
      inspect.type = "button";
      inspect.className = "secondary-action finding-evidence-link";
      inspect.textContent = `Inspect op #${opIndex}`;
      inspect.addEventListener("click", () => onSelectEvidence?.({
        finding_id: f.id,
        op_index: opIndex,
        report_anchor: `finding:${f.id}`,
      }));
      evidenceActions.append(inspect);
    }
    for (const tensorIndex of references.tensorIndices.slice(0, 3)) {
      const inspect = document.createElement("button");
      inspect.type = "button";
      inspect.className = "secondary-action finding-evidence-link";
      inspect.textContent = `Inspect tensor T${tensorIndex}`;
      inspect.addEventListener("click", () => onSelectEvidence?.({
        finding_id: f.id,
        tensor_index: tensorIndex,
        report_anchor: `finding:${f.id}`,
      }));
      evidenceActions.append(inspect);
    }
    if (references.opIndices.length > 4 || references.tensorIndices.length > 3) {
      const remainder = document.createElement("span");
      remainder.className = "finding-evidence-remainder";
      remainder.textContent = `+${Math.max(0, references.opIndices.length - 4) + Math.max(0, references.tensorIndices.length - 3)} linked items`;
      evidenceActions.append(remainder);
    }
    if (f.id === "EA-LIN-0001" && typeof onCompareReference === "function") {
      const compare = document.createElement("button"); compare.type="button";
      compare.className="secondary-action finding-evidence-link";
      compare.textContent="Compare with a reference model"; compare.onclick=onCompareReference;
      evidenceActions.append(compare);
    }
    if (typeof onExplain === "function") {
      const why = document.createElement("button");
      why.type = "button";
      why.className = "secondary-action finding-evidence-link";
      why.textContent = "Why?";
      why.addEventListener("click", async () => onExplain(await buildFindingEvidenceExplanation(f)));
      evidenceActions.append(why);
    }

    // Footer: confidence level
    const footer = document.createElement("div");
    footer.className = "finding-footer";
    const confBadge = document.createElement("span");
    confBadge.className = `finding-confidence finding-conf-${f.confidence.replace(/\+/g, "-")}`;
    confBadge.textContent = f.confidence === "static" ? "Static only"
      : f.confidence === "static+wasm" ? "Static + WASM runtime"
      : f.confidence === "static+device" ? "Static + device benchmark"
      : f.confidence;
    footer.append(confBadge);

    const content = document.createElement("div");
    content.className = "finding-card-content";
    content.append(evTable, impactRow, actionList, evidenceActions, footer);
    card.append(hdr, content);
    return card;
  });

  // Summary line
  const summary = document.createElement("p");
  summary.className = "findings-summary";
  const highCount = findings.filter((item) => item.severity === "high").length;
  const medCount = findings.filter((item) => item.severity === "medium").length;
  const lowCount = findings.filter((item) => item.severity === "low").length;
  const infoCount = findings.filter((item) => item.severity === "informational").length;
  summary.textContent = `${findings.length} findings · ${findings.filter(f => f.finding_kind === "artifact_defect").length} artifact defects · ${findings.filter(f => f.finding_kind === "caution").length} cautions · ${findings.filter(f => f.finding_kind === "evidence_gap").length} evidence needed. Priority: ${highCount} high / ${medCount} medium / ${lowCount} low / ${infoCount} informational.`;

  const mobileActions = document.createElement("div");
  mobileActions.className = "findings-mobile-actions";
  const expandAll = document.createElement("button");
  expandAll.type = "button";
  expandAll.textContent = "Expand all";
  expandAll.addEventListener("click", () => cards.forEach((card) => { card.open = true; }));
  const collapseAll = document.createElement("button");
  collapseAll.type = "button";
  collapseAll.textContent = "Collapse all";
  collapseAll.addEventListener("click", () => cards.forEach((card) => { card.open = false; }));
  mobileActions.append(expandAll, collapseAll);

  const groups = new Map([["action", []], ["detail", []], ["context", []]]);
  cards.forEach((card, index) => groups.get(findingDisplayGroup(findings[index])).push(card));
  const order = {high:0,medium:1,low:2,informational:3};
  const action = groups.get("action");
  action.sort((a,b) => Number(b.dataset.findingKind === "artifact_defect")-Number(a.dataset.findingKind === "artifact_defect")
    || (order[findings.find(f=>f.id===a.dataset.findingId).severity]??4)-(order[findings.find(f=>f.id===b.dataset.findingId).severity]??4));
  const sections = [];
  for (const [key,label] of [["detail","Detailed numerical observations"],["context","Additional documentation and runtime evidence"]]) {
    const group=groups.get(key);if(!group.length)continue;
    const details=document.createElement("details");details.className="finding-group";details.dataset.findingGroup=key;
    const toggle=document.createElement("summary");toggle.textContent=`${label} (${group.length})`;
    details.append(toggle,...group);sections.push(details);
  }
  const explanation=document.createElement("p");explanation.className="findings-summary";
  explanation.textContent="Artifact defects and model-specific cautions appear first. Collapsed groups retain all supporting observations and external evidence needs; exports contain every finding.";
  expandAll.addEventListener("click",()=>sections.forEach(section=>section.open=true));
  collapseAll.addEventListener("click",()=>sections.forEach(section=>section.open=false));
  findingsBody.replaceChildren(summary, explanation, mobileActions, ...action, ...sections);
}

export async function buildFindingEvidenceExplanation(finding = {}) {
  const findingId = String(finding.id || finding.finding_id || "").toUpperCase();
  let catalog = null;
  if (/^EA-[A-Z][A-Z0-9_]{1,15}-\d{4}$/.test(findingId)) {
    const module = await import("./finding-rule-catalog.js");
    catalog = module.findFindingRule(findingId);
  }
  const evidenceRows = Array.isArray(finding.evidence) ? finding.evidence : [];
  const sourcePointers = [
    ...evidenceRows.map((row) => row?.source).filter(Boolean),
    ...(Array.isArray(finding.evidence_json_pointers) ? finding.evidence_json_pointers : []),
    ...(catalog?.evidence_requirements || []),
    ...(catalog?.source_reference ? [sourceReference(catalog.source_reference)] : []),
  ];
  return {
    title: finding.title || catalog?.title || findingId || "Finding explanation",
    value: `${finding.severity || finding.technical_priority || "unrated"} / ${finding.category || catalog?.category || "uncategorized"}`,
    evidence_class: finding.evidence_class || finding.evidenceClass || "NOT_ASSESSABLE",
    method: catalog
      ? `${catalog.trigger_contract} Method: ${catalog.method_reference}.`
      : "Finding assembled from the cited evidence rows and action policy.",
    formula: catalog?.default_priority_basis ? `Priority basis: ${catalog.default_priority_basis}` : null,
    source_pointers: [...new Set(sourcePointers)],
    conditions: catalog?.trigger_contract ? [catalog.trigger_contract] : [],
    limitations: [...new Set([
      finding.limitations,
      catalog?.false_positive_boundary,
    ].filter(Boolean))],
    report_pointer: `findings[id=${findingId || finding.id}]`,
  };
}

function sourceReference(reference) {
  const lines = reference.lines || (reference.line ? [reference.line] : []);
  return `${reference.path}${lines.length ? `:${lines.join(",")}` : ""}`;
}

export function findingReferences(finding, analysis) {
  const validOps = new Set((artifactIrOperators(analysis) || []).map((op) => Number(op.index)));
  const validTensors = new Set((artifactIrValues(analysis) || []).map((tensor) => Number(tensor?.index)).filter(Number.isSafeInteger));
  const opIndices = new Set();
  const tensorIndices = new Set();
  const addIndex = (target, valid, value) => {
    if (value == null || value === "") return;
    const index = Number(value);
    if (Number.isSafeInteger(index) && index >= 0 && valid.has(index)) target.add(index);
  };
  addIndex(opIndices, validOps, finding?.op_index);
  addIndex(tensorIndices, validTensors, finding?.tensor_index);
  for (const value of finding?.op_indices || []) addIndex(opIndices, validOps, value);
  for (const value of finding?.tensor_indices || []) addIndex(tensorIndices, validTensors, value);
  const evidenceText = (finding?.evidence || []).map((row) => `${row?.source || ""} ${row?.text || ""}`).join("\n");
  for (const match of evidenceText.matchAll(/(?:op(?:erator)?\s*)?#(\d+)/gi)) addIndex(opIndices, validOps, match[1]);
  for (const match of evidenceText.matchAll(/\bT(\d+)\b/g)) addIndex(tensorIndices, validTensors, match[1]);
  return {
    opIndices: [...opIndices].sort((left, right) => left - right),
    tensorIndices: [...tensorIndices].sort((left, right) => left - right),
  };
}

export function renderFindingsCalibration(findingsBody, cal) {
  if (!Number.isFinite(cal?.correction_factor)) return;
  if (!findingsBody) return;
  // Remove any existing calibration card
  findingsBody.querySelector(".finding-calibration")?.remove();

  const card = document.createElement("article");
  card.className = "finding-card finding-calibration finding-low finding-cat-latency";

  const hdr = document.createElement("div");
  hdr.className = "finding-card-header";
  const sevBadge = document.createElement("span");
  sevBadge.className = "finding-sev finding-sev-low";
  sevBadge.textContent = "INFO";
  const catBadge = document.createElement("span");
  catBadge.className = "finding-cat-badge";
  catBadge.textContent = "Latency";
  const title = document.createElement("h4");
  title.className = "finding-title";
  title.textContent = `Static vs WASM runtime: ×${cal.correction_factor.toFixed(2)} correction`;
  hdr.append(sevBadge, catBadge, title);

  const evTable = document.createElement("table");
  evTable.className = "finding-evidence";
  for (const [src, text] of [
    ["Static steady", `Roofline estimate: ${cal.static_estimate_ms.toFixed(1)} ms`],
    ["Static cold", `Steady + packing + setup: ${Number(cal.cold_start_static_estimate_ms ?? cal.static_estimate_ms).toFixed(1)} ms (${Number(cal.one_time_packing_ms || 0).toFixed(1)} ms packing; ${Number(cal.boundary_setup_ms || 0).toFixed(1)} ms unmeasured planning setup)`],
    ["WASM p50", `Measured: ${cal.measured_ms.toFixed(1)} ms`],
    ["Result", cal.interpretation],
  ]) {
    appendEvidenceRow(evTable, src, text);
  }

  const footer = document.createElement("div");
  footer.className = "finding-footer";
  const confBadge = document.createElement("span");
  confBadge.className = "finding-confidence finding-conf-static-wasm";
  confBadge.textContent = "Static + WASM runtime";
  footer.append(confBadge);

  card.append(hdr, evTable, footer);
  // Insert at top (after summary line)
  const summary = findingsBody.querySelector(".findings-summary");
  if (summary) summary.after(card);
  else findingsBody.prepend(card);
}

export function findingDisplayGroup(f) {
  if (f.finding_kind === "artifact_defect") return "action";
  if (f.finding_kind === "evidence_gap" || ["EA-IOC-0001", "EA-OUT-0001"].includes(f.id)) return "context";
  return f.severity === "informational" ? "detail" : "action";
}
