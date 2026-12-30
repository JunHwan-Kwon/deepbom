import {formatNumber, formatPercent as pct, formatUs} from './format.js';
import { artifactIrOperators } from "./artifact-ir-selectors.js";
import { buildGraphDiffSnapshot } from "./artifact-diff.js";

// Local IndexedDB snapshots retain identity, contracts, static estimates and
// optional runtime observations, never model bytes or full tensors. The key
// is sha256+target; comparisons and report exports use these saved snapshots.

const DB_NAME = "deepbom-local-reports";
const DB_VERSION = 1;
const STORE = "snapshots";
const SETTINGS_KEY = "deepbom.local-report-settings.v1";
const DEFAULT_SETTINGS = Object.freeze({ enabled: false, retentionDays: 90, maxSnapshots: 50 });
const retention = value => [0, 30, 90, 365].includes(value) ? value : DEFAULT_SETTINGS.retentionDays;

export function readReportHistorySettings(storage = null) {
  try {
    const parsed = JSON.parse((storage || globalThis.localStorage)?.getItem(SETTINGS_KEY) || "{}");
    const retentionDays = retention(parsed.retentionDays);
    return { enabled: parsed.enabled === true, retentionDays, maxSnapshots: DEFAULT_SETTINGS.maxSnapshots };
  } catch {
    return { ...DEFAULT_SETTINGS };
  }
}

export function writeReportHistorySettings(settings, storage = null) {
  const normalized = {
    enabled: settings?.enabled === true,
    retentionDays: retention(settings?.retentionDays),
    maxSnapshots: DEFAULT_SETTINGS.maxSnapshots,
  };
  try { (storage || globalThis.localStorage)?.setItem(SETTINGS_KEY, JSON.stringify(normalized)); } catch { /* local storage unavailable */ }
  return normalized;
}

function openDb() {
  return new Promise((resolve, reject) => {
    const req = indexedDB.open(DB_NAME, DB_VERSION);
    req.onupgradeneeded = () => {
      const db = req.result;
      if (!db.objectStoreNames.contains(STORE)) {
        const store = db.createObjectStore(STORE, { keyPath: "id" });
        store.createIndex("sha256", "sha256", { unique: false });
        store.createIndex("updatedAt", "updatedAt", { unique: false });
      }
    };
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  });
}

// Read-modify-write stays in one transaction, including concurrent tabs.
async function tx(mode, request, update) {
  const db = await openDb();
  try {
    return await new Promise((resolve, reject) => {
      const t = db.transaction(STORE, mode), store = t.objectStore(STORE);
      let value, failure;
      t.oncomplete = () => resolve(value);
      t.onabort = t.onerror = () => reject(failure || t.error || new Error("Local history transaction aborted."));
      try {
        const req = request(store);
        req.onsuccess = () => {
          try { value = update ? update(store, req.result) : req.result; }
          catch (error) { failure = error; t.abort(); }
        };
      } catch (error) { failure = error; t.abort(); }
    });
  } finally { db.close(); }
}

function updateSnapshot(id, update) {
  return tx("readwrite", s => s.get(id), (s, entry) => {
    const updated = update(entry);
    if (updated) s.put(updated);
    return updated;
  });
}

// ── Snapshot builder (compact; no weights, no full tensor list) ──────────────

export function buildAuditSnapshot(analysis, { analyzerVersion = "", rulepackVersion = "", runtimeBenchmarkResults = [], sha256 = "", reportMarkdown = "" } = {}) {
  if (!analysis) return null;
  const ops = artifactIrOperators(analysis) || [];
  const costAssessed = op => (
    op.bottleneck_assessment_status !== "not_assessed"
    && [op.bottleneck_total_us, op.bottleneck_packing_us, op.bottleneck_break_us]
      .every((value) => value != null && Number.isFinite(Number(value)))
  );
  const costsAssessed = ops.length > 0 && ops.every(costAssessed);
  const delegateAssessed = analysis.format === "tflite" && ops.length > 0 && ops.every(op => Number.isSafeInteger(op.xnnpack_chain_id));
  const totalColdStartUs = costsAssessed ? ops.reduce((s, op) => s + Number(op.bottleneck_total_us), 0) : null;
  const totalPackingUs = costsAssessed ? ops.reduce((s, op) => s + Number(op.bottleneck_packing_us), 0) : null;
  const totalBoundarySetupUs = costsAssessed ? ops.reduce((s, op) => s + Number(op.bottleneck_break_us), 0) : null;
  const totalSteadyUs = costsAssessed ? Math.max(0, totalColdStartUs - totalPackingUs - totalBoundarySetupUs) : null;
  const hotspots = [...ops]
    .map((op) => ({
      op,
      steadyUs: !costAssessed(op)
        ? null
        : Math.max(0, Number(op.bottleneck_total_us) - Number(op.bottleneck_packing_us) - Number(op.bottleneck_break_us)),
    }))
    .filter((row) => Number.isFinite(row.steadyUs) && row.steadyUs > 0)
    .sort((a, b) => b.steadyUs - a.steadyUs || Number(a.op.index) - Number(b.op.index))
    .slice(0, 10)
    .map(({ op, steadyUs }) => ({
      index: op.index, name: op.name,
      est_us: Number(steadyUs.toFixed(2)),
      cold_start_est_us: Number(Number(op.bottleneck_total_us || 0).toFixed(2)),
      macs: op.macs || 0,
      dominant: op.bottleneck_dominant || "",
    }));
  const contract = (tensors) => (tensors || []).map((t) => `${t.dtype || "?"}[${(t.shape || []).join("x")}]`);
  return {
    // The WASM payload's model_sha256 is empty until the async browser hash
    // completes — callers must pass the resolved hash explicitly.
    sha256: sha256 || analysis.model_sha256 || "",
    filename: analysis.filename || "",
    format: analysis.format || "",
    fileSize: analysis.file_size || 0,
    modelLineageId: analysis.model_lineage_id || "",
    previousArtifactSha256: analysis.previous_artifact_sha256 || "",
    derivationManifestId: analysis.derivation_manifest_id || "",
    target: analysis.target_profile?.id || "",
    targetLabel: analysis.target_profile?.label || analysis.target_profile?.id || "",
    analyzerVersion,
    rulepackVersion,
    operatorCount: analysis.operator_count ?? ops.length,
    tensorCount: analysis.tensor_count || 0,
    totalMacs: analysis.total_macs ?? null,
    modeledCostStatus: costsAssessed ? "assessed" : "not_assessed",
    modeledCostReason: costsAssessed ? null : "required shape, dtype, or target cost inputs are unavailable",
    totalEstUs: costsAssessed ? Number(totalSteadyUs.toFixed(1)) : null,
    totalColdStartEstUs: costsAssessed ? Number(totalColdStartUs.toFixed(1)) : null,
    totalPackingUs: costsAssessed ? Number(totalPackingUs.toFixed(1)) : null,
    totalBoundarySetupUs: costsAssessed ? Number(totalBoundarySetupUs.toFixed(1)) : null,
    opHistogram: (analysis.histogram || []).map((h) => ({ name: h.name, count: h.count })),
    inputContract: contract(analysis.inputs),
    outputContract: contract(analysis.outputs),
    quant: {
      quantizedTensors: analysis.quantized_tensors || 0,
      perChannelTensors: analysis.per_channel_tensors || 0,
      quantComputeMacPercent: analysis.quantization_status?.quantized_compute_mac_percent == null
        ? null
        : Number(analysis.quantization_status.quantized_compute_mac_percent),
      quantHoles: analysis.quant_hole_count || (analysis.quant_holes || []).length || 0,
      classification: analysis.quantization_status?.classification || "",
    },
    delegation: {
      delegatedOps: delegateAssessed ? ops.filter(op => op.xnnpack_chain_id >= 0).length : null,
      chainBreaks: delegateAssessed ? analysis.xnnpack_chain_breaks ?? null : null,
      effectiveChainBreaks: delegateAssessed ? analysis.xnnpack_effective_chain_breaks ?? null : null,
      chains: delegateAssessed ? analysis.xnnpack_chains?.length ?? null : null,
      delegatedMacPercent: delegateAssessed ? analysis.delegated_mac_percent ?? null : null,
    },
    hotspots,
    runtime: (runtimeBenchmarkResults || []).map((r) => ({
      backend: r.backend || r.label || "?",
      p50_ms: r.p50_ms ?? r.p50 ?? null,
      mean_ms: r.mean_ms ?? r.mean ?? null,
    })),
    graphDiff: buildGraphDiffSnapshot(analysis),
    // Full raw static-audit report body (ungated markdown) so "Reopen" shows a
    // real report without the original model. Weights are never included.
    reportMarkdown,
  };
}

export function updateSnapshotNote(id, userNote) {
  return updateSnapshot(id, entry => entry && {
    ...entry, userNote: String(userNote || "").slice(0, 500), updatedAt: new Date().toISOString(),
  });
}

export async function saveAuditSnapshot(snapshot) {
  if (!snapshot?.sha256) return null;
  const id = `${snapshot.sha256}:${snapshot.target}`;
  return updateSnapshot(id, existing => ({
    ...snapshot, id,
    createdAt: existing?.createdAt || new Date().toISOString(),
    updatedAt: new Date().toISOString(),
    runCount: (existing?.runCount || 0) + 1,
    artifacts: existing?.artifacts || [],
    userNote: existing?.userNote || "",
  }));
}

export function recordReportArtifact(sha256, target, artifact) {
  return updateSnapshot(`${sha256}:${target}`, entry => entry && {
    ...entry,
    artifacts: [...(entry.artifacts || []), { ...artifact, at: new Date().toISOString() }].slice(-20),
    updatedAt: new Date().toISOString(),
  });
}

export async function listSnapshots() {
  const all = await tx("readonly", s => s.getAll());
  return all.sort((a, b) => (b.updatedAt || "").localeCompare(a.updatedAt || ""));
}

export function deleteSnapshot(id) {
  return tx("readwrite", s => s.delete(id));
}

export function pruneAuditSnapshots(settings = readReportHistorySettings()) {
  return tx("readwrite", s => s.getAll(), (s, all) => {
    const cutoff = settings.retentionDays > 0 ? Date.now() - settings.retentionDays * 86400000 : null;
    const ordered = all.sort((a, b) => (b.updatedAt || "").localeCompare(a.updatedAt || ""));
    const remove = ordered.filter((entry, index) => {
      const date = Date.parse(entry.updatedAt || entry.createdAt || "");
      return (cutoff != null && (!Number.isFinite(date) || date < cutoff)) || index >= settings.maxSnapshots;
    });
    for (const entry of remove) s.delete(entry.id);
    return remove.length;
  });
}

// ── Version-comparison diff engine (pure functions, testable in Node) ────────

export function diffHistograms(histA = [], histB = []) {
  const names = new Set([...histA.map((h) => h.name), ...histB.map((h) => h.name)]);
  const rows = [];
  for (const name of [...names].sort()) {
    const a = histA.find((h) => h.name === name)?.count || 0;
    const b = histB.find((h) => h.name === name)?.count || 0;
    if (a !== b) rows.push({ name, a, b, delta: b - a });
  }
  return rows;
}

export function diffContracts(listA = [], listB = []) {
  const max = Math.max(listA.length, listB.length);
  const rows = [];
  for (let i = 0; i < max; i++) {
    if ((listA[i] || "(none)") !== (listB[i] || "(none)")) {
      rows.push({ slot: i, a: listA[i] || "(none)", b: listB[i] || "(none)" });
    }
  }
  return rows;
}

export function diffHotspots(hotA = [], hotB = []) {
  const byName = (list) => {
    const m = new Map();
    for (const h of list) m.set(`#${h.index} ${h.name}`, h);
    return m;
  };
  const a = byName(hotA), b = byName(hotB);
  const keys = new Set([...a.keys(), ...b.keys()]);
  const rows = [];
  for (const key of keys) {
    const ha = a.get(key), hb = b.get(key);
    if (!ha) rows.push({ op: key, change: `entered top-10 (${hb.est_us} µs)` });
    else if (!hb) rows.push({ op: key, change: `left top-10 (was ${ha.est_us} µs)` });
    else if (Math.abs(ha.est_us - hb.est_us) > Math.max(0.5, ha.est_us * 0.05)) {
      rows.push({ op: key, change: `${ha.est_us} → ${hb.est_us} µs (${hb.est_us > ha.est_us ? "+" : ""}${(hb.est_us - ha.est_us).toFixed(1)})` });
    }
  }
  return rows;
}

export function buildComparisonReport(a, b) {
  const lines = [];
  const same = Boolean(a.sha256) && a.sha256 === b.sha256;
  lines.push(`# DEEPBOM Artifact Version Comparison`);
  lines.push("");
  lines.push(`**Evidence level: Static comparison of stored audit snapshots** — values are static estimates from each audit run, not measurements.`);
  lines.push("");
  lines.push(`| Field | A | B |`);
  lines.push(`|---|---|---|`);
  lines.push(`| Filename | ${a.filename} | ${b.filename} |`);
  lines.push(`| SHA-256 | \`${a.sha256.slice(0, 16)}…\` | \`${b.sha256.slice(0, 16)}…\` |`);
  lines.push(`| Artifact identity | ${same ? "**identical bytes**" : "**different artifacts**"} | |`);
  lines.push(`| Audited | ${a.updatedAt || a.createdAt || "-"} | ${b.updatedAt || b.createdAt || "-"} |`);
  lines.push(`| Target profile | ${a.target} | ${b.target} |`);
  lines.push(`| Analyzer / rulepack | ${a.analyzerVersion} / ${a.rulepackVersion} | ${b.analyzerVersion} / ${b.rulepackVersion} |`);
  lines.push(`| File size | ${formatNumber(a.fileSize)} B | ${formatNumber(b.fileSize)} B |`);
  lines.push("");

  lines.push(`## Operator Diff`);
  lines.push(`Ops: ${a.operatorCount} → ${b.operatorCount} (${b.operatorCount - a.operatorCount >= 0 ? "+" : ""}${b.operatorCount - a.operatorCount})`);
  const hist = diffHistograms(a.opHistogram, b.opHistogram);
  if (hist.length) {
    lines.push("");
    lines.push(`| Op family | A | B | Δ |`);
    lines.push(`|---|---|---|---|`);
    for (const row of hist.slice(0, 20)) lines.push(`| ${row.name} | ${row.a} | ${row.b} | ${row.delta > 0 ? "+" : ""}${row.delta} |`);
  } else {
    lines.push(`No op-family count changes.`);
  }
  lines.push("");

  lines.push(`## Tensor Contract Diff`);
  const inDiff = diffContracts(a.inputContract, b.inputContract);
  const outDiff = diffContracts(a.outputContract, b.outputContract);
  if (!a.inputContract.length && !a.outputContract.length && !b.inputContract.length && !b.outputContract.length) lines.push("No input/output contract was retained in either snapshot.");
  else if (!inDiff.length && !outDiff.length) lines.push(`Input/output contracts are identical (${a.inputContract.join(", ")} → ${a.outputContract.join(", ")}).`);
  for (const row of inDiff) lines.push(`- input[${row.slot}]: ${row.a} → ${row.b}`);
  for (const row of outDiff) lines.push(`- output[${row.slot}]: ${row.a} → ${row.b}`);
  lines.push("");

  lines.push(`## Quantization Coverage Diff`);
  lines.push(`| Metric | A | B |`);
  lines.push(`|---|---|---|`);
  lines.push(`| Quantized tensors | ${a.quant.quantizedTensors}/${a.tensorCount} | ${b.quant.quantizedTensors}/${b.tensorCount} |`);
  lines.push(`| Per-channel tensors | ${a.quant.perChannelTensors} | ${b.quant.perChannelTensors} |`);
  lines.push(`| Quantized compute MACs | ${pct(a.quant.quantComputeMacPercent)} | ${pct(b.quant.quantComputeMacPercent)} |`);
  lines.push(`| Quant holes | ${a.quant.quantHoles} | ${b.quant.quantHoles} |`);
  lines.push(`| Classification | ${a.quant.classification || "-"} | ${b.quant.classification || "-"} |`);
  lines.push("");

  lines.push(`## Predicted TFLite XNNPACK segment diff`);
  lines.push(`| Metric | A | B |`, `|---|---|---|`);
  for (const [label,key,format=formatNumber] of [
    ["Conditionally delegatable ops","delegatedOps"], ["Chains","chains"],
    ["Compute-adjacent predicted boundaries","effectiveChainBreaks"],
    ["Conditionally delegatable MACs","delegatedMacPercent",pct],
  ]) {
    const cell = snapshot => {
      const value = snapshot.format === "tflite" ? snapshot.delegation[key] : null;
      return format(value) + (key === "delegatedOps" && value != null ? `/${snapshot.operatorCount}` : "");
    };
    lines.push(`| ${label} | ${cell(a)} | ${cell(b)} |`);
  }
  lines.push("");

  lines.push(`## Static Hotspot Diff`);
  lines.push(`Steady-state est. time: ${formatUs(a.totalEstUs)} → ${formatUs(b.totalEstUs)} (heuristic static estimate)`);
  lines.push(`Cold-start est. time: ${formatUs(a.totalColdStartEstUs ?? a.totalEstUs)} → ${formatUs(b.totalColdStartEstUs ?? b.totalEstUs)} (includes one-time packing)`);
  const comparable = a.totalEstUs != null && b.totalEstUs != null && ["target", "analyzerVersion", "rulepackVersion"].every(key => a[key] && a[key] === b[key]);
  const hot = comparable ? diffHotspots(a.hotspots, b.hotspots) : [];
  if (!comparable) lines.push("Hotspots are not comparable: costs must be assessed under the same target, analyzer and rulepack.");
  else if (hot.length) {
    for (const row of hot.slice(0, 12)) lines.push(`- ${row.op}: ${row.change}`);
  } else {
    lines.push(`Top-10 static hotspots unchanged within tolerance.`);
  }
  lines.push("");

  lines.push(`## Runtime Regression Diff`);
  if (a.runtime.length && b.runtime.length) {
    lines.push(`| Backend | A p50 | B p50 |`);
    lines.push(`|---|---|---|`);
    const backends = new Set([...a.runtime.map((r) => r.backend), ...b.runtime.map((r) => r.backend)]);
    for (const backend of backends) {
      const ra = a.runtime.find((r) => r.backend === backend);
      const rb = b.runtime.find((r) => r.backend === backend);
      lines.push(`| ${backend} | ${ra?.p50_ms != null ? `${ra.p50_ms} ms` : "not run"} | ${rb?.p50_ms != null ? `${rb.p50_ms} ms` : "not run"} |`);
    }
  } else {
    lines.push(`Not comparable: browser runtime benchmark was ${a.runtime.length ? "" : "not run for A"}${!a.runtime.length && !b.runtime.length ? " and " : ""}${b.runtime.length ? "" : "not run for B"}.`);
  }
  lines.push("");
  return lines.join("\n");
}
