import { auditTabApplicability } from "./evidence-applicability.js";
import { deriveMacConfidence, exactMacTotalDecimal } from "./analysis-summary-contract.js";
import { shellToken } from "./shell-command.js";
import { ANALYZER_SEMANTIC_VERSION } from "./app-config.js";

export const REVIEW_SUMMARY_SCHEMA = "deepbom.review_summary.v1";
const FINDING_KINDS = Object.freeze(["artifact_defect", "caution", "evidence_gap"]);

export function buildReviewSummary({ analysis = {}, envelope, artifactIrContext = null } = {}) {
  if (envelope?.schema !== "deepbom.artifact_evidence_envelope.v1") {
    throw new Error("Review summary requires a canonical artifact evidence envelope.");
  }
  const findings = Array.isArray(envelope.findings) ? envelope.findings : [];
  const grouped = Object.fromEntries(FINDING_KINDS.map((kind) => [kind, findings.filter((row) => row.finding_kind === kind)]));
  const applicability = auditTabApplicability(envelope.identity?.format, analysis);
  const applicabilityCounts = { applicable: 0, not_applicable: 0, not_assessable: 0, not_assessed_yet: 0 };
  for (const row of Object.values(applicability)) {
    applicabilityCounts[row.applicability_status] = (applicabilityCounts[row.applicability_status] || 0) + 1;
  }
  const capabilities = envelope.capabilities || {};
  const result = {
    schema: REVIEW_SUMMARY_SCHEMA,
    artifact: {
      filename: envelope.identity?.filename || null,
      format: envelope.identity?.format || null,
      sha256: envelope.identity?.sha256 || null,
      byte_length: envelope.identity?.byte_length ?? null,
      artifact_ir_sha256: artifactIrContext?.artifact_ir?.artifact_ir_sha256 || analysis?.artifact_ir?.artifact_ir_sha256 || null,
    },
    verdict: {
      artifact_defect_count: grouped.artifact_defect.length,
      caution_count: grouped.caution.length,
      evidence_needed_count: grouped.evidence_gap.length,
      status: grouped.artifact_defect.length ? "artifact_defects_observed" : "no_artifact_defect_observed",
      scope: "This verdict covers only the applicable static checks and separately identifies evidence that the artifact cannot supply.",
    },
    findings: {
      artifact_defects: compactFindings(grouped.artifact_defect),
      cautions: compactFindings(grouped.caution),
      evidence_needed: compactFindings(grouped.evidence_gap),
    },
    graph: {
      operator_count: envelope.graph?.operator_count ?? null,
      tensor_count: envelope.graph?.tensor_count ?? null,
      total_macs: envelope.graph?.total_macs ?? null,
      ...(envelope.graph?.total_macs_decimal != null ? {total_macs_decimal: envelope.graph.total_macs_decimal} : {}),
      mac_confidence: envelope.graph?.mac_confidence || deriveMacConfidence(analysis),
      mac_assessment_status: envelope.graph?.mac_assessment_status || null,
      ...(envelope.graph?.batch_one_projection ? { batch_one_projection: envelope.graph.batch_one_projection } : {}),
      ...(envelope.graph?.input_shape_projection ? { input_shape_projection: envelope.graph.input_shape_projection } : {}),
    },
    storage: buildStorageSummary(analysis, envelope.identity?.format),
    quantization: {
      classification: analysis?.quantization_status?.classification || null,
      max_risk: analysis?.quantization_status?.max_quantization_risk || "none",
      max_risk_op_index: analysis?.quantization_status?.max_quantization_risk_op_index ?? null,
      max_risk_op_name: analysis?.quantization_status?.max_quantization_risk_op_name || null,
      max_risk_detail: analysis?.quantization_status?.max_quantization_risk_detail || null,
    },
    coverage: {
      assessed: Array.isArray(capabilities.assessed) ? capabilities.assessed.length : 0,
      partial: Array.isArray(capabilities.partial) ? capabilities.partial.length : 0,
      unavailable: Array.isArray(capabilities.unavailable) ? capabilities.unavailable.length : 0,
      // Retained for v1 consumers; unavailable also includes unselected analyses.
      needs_external_evidence: Array.isArray(capabilities.unavailable) ? capabilities.unavailable.length : 0,
      declared: Number(capabilities?.conservation?.declared || 0),
      applicability: applicabilityCounts,
    },
    target: {
      id: analysis?.target_profile?.id || analysis?.cpu_cost_target_binding?.profile_id || null,
      label: analysis?.target_profile?.label || null,
      binding_source: analysis?.cpu_cost_target_binding?.binding_source || analysis?.target_binding_source || null,
    },
    rulepack: {
      version: analysis?.rulepack_version || analysis?.target_profile?.source_rulepack_version || null,
      sha256: analysis?.rulepack_sha256 || analysis?.target_profile?.source_rulepack_sha256 || null,
    },
    reproduction: buildReproductionCommand(envelope, analysis),
    applicability,
    next_actions: nextActions(grouped),
    evidence_envelope_sha256: envelope.envelope_sha256,
  };
  validateReviewSummary(result);
  return result;
}

export function validateReviewSummary(summary) {
  const errors = [];
  if (summary?.schema !== REVIEW_SUMMARY_SCHEMA) errors.push("schema_mismatch");
  if (!summary?.artifact?.sha256) errors.push("artifact_sha256_missing");
  if (!summary?.artifact?.artifact_ir_sha256) errors.push("artifact_ir_sha256_missing");
  const count = (key) => Number(summary?.verdict?.[key]);
  if (count("artifact_defect_count") !== (summary?.findings?.artifact_defects || []).length) errors.push("artifact_defect_count_mismatch");
  if (count("caution_count") !== (summary?.findings?.cautions || []).length) errors.push("caution_count_mismatch");
  if (count("evidence_needed_count") !== (summary?.findings?.evidence_needed || []).length) errors.push("evidence_needed_count_mismatch");
  const coverage = summary?.coverage;
  if (coverage) {
    const unavailable = coverage.unavailable ?? coverage.needs_external_evidence;
    if (![coverage.assessed, coverage.partial, unavailable, coverage.declared].every(value => Number.isSafeInteger(value) && value >= 0)
        || coverage.assessed + coverage.partial + unavailable !== coverage.declared) errors.push("capability_coverage_count_mismatch");
    if (coverage.unavailable != null && coverage.needs_external_evidence != null
        && coverage.unavailable !== coverage.needs_external_evidence) errors.push("capability_coverage_alias_mismatch");
  }
  if (summary?.graph?.total_macs != null && !Number.isFinite(Number(summary.graph.total_macs))) errors.push("graph_total_macs_invalid");
  if (!["exact", "symbolic", "partial", "not_applicable"].includes(summary?.graph?.mac_confidence)) errors.push("graph_mac_confidence_invalid");
  if (!summary?.quantization || typeof summary.quantization.max_risk !== "string") errors.push("quantization_summary_missing");
  if (summary?.reproduction?.schema !== "deepbom.reproduction_command.v1"
    || !Array.isArray(summary.reproduction.argv)
    || summary.reproduction.argv.length < 6
    || summary.reproduction.expected_sha256 !== summary?.artifact?.sha256) {
    errors.push("reproduction_command_invalid");
  }
  if (summary?.storage) {
    if (!Number.isSafeInteger(summary.storage.tensor_count) || summary.storage.tensor_count < 0) errors.push("storage_tensor_count_invalid");
    if (!Number.isSafeInteger(summary.storage.declared_tensor_bytes) || summary.storage.declared_tensor_bytes < 0) errors.push("storage_byte_count_invalid");
    if (!Array.isArray(summary.storage.encodings) || summary.storage.encodings.length > 32) errors.push("storage_encodings_invalid");
  }
  if (errors.length) throw new Error(`Invalid review summary: ${errors.join(", ")}`);
  return { valid: true, errors: [] };
}

function buildReproductionCommand(envelope, analysis) {
  const filename = envelope.identity?.filename || "artifact";
  const target = analysis?.target_profile?.id || analysis?.cpu_cost_target_binding?.profile_id || null;
  // Hosted updates can precede npm publication. Pin the same-version release
  // archive, which is published before deploying the corresponding website.
  const packageSource = `https://github.com/JunHwan-Kwon/deepbom/releases/download/channels-v${ANALYZER_SEMANTIC_VERSION}/deepbom-${ANALYZER_SEMANTIC_VERSION}.tgz`;
  const argv = ["-y", packageSource, "audit", "<artifact-path>"];
  if (target) argv.push("--target", target);
  argv.push("--expected-sha256", envelope.identity?.sha256 || "", "--summary");
  return {
    schema: "deepbom.reproduction_command.v1",
    executable: "npx",
    argv,
    package_version: ANALYZER_SEMANTIC_VERSION,
    package_source: packageSource,
    artifact_filename: filename,
    expected_sha256: envelope.identity?.sha256 || null,
    shell_command: ["npx", ...argv].map(shellToken).join(" "),
    boundary: "POSIX shell example: replace <artifact-path> with the quoted local path. Programmatic callers should pass argv directly. The expected SHA-256 prevents analyzing different bytes under the same filename.",
  };
}

function buildStorageSummary(analysis, format) {
  if (!['gguf', 'safetensors'].includes(String(format || '').toLowerCase())) return null;
  const summary = analysis?.tensor_storage_summary || {};
  const safeTensors = analysis?.safetensors || {};
  const integrity = analysis?.tensor_numerical_integrity || {};
  return {
    schema: "deepbom.review_storage_summary.v1",
    container_kind: analysis?.artifact_bundle?.kind || `${format}_single_file`,
    tensor_count: Number.isSafeInteger(summary.tensor_count) ? summary.tensor_count : Number(analysis?.tensor_count || 0),
    declared_tensor_bytes: Number.isSafeInteger(summary.byte_length) ? summary.byte_length : Number(analysis?.tensor_inventory?.total_declared_tensor_bytes || 0),
    unknown_byte_length_tensor_count: Number(summary.unknown_byte_length_tensor_count || 0),
    encodings: (summary.encodings || []).slice(0, 32).map((row) => ({
      dtype: row.dtype,
      tensor_count: row.tensor_count,
      byte_length: row.byte_length,
      unknown_byte_length_tensor_count: Number(row.unknown_byte_length_tensor_count || 0),
    })),
    encoding_count: Number(summary.encoding_count || 0),
    shard_count: format === "safetensors" ? Number(safeTensors.shard_count || 1) : 1,
    index_binding_status: format === "safetensors" ? safeTensors.index_binding_status || "not_required_single_file" : "not_applicable",
    numerical_integrity_status: integrity.status || "not_assessed",
    assessed_tensor_count: Number(integrity.assessed_tensor_count || 0),
    quantization_contract_status: format === "safetensors"
      ? safeTensors.quantization_contract?.status || "not_assessed"
      : analysis?.quantization_status?.status || "not_assessed",
    evidence_class: "OBSERVED/DERIVED",
    boundary: "This bounded projection reports serialized storage and integrity coverage; it does not infer an executable graph, runtime placement, model quality, or task accuracy.",
  };
}

function compactFindings(findings) {
  return findings.map((row) => ({
    id: row.id,
    title: row.title,
    severity: row.severity,
    evidence_class: row.evidence_class,
    source_pointers: row.source_pointers || [],
    recommendation: row.recommendation || null,
    ...(Number.isSafeInteger(row.affected_tensor_count) ? { affected_tensor_count: row.affected_tensor_count } : {}),
    ...(Number.isSafeInteger(row.assessed_tensor_count) ? { assessed_tensor_count: row.assessed_tensor_count } : {}),
    ...(Array.isArray(row.affected_tensors) ? { affected_tensors: row.affected_tensors } : {}),
    ...(typeof row.affected_tensors_truncated === "boolean" ? { affected_tensors_truncated: row.affected_tensors_truncated } : {}),
  }));
}

function nextActions(grouped) {
  const actions = [];
  if (grouped.artifact_defect.length) actions.push({ action: "review_artifact_defects", command_hint: "--section findings" });
  if (grouped.caution.length) actions.push({ action: "review_cautions", command_hint: "--section findings" });
  if (grouped.evidence_gap.length) actions.push({ action: "supply_external_evidence", command_hint: "Use the relevant runtime, lineage, or build-evidence import option." });
  actions.push({ action: "open_complete_evidence", command_hint: "--output-format json" });
  return actions;
}

// CLI, browser and local MCP human summaries use one cost/assumption contract.
export function formatMacEvidence(graph={}) {
  const decimal=exactMacTotalDecimal(graph);
  if(decimal!==null)return `${BigInt(decimal).toLocaleString("en-US")} MACs`;
  const scenario=graph.input_shape_projection||graph.batch_one_projection;
  if(["assumption_bound_batch_one","assumption_bound_input_shapes"].includes(scenario?.status)
    && /^(0|[1-9][0-9]*)$/.test(scenario.projected_total_macs_decimal||"")) {
    return `${BigInt(scenario.projected_total_macs_decimal).toLocaleString("en-US")} MACs under input-shape assumptions; inputs ${JSON.stringify(scenario.input_shapes)} (ASSUMPTION_BOUND)`;
  }
  return `MACs require shape/operation evidence${scenario?.reason?`: ${scenario.reason}`:""}`;
}

// One headline across browser, CLI and MCP human summaries.
export function reviewSummaryHeadline(summary) {
  const high = Object.values(summary.findings || {}).flat().filter(row => ["high", "critical"].includes(row.severity)).length;
  const defects = summary.verdict.artifact_defect_count;
  return `${defects} artifact defect${defects === 1 ? "" : "s"}${high ? ` · ${high} high-priority finding${high === 1 ? "" : "s"} to review` : summary.verdict.caution_count || summary.verdict.evidence_needed_count ? " · review findings and evidence gaps" : " observed in the applicable checks"}`;
}
