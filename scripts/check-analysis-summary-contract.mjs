import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";

import {
  deriveMacConfidence,
  MAC_CONFIDENCE_VALUES,
  normalizeAnalysisSummaryContract,
} from "../web/lib/analysis-summary-contract.js";
import { buildMetricCoverageManifest } from "../web/lib/metric-coverage.js";
import { buildArtifactEvidenceEnvelope } from "../web/lib/artifact-evidence-envelope.js";
import { analyzeOnnxModel } from "../web/onnx.js";
import { readFile } from "node:fs/promises";
import { createHash } from "node:crypto";

assert.deepEqual(MAC_CONFIDENCE_VALUES, ["exact", "symbolic", "partial", "not_applicable"]);

for (const row of [
  { analysis: { format: "onnx", total_macs: 32, mac_assessment: { status: "assessed", compute_ops: 1, assessed_compute_ops: 1 } }, expected: "exact" },
  { analysis: { format: "tflite", total_macs: null, mac_assessment: { status: "partially_assessed", compute_ops: 1, assessed_compute_ops: 0 }, dynamic_shape_cost_contract: { total_macs_formula_status: "exact_symbolic_integer_polynomial", total_macs_formula: { expression: "32*D0" } } }, expected: "symbolic" },
  { analysis: { format: "coreml", total_macs: null, mac_assessment: { status: "partially_assessed", compute_ops: 2, assessed_compute_ops: 1 } }, expected: "partial" },
  { analysis: { format: "executorch", total_macs: 0, mac_assessment: { status: "assessed", compute_ops: 0, assessed_compute_ops: 0 } }, expected: "not_applicable" },
  { analysis: { format: "gguf" }, expected: "not_applicable" },
  { analysis: { format: "safetensors" }, expected: "not_applicable" },
]) {
  assert.equal(deriveMacConfidence(row.analysis), row.expected);
  const normalized = normalizeAnalysisSummaryContract(row.analysis);
  assert.equal(normalized.mac_confidence, row.expected);
  assert.equal(Object.hasOwn(normalized, "total_macs"), true);
  assert.equal(Object.hasOwn(normalized, "total_macs_decimal"), true);
}

for (const format of ["gguf", "safetensors", "coreml", "executorch"]) {
  const normalized = normalizeAnalysisSummaryContract({ format });
  const coverage = buildMetricCoverageManifest(normalized);
  assert.deepEqual(coverage.unregistered_analysis_object_keys, [], `${format} summary keys must have metric ownership`);
  assert.deepEqual(coverage.multiply_registered_analysis_object_keys, [], `${format} summary keys must have one owner`);
}

for (const [path, expected] of [
  ["web/samples/mnist-8.onnx", "exact"],
  ["web/samples/MNISTClassifier.mlmodel", "exact"],
  ["web/samples/tinymqa1m.Q4_0.gguf", "not_applicable"],
  ["web/samples/nanofable-1m-fp16.safetensors", "not_applicable"],
]) {
  const run = spawnSync(process.execPath, ["bin/deepbom.mjs", "audit", path, "--output-format", "json-compact", "--pointer", "/mac_confidence"], {
    cwd: process.cwd(),
    encoding: "utf8",
    maxBuffer: 64 * 1024 * 1024,
  });
  assert.equal(run.status, 0, run.stderr);
  assert.equal(JSON.parse(run.stdout).value, expected, `${path} confidence changed`);
}

console.log("Analysis summary contract verified: MAC confidence is explicit and normalized across executable graphs and weight containers.");

const bytes = await readFile("web/samples/mnist-8.onnx"), sha = createHash("sha256").update(bytes).digest("hex");
const analysis = analyzeOnnxModel(bytes, "mnist-8.onnx"); analysis.model_sha256 = sha;
const options = { filename: "mnist-8.onnx", sha256: sha };
assert(buildArtifactEvidenceEnvelope(analysis, options).capabilities.assessed.includes("static_cost"));
analysis.total_macs = null;
analysis.mac_assessment = { status: "partially_assessed", compute_ops: 3, assessed_compute_ops: 2 };
const incomplete = buildArtifactEvidenceEnvelope(analysis, options);
assert(!incomplete.capabilities.assessed.includes("static_cost"), "assessment presence does not establish complete numerical cost");
assert(incomplete.capabilities.partial.includes("static_cost"));
assert.equal(incomplete.graph.total_macs, null, "unknown cost must remain unknown");
analysis.weight_integrity = { status: "not_assessed", coverage_status: "not_assessed" };
assert(buildArtifactEvidenceEnvelope(analysis, options).capabilities.unavailable.includes("tensor_payloads"));
analysis.weight_integrity = { status: "assessed", coverage_status: "partial" };
assert(buildArtifactEvidenceEnvelope(analysis, options).capabilities.partial.includes("tensor_payloads"));
Object.defineProperty(analysis, "preprocessing_realizability", { get() { throw new Error("injected finding-construction failure"); } });
assert.throws(() => buildArtifactEvidenceEnvelope(analysis, options), /injected finding-construction failure/,
  "an internal finding failure must not produce zero defects and a successful envelope");

const {exactMacTotalDecimal}=await import('../web/lib/analysis-summary-contract.js');
const {buildReviewSummary,formatMacEvidence}=await import('../web/lib/review-summary.js');
const huge=analyzeOnnxModel(bytes,'mnist-8.onnx');huge.model_sha256=sha;
huge.total_macs=null;huge.total_macs_decimal='9007199254740993';huge.mac_assessment={status:'assessed',compute_ops:3,assessed_compute_ops:3};
delete huge.mac_confidence;
assert.equal(deriveMacConfidence(huge),'exact');
const hugeEnvelope=buildArtifactEvidenceEnvelope(huge,options);
assert(hugeEnvelope.capabilities.assessed.includes('static_cost'));
assert.equal(hugeEnvelope.graph.total_macs,null);
assert.equal(hugeEnvelope.graph.total_macs_decimal,'9007199254740993');
const {getArtifactIrContext}=await import("../web/lib/artifact-ir-context.js");
const hugeSummary=buildReviewSummary({analysis:huge,envelope:hugeEnvelope,artifactIrContext:getArtifactIrContext(huge,options)});
assert.equal(formatMacEvidence(hugeSummary.graph),'9,007,199,254,740,993 MACs');
assert.equal(exactMacTotalDecimal({total_macs:3,total_macs_decimal:'4'}),null);
assert.equal(exactMacTotalDecimal({total_macs:Number.MAX_SAFE_INTEGER+1}),null);
const explicit={status:'assumption_bound_input_shapes',projected_total_macs_decimal:'777',input_shapes:[{name:'image',shape:[4,3,224,224]}]};
const defaultBatch={status:'assumption_bound_batch_one',projected_total_macs_decimal:'123',input_shapes:[{name:'image',shape:[1,3,224,224]}]};
const copy=formatMacEvidence({total_macs:null,input_shape_projection:explicit,batch_one_projection:defaultBatch});
assert(copy.includes('777 MACs'));assert(copy.includes('[4,3,224,224]'));assert(copy.includes('ASSUMPTION_BOUND'));assert(!copy.includes('123 MACs'));
console.log('Exact large MAC totals and shared explicit-shape summary precedence passed.');
