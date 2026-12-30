import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { readFile, rm, writeFile, mkdtemp, mkdir, symlink, readdir } from "node:fs/promises";
import path from "node:path";
import { spawnSync } from "node:child_process";
import { fileURLToPath } from "node:url";

import AjvDraft04 from "ajv-draft-04";
import addFormats from "ajv-formats";

import {
  buildCliCapabilities,
  buildSarifDocument,
  evaluateDefectGate,
  evaluateFindingPolicy,
  evaluateGatePolicyProfile,
  renderCliError,
  resolveGenerationTimestamp,
  writeOutputAtomically,
  assertOutputPreservesInputs,
} from "../bin/deepbom-automation.mjs";
import { EVIDENCE_CONTRACT } from "../bin/deepbom-public-contract-versions.mjs";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const scratch = path.join(root, ".local-validation", "cli-automation");
const schemaPath = path.join(root, "reference", "sarif", "2.1.0", "sarif-schema-2.1.0.json");
const expectedSchemaSha256 = "c3b4bb2d6093897483348925aaa73af03b3e3f4bd4ca38cef26dcb4212a2682e";
const version = JSON.parse(await readFile(path.join(root, "package.json"), "utf8")).version;

await rm(scratch, { recursive: true, force: true });

const capabilities = buildCliCapabilities(version, {
  defaultTarget: "android_mid_a55",
  deltaTargets: ["android_mid_a55", "rpi4_a72"],
});
assert.equal(capabilities.schema, "deepbom.cli_capabilities.v1");
assert.deepEqual(capabilities.commands.find((row) => row.name === "audit").outputs,
  ["summary", "envelope", "json", "json-compact", "cyclonedx", "spdx", "spdx-3.0.1", "sarif"]);
assert.equal(capabilities.default_audit_output, "summary");
assert.deepEqual(capabilities.output_contracts.summary, {
  media_type: "text/plain; charset=utf-8",
  derived_from: "deepbom.review_summary.v1",
  stability: "bounded_human_projection",
});
assert.deepEqual(capabilities.output_contracts.analysis.compatibility_alias_for, ["json", "json-compact"]);
assert.equal(capabilities.inputs.symbolic_stdin, false);
assert.equal(capabilities.automation.atomic_file_output, true);
assert.deepEqual(capabilities.automation.builtin_policy_profiles.map((row) => row.id), ["engineering", "regulatory"]);
assert.equal(capabilities.exit_codes[2].includes("policy"), true);
assert.deepEqual(capabilities.commands.find((row) => row.name === "accelerator collect nvidia").outputs,
  ["deepbom.accelerator_profile.v1"]);
assert.equal(capabilities.inputs.remote_sources.huggingface, "full_commit_required");
assert.equal(capabilities.inputs.remote_sources.remote_code_execution, false);
assert.equal(capabilities.commands.find((row) => row.name === "graph").outputs.includes("deepbom.graph_ir.v1"), true);
assert.equal(capabilities.commands.find((row) => row.name === "graph").outputs.includes("deepbom.artifact_ir.v2"), true);
assert.deepEqual(capabilities.commands.find((row) => row.name === "placement").outputs,
  ["deepbom.placement_comparison.v1"]);
assert.equal(capabilities.commands.find((row) => row.name === "diff").outputs[0], "summary");
assert.deepEqual(capabilities.commands.find((row) => row.name === "integrate").targets, ["codex", "claude-code", "generic"]);
assert.equal(capabilities.accelerator_profiles.imports.litert_qualcomm_compiler_dispatch_evidence,
  "deepbom.litert_qualcomm_compiler_dispatch_evidence.v1");

const syntheticEnvelope = {
  schema: "deepbom.artifact_evidence_envelope.v1",
  identity: {
    filename: "fixture model.onnx",
    format: "onnx",
    sha256: "a".repeat(64),
    byte_length: 1024,
  },
  findings: [
    {
      id: "EA-TEST-0001",
      title: "High test finding",
      severity: "high",
      status: "open",
      evidence_class: "DERIVED",
      finding_kind: "artifact_defect",
      summary: "A deterministic high-severity fixture.",
      interpretation: "Synthetic test only.",
      recommendation: "Review the fixture.",
      source_pointers: ["/graph/operator_count"],
      rule_id: "deepbom.test.high.v1",
    },
    {
      id: "EA-TEST-0002",
      title: "Low test finding",
      severity: "low",
      status: "open",
      evidence_class: "OBSERVED",
      finding_kind: "evidence_gap",
      summary: "A deterministic low-severity fixture.",
      interpretation: null,
      recommendation: null,
      source_pointers: [],
      rule_id: "deepbom.test.low.v1",
    },
  ],
  envelope_sha256: "b".repeat(64),
  evidence_boundary: "Synthetic automation fixture.",
};

const pass = evaluateFindingPolicy(syntheticEnvelope, "none");
assert.equal(pass.status, "pass");
assert.equal(pass.finding_count, 2);
const blockHigh = evaluateFindingPolicy(syntheticEnvelope, "high");
assert.equal(blockHigh.status, "block");
assert.deepEqual(blockHigh.blocking_finding_ids, ["EA-TEST-0001"]);
const blockLow = evaluateFindingPolicy(syntheticEnvelope, "low");
assert.equal(blockLow.blocking_finding_count, 2);
const defectGate = evaluateDefectGate(syntheticEnvelope);
assert.equal(defectGate.status, "block");
assert.deepEqual(defectGate.blocking_finding_ids, ["EA-TEST-0001"]);
const engineeringGate = evaluateGatePolicyProfile(syntheticEnvelope, "engineering");
assert.deepEqual(engineeringGate.blocking_finding_ids, ["EA-TEST-0001"]);
const regulatoryGate = evaluateGatePolicyProfile(syntheticEnvelope, "regulatory");
assert.deepEqual(regulatoryGate.blocking_finding_ids, ["EA-TEST-0001", "EA-TEST-0002"]);
assert.match(regulatoryGate.interpretation_boundary, /does not determine legal compliance/);

const sarif = buildSarifDocument(syntheticEnvelope, { version, policyResult: blockHigh });
assert.equal(sarif.runs[0].tool.driver.version, version);
assert.equal(sarif.version, "2.1.0");
assert.equal(sarif.runs[0].tool.driver.rules.length, syntheticEnvelope.findings.length);
assert.equal(sarif.runs[0].results.length, syntheticEnvelope.findings.length);
assert.equal(sarif.runs[0].results[0].level, "error");
assert.equal(sarif.runs[0].results[1].level, "note");
assert.equal(sarif.runs[0].artifacts[0].location.uri, "fixture%20model.onnx");
assert.match(sarif.runs[0].results[0].partialFingerprints["deepbomFinding/v1"], /^[a-f0-9]{64}$/);
assert.equal(sarif.runs[0].results[1].properties.deepbomFindingKind, "evidence_gap");

const schemaBytes = await readFile(schemaPath);
assert.equal(createHash("sha256").update(schemaBytes).digest("hex"), expectedSchemaSha256,
  "The offline OASIS SARIF schema must remain source-pinned.");
const sarifSchema = JSON.parse(schemaBytes.toString("utf8"));
const ajv = new AjvDraft04({ allErrors: true, strict: false });
addFormats(ajv);
const validateSarif = ajv.compile(sarifSchema);
assert.equal(validateSarif(sarif), true, JSON.stringify(validateSarif.errors));
for (const kind of ["artifact_defect", "caution", "evidence_gap"]) {
  const result = buildSarifDocument({ ...syntheticEnvelope, findings: [{ ...syntheticEnvelope.findings[0], finding_kind: kind }] }, { version });
  const level = { artifact_defect: "error", caution: "warning", evidence_gap: "note" }[kind];
  assert.equal(result.runs[0].results[0].level, level);
  assert.equal(result.runs[0].tool.driver.rules[0].defaultConfiguration.level, level);
  assert.equal(result.runs[0].results[0].properties.deepbomSeverity, "high", "source severity is preserved separately from SARIF level");
  assert.equal(validateSarif(result), true, JSON.stringify(validateSarif.errors));
}


assert.equal(resolveGenerationTimestamp("2026-08-30T00:00:00Z"), "2026-08-30T00:00:00.000Z");
assert.equal(resolveGenerationTimestamp("", { SOURCE_DATE_EPOCH: "0" }), "1970-01-01T00:00:00.000Z");
assert.throws(() => resolveGenerationTimestamp("", { SOURCE_DATE_EPOCH: "1.5" }), /non-negative integer/);

const atomicPath = path.join(scratch, "nested", "result.json");
await writeOutputAtomically(atomicPath, "first\n", { noClobber: true });
assert.equal(await readFile(atomicPath, "utf8"), "first\n");
await assert.rejects(writeOutputAtomically(atomicPath, "second\n", { noClobber: true }), /already exists/);
assert.equal(await readFile(atomicPath, "utf8"), "first\n", "no-clobber must preserve the existing bytes");
await writeOutputAtomically(atomicPath, "second\n");
assert.equal(await readFile(atomicPath, "utf8"), "second\n");

const structuredError = JSON.parse(renderCliError(new Error("No such file or directory"), ["--error-format", "json"]));
assert.equal(structuredError.schema, "deepbom.cli_error.v1");
assert.equal(structuredError.code, "input_unavailable");

const capabilityRun = run(["capabilities", "--compact"]);
assert.equal(JSON.parse(capabilityRun.stdout).schema, "deepbom.cli_capabilities.v1");
const helpRun = run(["--help"]);
assert.doesNotMatch(helpRun.stdout, /perspective|CycloneDX 2\.0|working group|pull request/i);

const selfTest = JSON.parse(run(["self-test", "--compact"]).stdout);
assert.equal(selfTest.schema, "deepbom.cli_self_test.v1");
assert.equal(selfTest.status, "pass");
assert.equal(selfTest.checks.every((row) => row.status === "pass"), true);
const ruleIndex = JSON.parse(run(["explain-rule", "--list", "--compact"]).stdout);
assert.equal(ruleIndex.schema, "deepbom.rule_explanation_index.v1");
assert.equal(ruleIndex.rules.some((row) => row.rule_id === "onnx.conv.output-shape"), true);

const onnxPath = "web/samples/mnist-8.onnx";
const envelopeRun = run(["audit", onnxPath, "--format", "envelope", "--compact"], {
  env: { ...process.env, SOURCE_DATE_EPOCH: "0" },
});
const envelope = JSON.parse(envelopeRun.stdout);
assert.equal(envelope.schema, "deepbom.artifact_evidence_envelope.v1");
for (const field of EVIDENCE_CONTRACT.required_top_level_fields) {
  assert.equal(Object.hasOwn(envelope, field), true, `Evidence envelope is missing required v1 field: ${field}`);
}
assert.equal(envelope.generated_at, "1970-01-01T00:00:00.000Z");
assert.match(envelope.envelope_sha256, /^[a-f0-9]{64}$/);
assert.equal(envelope.findings.every((finding) => ["artifact_defect", "caution", "evidence_gap"].includes(finding.finding_kind)), true);

const sectionIndex = JSON.parse(run(["audit", onnxPath, "--list-sections", "--compact"]).stdout);
assert.equal(sectionIndex.schema, "deepbom.analysis_sections.v1");
assert.equal(sectionIndex.sections.includes("summary"), true);
assert.equal(sectionIndex.sections.includes("findings"), true);
const summarySelection = JSON.parse(run(["audit", onnxPath, "--section", "summary", "--compact"], {
  env: { ...process.env, SOURCE_DATE_EPOCH: "0" },
}).stdout);
assert.equal(summarySelection.schema, "deepbom.analysis_selection.v1");
assert.equal(summarySelection.sections.summary.schema, "deepbom.review_summary.v1");
assert.equal(summarySelection.sections.summary.evidence_envelope_sha256, envelope.envelope_sha256);
assert.equal(summarySelection.sections.summary.reproduction.schema, "deepbom.reproduction_command.v1");
assert.equal(summarySelection.sections.summary.reproduction.expected_sha256, summarySelection.artifact.sha256);
assert.match(summarySelection.sections.summary.reproduction.shell_command, /npx -y https:\/\/github\.com\/JunHwan-Kwon\/deepbom\/releases\/download\/channels-v(\d+\.\d+\.\d+)\/deepbom-\1\.tgz audit/);
assert.match(summarySelection.sections.summary.reproduction.shell_command, /--expected-sha256 [a-f0-9]{64} --summary$/);
const pointerSelection = JSON.parse(run(["audit", onnxPath, "--pointer", "/format", "--compact"]).stdout);
assert.equal(pointerSelection.schema, "deepbom.analysis_pointer_result.v1");
assert.equal(pointerSelection.value, "onnx");
const stableCycloneDx = JSON.parse(run(["audit", onnxPath, "--output-format", "cyclonedx", "--compact"]).stdout);
assert.equal(stableCycloneDx.bomFormat, "CycloneDX");
assert.equal(stableCycloneDx.specVersion, "1.7");

const safeTensorsPath = path.join(scratch, "bounded-summary.safetensors");
await writeFile(safeTensorsPath, safeTensorsFixture());
const safeTensorsSummaryRun = run(["audit", safeTensorsPath, "--output-format", "summary"]);
assert.match(safeTensorsSummaryRun.stdout, /Storage: 2 tensors \| 16 B \| F32 1, I32 1 \| integrity assessed/);
assert.match(safeTensorsSummaryRun.stdout, /Graph: executable graph not serialized by this artifact format/);
const safeTensorsSummary = JSON.parse(run(["audit", safeTensorsPath, "--section", "summary", "--compact"]).stdout).sections.summary;
assert.deepEqual(safeTensorsSummary.storage.encodings.map((row) => [row.dtype, row.tensor_count]), [["F32", 1], ["I32", 1]]);
assert.equal(safeTensorsSummary.storage.declared_tensor_bytes, 16);
assert.equal(safeTensorsSummary.storage.numerical_integrity_status, "assessed");
assert.equal(safeTensorsSummary.storage.quantization_contract_status, "not_applicable_no_quantization_declaration");

const sarifPath = path.join(scratch, "mnist.sarif");
const sarifRun = run(["audit", onnxPath, "--format", "sarif", "--output", sarifPath]);
assert.equal(sarifRun.stdout, "", "file output must keep stdout clean");
const cliSarif = JSON.parse(await readFile(sarifPath, "utf8"));
for (const result of cliSarif.runs[0].results) {
  if (result.properties.deepbomFindingKind !== "artifact_defect") assert.notEqual(result.level, "error", result.ruleId);
}

assert.equal(validateSarif(cliSarif), true, JSON.stringify(validateSarif.errors));
assert.equal(cliSarif.runs[0].results.length, envelope.findings.length);

const noClobberRun = run(["capabilities", "--output", sarifPath, "--no-clobber"], { expectSuccess: false });
assert.equal(noClobberRun.status, 1);
assert.match(noClobberRun.stderr, /Output already exists/);

for (const args of [
  ["capabilities", "--timestamp", "2026-08-30T00:00:00Z"],
  ["capabilities", "--output", "-", "--no-clobber"],
  ["audit", onnxPath, "--timestamp", "2026-08-30T00:00:00Z"],
  ["audit", onnxPath, "--json", "--compact"],
  ["audit", onnxPath, "--fail-on", "high", "--policy-output", "-"],
]) {
  const rejected = run(args, { expectSuccess: false });
  assert.equal(rejected.status, 1, `${args.join(" ")} must reject an ineffective or ambiguous option combination`);
  assert.match(rejected.stderr, /does not accept|cannot protect stdout|applies only|mutually exclusive|requires a file path/);
}

const policyPath = path.join(scratch, "policy.json");
const policyRun = run(["audit", onnxPath, "--fail-on", "high", "--policy-output", policyPath, "--compact"], {
  expectSuccess: false,
});
assert.equal(policyRun.status, 2);
assert.doesNotThrow(() => JSON.parse(policyRun.stdout), "policy failure must preserve machine-readable stdout");
const policy = JSON.parse(await readFile(policyPath, "utf8"));
assert.equal(policy.schema, "deepbom.cli_finding_policy_result.v1");
assert.equal(policy.status, "block");
assert.equal(policy.blocking_finding_count > 0, true);

const defectPolicyPath = path.join(scratch, "defect-policy.json");
const defectRun = run(["audit", onnxPath, "--gate", "defects", "--policy-output", defectPolicyPath, "--compact"]);
assert.doesNotThrow(() => JSON.parse(defectRun.stdout));
const defectPolicy = JSON.parse(await readFile(defectPolicyPath, "utf8"));
assert.equal(defectPolicy.schema, "deepbom.cli_defect_gate_result.v1");
assert.equal(defectPolicy.finding_kind_counts.evidence_gap > 0, true);

const regulatoryPolicyPath = path.join(scratch, "regulatory-policy.json");
const regulatoryRun = run(["audit", onnxPath, "--policy", "regulatory", "--policy-output", regulatoryPolicyPath, "--compact"], { expectSuccess: false });
assert.equal(regulatoryRun.status, 2);
assert.doesNotThrow(() => JSON.parse(regulatoryRun.stdout));
const regulatoryPolicy = JSON.parse(await readFile(regulatoryPolicyPath, "utf8"));
assert.equal(regulatoryPolicy.profile, "regulatory");
assert.equal(regulatoryPolicy.finding_kind_counts.evidence_gap > 0, true);
assert.equal(regulatoryPolicy.blocking_finding_ids.includes("EA-LIM-0001"), true);
const engineeringRun = run(["audit", onnxPath, "--policy", "engineering", "--compact"]);
assert.equal(engineeringRun.status, 0);

const ggufPath = "corpus/external-review/fixtures/gguf-q4-0.gguf";
const ggufCandidatePath = "corpus/external-review/fixtures/gguf-q8-0.gguf";
const shorthandTensorTable = JSON.parse(run([ggufPath, "--tensors", "--compact", "--tensor-limit", "1"]).stdout);
assert.equal(shorthandTensorTable.schema, "deepbom.tensor_table.v1");
assert.equal(shorthandTensorTable.returned_tensor_count, 1);
assert.equal(shorthandTensorTable.pagination.complete, true);
assert.equal(shorthandTensorTable.shape_order, "gguf_ne_order_innermost_first");
const tensorDiff = JSON.parse(run(["diff", ggufPath, ggufCandidatePath, "--tensors", "--compact"]).stdout);
assert.equal(tensorDiff.schema, "deepbom.tensor_encoding_diff.v1");
assert.deepEqual(tensorDiff.transition_histogram, [{ transition: "Q4_0 -> Q8_0", tensor_count: 1 }]);
assert.match(tensorDiff.baseline.tensor_encoding_assignment_sha256, /^[a-f0-9]{64}$/);
assert.match(tensorDiff.candidate.tensor_encoding_assignment_sha256, /^[a-f0-9]{64}$/);
assert.match(run(["diff", ggufPath, ggufCandidatePath, "--tensors", "--render", "markdown"]).stdout, /\| Q4_0 -> Q8_0 \| 1 \|/);

const typoRun = run(["audit", ggufPath, "--tensor"], { expectSuccess: false });
assert.equal(typoRun.status, 1);
assert.match(typoRun.stderr, /Did you mean --tensors\?/);
const identityRun = run(["audit", ggufPath, "--expected-sha256", "0".repeat(64), "--compact", "--error-format", "json"], { expectSuccess: false });
assert.equal(identityRun.status, 4);
const identityError = JSON.parse(identityRun.stderr);
assert.equal(identityError.code, "artifact_identity_mismatch");
assert.equal(identityError.expected.sha256, "0".repeat(64));
assert.equal(identityError.observed.sha256, shorthandTensorTable.artifact.sha256);

const truncatedGgufPath = path.join(scratch, "truncated.gguf");
const ggufBytes = await readFile(path.join(root, ggufPath));
await writeFile(truncatedGgufPath, ggufBytes.subarray(0, ggufBytes.length - 1));
for (const outputArgs of [
  ["--summary"],
  ["--output-format", "analysis", "--compact"],
  ["--format", "envelope", "--compact"],
]) {
  // The storage audit retains invalid descriptors as an artifact defect rather
  // than discarding the whole evidence document. Require its gate to block.
  const damaged = run(["audit", truncatedGgufPath, ...outputArgs, "--gate", "defects"], { expectSuccess: false });
  assert.equal(damaged.status, 2, `Damaged GGUF must block consistently for ${outputArgs.join(" ")}`);
  assert.match(damaged.stderr, /review policy blocked/);
  if (outputArgs.includes("envelope")) {
    const evidence = JSON.parse(damaged.stdout);
    assert(evidence.findings.some(row => row.id === "EA-GGF-0001" && row.finding_kind === "artifact_defect"));
    assert.equal(evidence.format_extensions.gguf.out_of_bounds_tensor_range_count, 1);
  }
}

const unchangedDelta = JSON.parse(run([
  "diff",
  "web/samples/mobilenet_v1_025_224_float.tflite",
  "web/samples/mobilenet_v1_025_224_float.tflite",
  "--compact",
]).stdout);
const unchangedDeltaSummary = run([
  "diff",
  "web/samples/gpu_partition_probe.onnx",
  "web/samples/gpu_partition_probe.onnx",
  "--summary",
]).stdout;
assert.match(unchangedDeltaSummary, /deterministic semantic artifact diff/);
assert.match(unchangedDeltaSummary, /Graph: 5 matched \| 0 changed/);
assert.equal(unchangedDelta.change_impact.schema, "deepbom.change_impact.v1");
assert.equal(unchangedDelta.change_impact.highest_action, "no_change_observed");

const missingRun = run(["audit", "missing.onnx", "--error-format", "json"], { expectSuccess: false });
assert.equal(missingRun.status, 1);
assert.equal(JSON.parse(missingRun.stderr).code, "input_unavailable");

console.log("CLI automation checks passed (capability discovery, canonical envelope, OASIS SARIF 2.1.0, finding gate, structured stderr, reproducible timestamp, and atomic output).");

function run(args, { expectSuccess = true, env = process.env } = {}) {
  const result = spawnSync(process.execPath, ["bin/deepbom.mjs", ...args], {
    cwd: root,
    encoding: "utf8",
    env,
    maxBuffer: 128 * 1024 * 1024,
  });
  if (expectSuccess && result.status !== 0) {
    throw new Error(`CLI failed: ${args.join(" ")}\n${result.stdout}\n${result.stderr}`);
  }
  return result;
}

function safeTensorsFixture() {
  const header = Buffer.from(JSON.stringify({
    weight: { dtype: "F32", shape: [2], data_offsets: [0, 8] },
    index: { dtype: "I32", shape: [2], data_offsets: [8, 16] },
  }), "utf8");
  const prefix = Buffer.alloc(8);
  prefix.writeBigUInt64LE(BigInt(header.length));
  const payload = Buffer.alloc(16);
  payload.writeFloatLE(0.25, 0);
  payload.writeFloatLE(-0.5, 4);
  payload.writeInt32LE(3, 8);
  payload.writeInt32LE(7, 12);
  return Buffer.concat([prefix, header, payload]);
}

const aliasScratch=await mkdtemp('/tmp/deepbom-cli-output-');
try {
 const directory=path.join(aliasScratch,'real'),alias=path.join(aliasScratch,'alias');
 await mkdir(directory);await symlink(directory,alias,'dir');
 const original=await readFile('web/samples/model-changes/reference.onnx'),input=path.join(directory,'model.onnx');
 await writeFile(input,original);
 for(const output of [input,path.join(alias,'model.onnx')]){
  const r=run(['audit',input,'--summary','--output',output],{expectSuccess:false});
  assert.equal(r.status,1);assert.match(r.stderr,/overwrite input evidence/);
 }
 const policyAlias=run(['audit',input,'--summary','--fail-on','high','--policy-output',path.join(alias,'model.onnx')],{expectSuccess:false});
 assert.equal(policyAlias.status,1);assert.match(policyAlias.stderr,/overwrite input evidence/);
 const duplicatedOutputs=run(['audit',input,'--summary','--fail-on','high','--output',path.join(directory,'result.json'),'--policy-output',path.join(alias,'result.json')],{expectSuccess:false});
 assert.equal(duplicatedOutputs.status,1);assert.match(duplicatedOutputs.stderr,/overwrite input evidence/);
 assert.deepEqual(await readFile(input),original);
 await assert.rejects(assertOutputPreservesInputs(path.join(alias,'new/member.json'),[directory]),/bundle members/);
 const concurrent=path.join(directory,'concurrent.json'),values=['complete result A','complete result B'];
 const results=await Promise.allSettled(values.map(value=>writeOutputAtomically(concurrent,value,{noClobber:true})));
 assert.equal(results.filter(r=>r.status==='fulfilled').length,1);
 assert.match(results.find(r=>r.status==='rejected').reason.message,/already exists/);
 assert.equal(await readFile(concurrent,'utf8'),values[results.findIndex(r=>r.status==='fulfilled')]);
 assert(!(await readdir(directory)).some(n=>n.endsWith('.tmp')));
 await writeOutputAtomically(path.join(alias,'nested/result.json'),'separate',{protectedInputs:[input]});
 assert.equal(await readFile(path.join(directory,'nested/result.json'),'utf8'),'separate');
 await assert.rejects(writeOutputAtomically(path.join(alias,'model.onnx'),'must not write',{protectedInputs:[input]}),/overwrite input evidence/);
 assert.deepEqual(await readFile(input),original);
}finally{await rm(aliasScratch,{recursive:true,force:true});}
console.log('CLI output safety: source/policy/directory aliases, bundle boundaries and concurrent exclusive publication passed.');
