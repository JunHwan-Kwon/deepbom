import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { createHash } from "node:crypto";
import { readFile } from "node:fs/promises";
import { ANALYZER_BUILD_SOURCE_STATE } from "../web/lib/build-metadata.js";
import { canonicalJson } from "../web/lib/report-utils.js";
import { sha256TextHex } from "../web/lib/sha256-sync.js";

const expected = JSON.parse(await readFile("examples/expected-output/gpu-partition-probe.expected.json", "utf8"));
const bytes = await readFile(expected.artifact.path);
assert.equal(bytes.byteLength, expected.artifact.byte_length, "artifact byte length");
assert.equal(createHash("sha256").update(bytes).digest("hex"), expected.artifact.sha256, "artifact SHA-256");

const analysis = run(["audit", expected.artifact.path, "--compact"]);
assert.equal(analysis.format, expected.analysis.format);
assert.equal(analysis.operator_count, expected.analysis.operator_count);
assert.equal(analysis.tensor_count, expected.analysis.tensor_count);
assert.equal(analysis.total_macs, expected.analysis.total_macs);
assert.equal(analysis.mac_confidence, expected.analysis.mac_confidence);
assert.equal(analysis.mac_assessment?.status, expected.analysis.mac_assessment_status);
assert.equal(analysis.mac_assessment?.total_assessed_macs, expected.analysis.total_assessed_macs);
assert.equal(analysis.mac_assessment?.assessed_compute_ops, expected.analysis.assessed_compute_ops);
assert.equal(analysis.mac_assessment?.compute_ops, expected.analysis.compute_ops);
assert.equal(analysis.onnx_shape_inference?.status, expected.analysis.shape_inference_status);

const envelope = run(["audit", expected.artifact.path, "--format", "envelope", "--timestamp", expected.fixed_timestamp, "--compact"]);
assert.equal(envelope.identity.sha256, expected.artifact.sha256);
assert.equal(envelope.artifact_set?.artifact_set_sha256, expected.artifact_set_sha256);
const envelopeBody = structuredClone(envelope);
delete envelopeBody.envelope_sha256;
assert.equal(envelope.envelope_sha256, sha256TextHex(canonicalJson(envelopeBody)), "evidence envelope canonical SHA-256");
const packageVersion = JSON.parse(await readFile("package.json", "utf8")).version;
assert.equal(envelopeBody.provenance.version, packageVersion, "current analyzer provenance version");
// The pinned evidence facts do not change merely because a new package ships.
// Check current provenance separately, then compare against the fixture release.
envelopeBody.provenance.version = expected.envelope_provenance_version;
if (ANALYZER_BUILD_SOURCE_STATE === "clean") {
  assert.equal(sha256TextHex(canonicalJson(envelopeBody)), expected.artifact_evidence_envelope_with_declarations_sha256, "version-normalized release evidence envelope SHA-256");
} else {
  assert.equal(ANALYZER_BUILD_SOURCE_STATE, "working-tree-dirty", "known analyzer source state");
  const provenanceFindings = envelopeBody.findings.filter((finding) => finding.id === "EA-PROV-0001");
  assert.equal(provenanceFindings.length, 1, "dirty build provenance finding count");
  envelopeBody.findings = envelopeBody.findings.filter((finding) => finding.id !== "EA-PROV-0001");
  assert.equal(
    sha256TextHex(canonicalJson(envelopeBody)),
    expected.artifact_evidence_envelope_with_declarations_sha256,
    "dirty build envelope after removing the required provenance finding",
  );
}
// Keep the original golden projection and verify the additive fields separately.
// Expected metadata is pinned to the synthetic generator, not copied from analysis.
for (const [key, value] of Object.entries(expected.metadata_additions)) {
  assert.deepEqual(envelopeBody.metadata[key], value, `preserved metadata: ${key}`);
}
const declarations = envelopeBody.format_extensions.onnx.serialized_declarations;
assert.equal(declarations.schema, "deepbom.onnx_serialized_declarations.v1");
assert.equal(declarations.status, "assessed");
assert.equal(declarations.evidence_class, "OBSERVED");
for (const key of ["scopes", "training_info", "device_configurations"]) assert.deepEqual(declarations[key], [], `sample has no ${key}`);
const legacyProjection = structuredClone(envelopeBody);
for (const key of Object.keys(expected.metadata_additions)) delete legacyProjection.metadata[key];
delete legacyProjection.format_extensions.onnx.serialized_declarations;
assert.equal(sha256TextHex(canonicalJson(legacyProjection)), expected.artifact_evidence_envelope_sha256,
  "original sample evidence is conserved after the documented additive declarations");
// Synthetic Conv: N * Cout * Hout * Wout * Cin * Kh * Kw; other sample nodes carry no MACs.
assert.equal(analysis.total_macs, 1 * 4 * 8 * 8 * 3 * 3 * 3, "independent Conv MAC arithmetic");
console.log(`Expected output verified: ${expected.artifact.sha256.slice(0, 12)}..., ${analysis.operator_count} ops, ${analysis.total_macs} MACs.`);

function run(args) {
  return JSON.parse(execFileSync(process.execPath, ["bin/deepbom.mjs", ...args], { encoding: "utf8", maxBuffer: 256 * 1024 * 1024 }));
}
