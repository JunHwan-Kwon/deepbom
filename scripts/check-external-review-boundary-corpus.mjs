import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { readFile } from "node:fs/promises";
import { formatChecks } from "./format-checks.mjs";

const ledger = JSON.parse(await readFile("corpus/external-review/golden-boundary-manifest.v1.json", "utf8"));
const packageJson = JSON.parse(await readFile("package.json", "utf8"));
const formatScripts = formatChecks();

assert.equal(ledger.schema, "deepbom.external_review_golden_boundary_manifest.v1");
assert.equal(
  ledger.manifest_digest_canonicalization,
  "UTF-8 text with CRLF and CR normalized to LF before SHA-256",
  "External-review manifest digest canonicalization drifted.",
);
assert.deepEqual(ledger.boundaries.map((row) => row.id), [
  "tflite_dynamic_and_transpose_conv",
  "gguf_f16_q4_q8_storage",
  "coreml_compressed_affine_contract",
  "onnx_invalid_external_byte_range",
]);

for (const boundary of ledger.boundaries) {
  const bytes = await readFile(boundary.manifest);
  const canonicalBytes = Buffer.from(bytes.toString("utf8").replace(/\r\n?/g, "\n"), "utf8");
  assert.equal(createHash("sha256").update(canonicalBytes).digest("hex"), boundary.manifest_sha256, `${boundary.id} manifest digest drifted.`);
  const manifest = JSON.parse(bytes.toString("utf8"));
  const paths = new Set([
    ...(manifest.fixtures || []).map((row) => row.path),
    ...(manifest.files || []).map((row) => row.path),
  ]);
  for (const required of boundary.required_cases) assert(paths.has(required), `${boundary.id} is missing ${required}.`);
  assert(formatScripts.includes(boundary.verification_script), `${boundary.verification_script} must remain in the shared format tier.`);
  assert(Object.values(packageJson.scripts).some((command) => command.includes(boundary.verification_script)), `${boundary.verification_script} must remain directly invocable from package scripts.`);
}

console.log(`External-review boundary corpus verified: ${ledger.boundaries.length} hash-bound boundary families with format-tier regressions.`);
