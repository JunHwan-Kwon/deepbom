// Shared public-distribution boundary. Release exports and contribution checks
// use the same path rules; only release exports require unchanged file hashes.
export const PRIVATE_SOURCE_PREFIXES = [
  ".private-standards/",
  ".local-validation/",
  "corpus/cyclonedx-20-quantization-fixtures/",
  "reference/cyclonedx/2.0/review-evidence/",
  "protected/",
  "web/protected/",
  "docs/private/",
  "docs/outreach/",
  "migrations/",
  "worker/",
];
export const PRIVATE_SOURCE_FILES = new Set([
  "scripts/build-private-ui.mjs",
  "web/admin.html", "web/admin.js", "web/test.html", "web/test.js",
  "web/lib/admin-elements.js", "web/lib/admin-usage.js",
  "docs/evidence-ir/MODEL_CHANGE_EVIDENCE_DEVELOPMENT_PLAN_2026-10-10.md",
  "docs/evidence-ir/SNAPSHOT_IR_CHANNEL_WORKFLOW_AUDIT_2026-10-10.md",
  "docs/evidence-ir/SNAPSHOT_NAMING_RESEARCH_2026-10-10.md",
  "LICENSE.private",
  "scripts/check-library-workflow.mjs",
  ".github/workflows/pages.yml",
  ".github/workflows/quality.yml",
  "wrangler.jsonc",
  "docs/CYCLONEDX_20_QUANTIZATION_CONTRIBUTION.md",
  "docs/STANDARDIZATION_EVIDENCE.md",
  "corpus/standardization-evidence.v1.json",
  "scripts/build-public-source-export.mjs",
  "scripts/build-standardization-evidence.mjs",
  "scripts/build-cyclonedx-20-quantization-evidence.mjs",
  "scripts/check-cyclonedx-20-quantization-evidence.mjs",
  "scripts/check-cyclonedx-draft-profiles.mjs",
  "scripts/check-cyclonedx-perspective-audit.mjs",
  "scripts/check-release-product-boundary.mjs",
  "scripts/check-standardization-evidence.mjs",
  "scripts/generate-ort-rulepack.mjs",
  "scripts/generate-tflite-delegate-rulepack.mjs",
  "scripts/generate-xnnpack-delegate-rulepack.mjs",
  "scripts/verify-cyclonedx-draft-pins.mjs",
  "web/lib/cyclonedx-20-preview.js",
  "web/lib/cyclonedx-draft-profiles.js",
  "web/lib/cyclonedx-perspective-audit.js",
  "web/lib/cyclonedx-perspective-view.js",
  "web/vendor/jsonpath-rfc9535.LICENSE.txt",
  "web/vendor/jsonpath-rfc9535.mjs",
]);
const PRIVATE_SUFFIXES = [".local.md", ".map"];

export function isPrivateSourcePath(file) {
  return PRIVATE_SOURCE_PREFIXES.some(prefix => file.startsWith(prefix))
    || PRIVATE_SOURCE_FILES.has(file)
    || PRIVATE_SUFFIXES.some(suffix => file.endsWith(suffix));
}

export function isCanonicalSourcePath(file) {
  return typeof file === "string" && file.length > 0
    && file === file.normalize("NFC") && !/[\\:\x00-\x1f]/.test(file)
    && file.split("/").every(part => part && part !== "." && part !== "..");
}
