// Format contract ownership shared by contributor and maintainer check plans.
const FORMATS = [
  "scripts/audit-common-rules.mjs",
  "scripts/check-common-calculation-rules.mjs",
  "scripts/check-format-routing.mjs",
  "scripts/check-metadata-model-adapters.mjs",
  "scripts/check-artifact-metadata-preservation.mjs",
  "scripts/check-spdx-30-artifact-export.mjs",
  "scripts/check-standard-field-support.mjs",
  "scripts/check-coreml-legacy-analysis.mjs",
  "scripts/check-coreml-mlprogram-analysis.mjs",
  "scripts/check-external-review-coreml-correctness.mjs",
  "scripts/check-external-review-gguf-correctness.mjs",
  "scripts/check-external-review-onnx-correctness.mjs",
  "scripts/check-external-review-boundary-corpus.mjs",
  "scripts/check-semantic-artifact-diff.mjs",
  "scripts/check-executorch-analysis.mjs",
  "scripts/check-format-quantization-isolation.mjs",
  "scripts/check-onnx-shape-inference.mjs",
  "scripts/check-onnx-operation-cost.mjs",
  "scripts/check-dynamic-shape-cost.mjs",
  "scripts/check-onnx-quantization-contract.mjs",
  "scripts/check-safetensors-quantization-contract.mjs",
  "scripts/check-tensor-numerical-integrity.mjs",
  "scripts/check-artifact-calculation-boundaries.mjs",
  "scripts/check-onnx-invalid-cost-propagation.mjs",
  "scripts/check-onnx-contrib-cost.mjs",
  "scripts/check-bitsandbytes-quantization.mjs",
  "scripts/check-numerical-ir.mjs",
  "scripts/check-numerical-details.mjs",
  "scripts/generate-native-evidence-schema.mjs --check",
  "scripts/check-native-evidence.mjs",
  "scripts/check-optimization-report.mjs",
  "scripts/check-evidence-ir-family.mjs",
  "scripts/check-evidence-compatibility.mjs",
  "scripts/check-external-review-tflite-correctness.mjs",
  "scripts/check-tensorrt-static-preflight.mjs",
  "scripts/check-execution-placement-evidence.mjs",
  "scripts/check-format-quant-viewer.mjs",
  "scripts/check-format-capability-viewer.mjs",
];

const FORMAT_UI = new Set([
  "scripts/check-format-quant-viewer.mjs",
  "scripts/check-format-capability-viewer.mjs",
]);
export function formatChecks({ browser = false, privateModelIntegration = false } = {}) {
  const checks = browser ? [...FORMATS] : FORMATS.filter(script => !FORMAT_UI.has(script));
  if (privateModelIntegration) checks.splice(2, 0, "scripts/check-model-file-contract.mjs");
  return checks;
}
