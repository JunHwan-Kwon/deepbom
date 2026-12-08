import process from "node:process";
import { existsSync } from "node:fs";

import { runNode } from "./run-utils.mjs";

const SMOKE = [
  "scripts/check-js.mjs",
  "scripts/check-web-imports.mjs",
  "scripts/check-browser-import-contract.mjs",
  "scripts/check-dom-contract.mjs",
  "scripts/check-workflow-contract.mjs",
  "scripts/check-pre-interaction-shell.mjs",
  "scripts/check-hash-contract.mjs",
  "scripts/check-parser-robustness-isolated.mjs",
  "scripts/check-analysis-invariants.mjs",
  "scripts/check-external-review-ledger.mjs",
  "scripts/check-external-review-defect-gate.mjs",
  "scripts/check-finding-rule-registry.mjs",
  "scripts/generate-deepbom-property-taxonomy.mjs --check",
  "scripts/check-public-product-contracts.mjs",
  "scripts/check-model-summary.mjs",
  "scripts/check-model-structure.mjs",
  "scripts/check-cyclonedx-consumer-compatibility.mjs",
  "scripts/check-bom-artifact-reconciliation.mjs",
  "scripts/check-bom-authoring-source.mjs",
  "scripts/check-bom-authoring-transport.mjs",
  "scripts/check-release-supply-chain-evidence.mjs",
  "scripts/check-integration-kit.mjs",
  "scripts/check-measurement-oracles.mjs",
  "scripts/check-huggingface-space-contract.mjs",
  "scripts/check-public-adoption-boundary.mjs",
  "scripts/check-evidence-treemap.mjs",
  "scripts/check-evidence-workbench.mjs",
  "scripts/check-product-guidance-contracts.mjs",
  "scripts/check-agent-native.mjs",
  "scripts/check-agent-evaluation.mjs",
  "scripts/check-agent-contract-release.mjs",
  "scripts/check-chatgpt-mcp.mjs",
  ...(existsSync("worker/usage-metrics.js") ? ["scripts/check-usage-metrics.mjs"] : []),
  "scripts/check-chatgpt-app-metadata.mjs",
  "scripts/check-claude-remote-mcp.mjs",
  "scripts/check-litert-runtime-assets.mjs",
  "scripts/check-sw-assets.mjs",
  "scripts/check-service-worker-lifecycle.mjs",
  "scripts/check-offline-device-controller.mjs",
  ...(existsSync("worker/index.js") ? ["scripts/check-worker-config.mjs"] : []),
];

const FORMATS = [
  "scripts/audit-common-rules.mjs",
  "scripts/check-common-calculation-rules.mjs",
  ...(existsSync("web/protected/deepbom/pkg/deepbom_wasm.js")
    ? ["scripts/check-model-file-contract.mjs"]
    : []),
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
const FORMATS_CORE = FORMATS.filter((script) => !FORMAT_UI.has(script));

if (!existsSync("web/protected/deepbom/pkg/deepbom_wasm.js")) {
  console.log("Public source boundary: protected model/rulepack integration check omitted; public CLI and format contracts remain enabled.");
}

const FORMAT_EVIDENCE = [
  "scripts/write-build-metadata.mjs",
  "scripts/validate-supported-formats.mjs",
  "scripts/verify-supported-format-outputs.mjs",
];

const RELEASE = [
  ...SMOKE,
  "scripts/check-model-structure-viewer.mjs",
  ...FORMATS,
  ...FORMAT_EVIDENCE,
  "scripts/write-build-metadata.mjs",
  "scripts/check-build-metadata.mjs",
  "scripts/check-wasm-hardening.mjs",
  "scripts/check-access-hierarchy.mjs",
  "scripts/check-export-artifact-contract.mjs",
  "scripts/check-export-contract-documents.mjs",
  "scripts/check-artifact-ir.mjs",
  "scripts/check-runtime-contract.mjs",
  "scripts/check-runtime-evidence-sidecar.mjs",
  "scripts/check-public-multiformat-corpus.mjs",
  "scripts/check-core-isolation-roofline.mjs",
  "scripts/check-core-isolation-viewer.mjs",
  "scripts/check-native-capture-pipeline.mjs",
  "scripts/check-private-wasm-contract.mjs",
  "scripts/check-channel-equivalence.mjs",
  "scripts/check-public-package-boundary.mjs",
  "scripts/generate-cli-docs.mjs --check",
  "scripts/check-cli-automation.mjs",
  "scripts/check-mcp-server.mjs",
  "scripts/check-sdk.mjs",
  "scripts/check-numerical-ir-browser.mjs",
  "scripts/check-chatgpt-mcp.mjs",
  "scripts/check-chatgpt-widget.mjs",
  "scripts/check-usage-dashboard.mjs",
  "scripts/check-web-usage.mjs",
  "scripts/check-chatgpt-app-metadata.mjs",
  "scripts/check-claude-remote-mcp.mjs",
  "scripts/check-mcp-registry-metadata.mjs",
  "scripts/check-source-budget.mjs",
  "scripts/check-ci-deploy-contract.mjs",
  "scripts/check-git-privacy.mjs",
];

const TIERS = {
  smoke: SMOKE,
  "formats-core": FORMATS_CORE,
  formats: FORMATS,
  "format-evidence": FORMAT_EVIDENCE,
  release: [...new Set(RELEASE)],
};
const tier = process.argv[2] || "smoke";
const checks = TIERS[tier];
if (!checks) throw new Error(`Unknown check tier ${tier}; expected ${Object.keys(TIERS).join(", ")}.`);
const fromValue = process.argv.find((value) => value.startsWith("--from="))?.slice(7)
  || (process.argv.includes("--from") ? process.argv[process.argv.indexOf("--from") + 1] : "");
const startIndex = fromValue ? checks.indexOf(fromValue) : 0;
if (startIndex < 0) throw new Error(`Unknown ${tier} --from check: ${fromValue}`);
const selected = checks.slice(startIndex);
const timeoutMs = Number.parseInt(process.env.DEEPBOM_CHECK_TIMEOUT_MS || "600000", 10);
for (const [offset, command] of selected.entries()) {
  const index = startIndex + offset;
  const started = performance.now();
  const [script, ...args] = command.split(/\s+/).filter(Boolean);
  console.log(`\n[${tier} ${index + 1}/${checks.length}] ${command}`);
  await runNode(script, args, { timeoutMs });
  console.log(`[${tier} ${index + 1}/${checks.length}] completed in ${((performance.now() - started) / 1000).toFixed(1)}s`);
}
console.log(`DeepBOM ${tier} tier passed (${startIndex + 1}-${checks.length}/${checks.length}; ${selected.length} checks).`);
