#!/usr/bin/env node
import { formatBytes, formatNumber as formatInteger } from "../web/lib/format.js";
import {LINEAGE_METHODS} from '../web/lib/lineage-profiles.js';
import {LINEAGE_POLICIES,assessLineagePolicy,lineageAssessment} from '../web/lib/lineage-policy.js';
import {summarizeWeightLineage} from '../web/lib/weight-lineage-summary.js';
import {buildBomVariant} from '../web/lib/bom-variants.js';
import {bindBomInput,bomInputTemplate,applyBomInput,validateStandardBom,BOM_INPUT_LIMIT} from '../web/lib/bom-input.js';
import { buildSpdxArtifactDocument } from "../web/lib/spdx-artifact-export.js";
import { finishArtifactEvidenceWorkflow } from "../web/lib/artifact-evidence-workflow.js";
import { shapeElementCount } from "../web/lib/tensor-size.js";
import { projectModelHierarchy, queryModelHierarchy } from "../web/lib/model-hierarchy.js";
import { renderModelHierarchySvg, renderModelHierarchyTable, renderModelHierarchyHtml } from "../web/lib/model-hierarchy-view.js";

import { createHash } from "node:crypto";
import { spawn } from "node:child_process";
import { access, mkdir, readFile, open } from "node:fs/promises";
import path from "node:path";
import process from "node:process";
import { fileURLToPath } from "node:url";

import { runMcpServer } from "./deepbom-mcp.mjs";
import { observeLocalEvidence } from "./deepbom-provenance.mjs";
import { buildProvenanceIr, provenanceSummary } from "../web/lib/provenance-ir.js";
import { EVIDENCE_IR_NAME, PROVENANCE_IR } from "../web/lib/evidence-ir.js";
import { metadataTemplate } from "../web/lib/provenance/omop.js";
import { projectProvenanceToCycloneDx } from "../web/lib/provenance/cyclonedx.js";
import { buildAgentCapabilities } from "./deepbom-agent-contract.mjs";
import { manageAgentIntegration } from "./deepbom-agent-integration.mjs";
import { detectModelFormat } from "../web/lib/model-file.js";
import { analyzeOnnxModel, MAX_ONNX_DECODED_ELEMENTS } from "../web/onnx.js";
import { attachOnnxContractConflictCapsule } from "../web/lib/onnx-contract-conflict.js";
import { analyzeExecuTorchModel } from "../web/executorch.js";
import { EXECUTORCH_SELECTED_BUILD_INPUT_SCHEMA } from "../web/lib/executorch-build-binding.js";
import { parseStrictJson, readMetadataModelFile } from "../web/lib/metadata-model-adapters.js";
import { readCoreMlModelFile } from "../web/lib/coreml-metadata-adapter.js";
import {
  analyzeLegacyPyTorchEnvelope,
  analyzeTensorFlowProtobuf,
  readHdf5EnvelopeFile,
  readZipModelEnvelopeFile,
} from "../web/lib/safe-source-artifacts.js";
import { validateCustomTargetSpec } from "../web/lib/custom-targets.js";
import { buildInterfaceQuantizationContractLedger } from "../web/lib/quantization-contract-summary.js";
import { compareInterfaceContracts } from "../web/lib/interface-contract.js";
import { canonicalJson } from "../web/lib/report-utils.js";
import { buildMlBomDocument } from "../web/lib/report-mlbom.js";
import { buildPublicCycloneDx17ArtifactContract } from "../web/lib/public-cyclonedx-export.js";
import { reconcileCycloneDx17Artifact } from "../web/lib/bom-artifact-reconciliation.js";
import { ANALYZER_METADATA } from "../web/lib/report-metadata.js";
import { buildArtifactEvidenceEnvelope, validateArtifactEvidenceEnvelope } from "../web/lib/artifact-evidence-envelope.js";
import { buildReviewSummary, formatMacEvidence, reviewSummaryHeadline } from "../web/lib/review-summary.js";
import { explainRule, listRuleExplanations } from "../web/lib/rule-explanations.js";
import { buildTensorRtStaticPreflight } from "../web/lib/tensorrt-static-preflight.js";
import { buildOnDeviceLlmContract } from "../web/lib/on-device-llm-contract.js";
import { buildLlmStaticMemoryPlacement } from "../web/lib/llm-static-memory-placement.js";
import { readArtifactBundle, createArtifactPayloadSource } from "../web/lib/artifact-bundle.js";
import { verifyExpectedCliFile, identifyCliFile, loadCliBundleMembers, loadCliInput, loadExecuTorchExternalData, loadOnnxExternalData, loadOnnxExternalDataMembers, readCliFileBytes, verifyBundleSnapshot } from "./deepbom-input.mjs";
import { collectNvidiaAcceleratorProfile } from "./nvidia-accelerator-collector.mjs";
import { resolveArtifactSource } from "./remote-artifact-resolver.mjs";
import { resolveHuggingFaceOnnxExternalDataClosure, resolveHuggingFaceSafeTensorsClosure } from "./remote-artifact-closure.mjs";
import { buildSingleFileArtifactSet, finalizeArtifactSet } from "../web/lib/artifact-set.js";
import { getArtifactIrContext, requireArtifactIrConsumerView } from "../web/lib/artifact-ir-context.js";
import { buildSemanticArtifactDiff, validateSemanticArtifactDiff } from "../web/lib/semantic-artifact-diff.js";
import { normalizeTfliteAnalysisContract } from "../web/lib/tflite-analysis-contract.js";
import { normalizeAnalysisSummaryContract } from "../web/lib/analysis-summary-contract.js";
import { AUDIT_OUTPUT_FORMATS } from "../web/lib/audit-output-contracts.js";
import { exportGraphVisualization } from "../web/lib/graph-export.js";
import { exportGraphPng } from "./graph-png-export.mjs";
import { buildStoreZip } from "./store-zip.mjs";
import { MODEL_IR_VIEW_IDS, buildModelIrVisualizationBundle, modelIrVisualizationFiles } from "../web/lib/model-ir-visualization.js";
import { exportModelIrVisualizationPngFiles } from "./model-ir-png-export.mjs";
import { MODEL_SUMMARY_LEVELS, buildModelSummary, renderModelSummaryMarkdown, renderModelSummaryTable } from "../web/lib/model-summary.js";
import { buildNvidiaAcceleratorProfileBinding } from "../web/lib/accelerator-profile-binding.js";
import {
  buildCoreMlAcceleratorBinding,
  buildEdgeTpuAcceleratorBinding,
  buildLiteRtQualcommAcceleratorBinding,
  buildNvidiaHostAcceleratorBinding,
  buildTensorRtAcceleratorBinding,
  buildTfliteAcceleratorBindings,
  buildTfliteAdditionalAcceleratorBindings,
  mergeAcceleratorBindings,
} from "../web/lib/accelerator-binding.js";
import { parseCoreMlComputePlanDocument } from "../web/lib/coreml-compute-plan.js";
import { parseEdgeTpuCompilerEvidence } from "../web/lib/edgetpu-compiler-evidence.js";
import { parseLiteRtQualcommEvidence } from "../web/lib/litert-qualcomm-evidence.js";
import { buildExecutionPlacementEvidence } from "../web/lib/execution-placement-evidence.js";
import { buildPlacementComparison } from "../web/lib/placement-comparison.js";
import { buildCpuCostTargetBinding } from "../web/lib/cpu-target-binding.js";
import { evaluateReviewPolicy, validateReviewPolicy } from "../web/lib/review-policy.js";
import { bindConversionReceipt } from "../web/lib/conversion-receipt.js";
import { buildOnnxExternalDataStructureBinding, onnxExternalInitializerElementCount } from "../web/lib/onnx-external-data-structure-binding.js";
import {
  buildCanonicalGatedDecoderProjection,
} from "../web/lib/transformer-architecture-projection.js";
import { buildLlmTokenBudgetScenario } from "../web/lib/llm-token-budget-scenario.js";
import {
  buildCliCapabilities,
  buildSarifDocument,
  evaluateDefectGate,
  evaluateFindingPolicy,
  evaluateGatePolicyProfile,
  exitCodeForCliError,
  normalizeFailOn,
  outputExists,
  renderCliError,
  resolveGenerationTimestamp,
  writeOutputAtomically,
  assertOutputPreservesInputs,
} from "./deepbom-automation.mjs";
import {
  analyze_tflite_for_target,
  compute_deployment_delta,
  compute_delegation_repair,
  explore_tflite_redesign_pareto,
  initSync as initTfliteWasm,
  runtime_guard,
} from "../pkg/tflite_wasm_audit.js";

process.stdout.on("error", (error) => {
  if (error.code === "EPIPE") process.exit(0);
  throw error;
});

const DEFAULT_TARGET = "android_mid_a55";
const CLI_MODULE_DIRECTORY = typeof __filename === "string"
  ? path.dirname(__filename)
  : path.dirname(fileURLToPath(import.meta.url));
const DEFAULT_DELTA_TARGETS = Object.freeze([DEFAULT_TARGET, "rpi4_a72", "x86_avx2", "wasm_simd"]);
const MAX_TARGET_PROFILE_BYTES = 16_384;
const MAX_JSON_SIDECAR_BYTES = 16 * 1024 * 1024;
const MAX_IN_MEMORY_EXECUTABLE_ARTIFACT_BYTES = 1024 * 1024 * 1024;
const METADATA_STRUCTURE_DEFAULT_BYTES = 10 * 1024 * 1024 * 1024;
const METADATA_INTEGRITY_DEFAULT_BYTES = 2 * 1024 * 1024 * 1024;
const VERSION = typeof __DEEPBOM_RELEASE_VERSION__ === "string" ? __DEEPBOM_RELEASE_VERSION__ : "2.10.2";
const EXPECTED_TFLITE_WASM_SHA256 = typeof __DEEPBOM_TFLITE_WASM_SHA256__ === "string" ? __DEEPBOM_TFLITE_WASM_SHA256__ : "";
const EXPECTED_SELF_TEST_SHA256 = typeof __DEEPBOM_SELF_TEST_SHA256__ === "string" ? __DEEPBOM_SELF_TEST_SHA256__ : "";

import { initializeNumericalWasm } from "../web/lib/numerical-wasm.js";

async function main(argv) {
  if(argv[0]==="library"){const {runLibraryCommand}=await import("./deepbom-library.mjs");return runLibraryCommand(argv.slice(1));}
  if (["review", "receipts"].includes(argv[0])) { const {runReviewerCommand}=await import("./deepbom-review.mjs"); return runReviewerCommand(argv[0]==="receipts"?["--chain",...argv.slice(1)]:argv.slice(1)); }
  if (["evidence-workflow","optimization-report","evidence-native"].includes(argv[0])) await initializeNumericalWasm();
  if(argv[0]==="evidence-workflow") { const {runEvidenceCommand}=await import("./evidence-workflow.mjs");return runEvidenceCommand(argv.slice(1)); }
  if(argv[0]==="optimization-report") { const {runOptimizationReport}=await import("./optimization-report.mjs");return runOptimizationReport(argv.slice(1)); }
  if(argv[0]==="evidence-native") { const { runNativeEvidence }=await import("./deepbom-native-evidence.mjs");return runNativeEvidence(argv.slice(1)); }
  const parsed = parseArguments(argv);
  if(parsed.tfMetagraph!==undefined&&parsed.command!=="audit")throw Error('--tf-metagraph applies only to audit');
  if (parsed.help) return printHelp(parsed.command);
  if (parsed.version) return process.stdout.write(`${VERSION}\n`);
  await initializeNumericalWasm();
  if ((parsed.metadata || parsed.metadataTemplate || parsed.evidenceFiles) && !["audit", "gguf"].includes(parsed.command)) throw new Error("Metadata options apply only to audit or gguf.");
  if (parsed.evidenceFiles && !parsed.metadata) throw new Error("--evidence-files requires --metadata.");
  if(parsed.bomVariant && (!['standard','extended'].includes(parsed.bomVariant)||!['audit','gguf','lineage'].includes(parsed.command)||!['cyclonedx','spdx','spdx-3.0.1'].includes(parsed.outputFormat)||parsed.sections.length||parsed.pointer||parsed.bomInputTemplate))throw Error('--bom-variant standard|extended requires an unfiltered audit BOM output.');
  if ((parsed.mergeBom || parsed.mcpBomExport) && (!['audit','gguf'].includes(parsed.command) || !['cyclonedx','spdx','spdx-3.0.1'].includes(parsed.outputFormat) || parsed.sections.length || parsed.pointer || parsed.listSections || parsed.tensorTable || parsed.encodingInventory || parsed.metadataTemplate || parsed.bomInputTemplate)) throw Error('BOM integration/export requires an unfiltered audit BOM output.');
  if (parsed.mergeBom && parsed.outputFormat !== 'cyclonedx') throw Error('--merge-bom requires --output-format cyclonedx.');
  if ((parsed.bomRelationship || parsed.expectedBomSha256) && !parsed.mergeBom) throw Error('BOM relationship/hash options require --merge-bom.');
  if (parsed.bomRelationship && !['inventory','dependency'].includes(parsed.bomRelationship)) throw Error('--bom-relationship must be inventory or dependency.');
  if (parsed.expectedBomSha256 && !/^[a-fA-F0-9]{64}$/.test(parsed.expectedBomSha256)) throw Error('--expected-bom-sha256 must be a SHA-256 digest.');
  if (parsed.mergeBom && parsed.output && path.resolve(parsed.mergeBom) === path.resolve(parsed.output)) throw Error('Choose an output path different from the original product BOM.');
  if(parsed.bomInput&&parsed.metadataTemplate)throw new Error('--bom-input cannot be combined with --metadata-template.');
  if(parsed.bomInput&&parsed.bomInputTemplate)throw new Error('--bom-input and --bom-input-template are mutually exclusive.');
  if((parsed.bomInput||parsed.bomInputTemplate)&&(!['audit','gguf'].includes(parsed.command)||!['cyclonedx','spdx','spdx-3.0.1'].includes(parsed.outputFormat)))throw new Error('BOM input requires audit/gguf and a CycloneDX or SPDX output format.');
  if(parsed.bomInputTemplate&&(parsed.metadata||parsed.metadataTemplate||parsed.gate!=='none'||parsed.failOn!=='none'||parsed.policyProfile||parsed.policyOutput||parsed.reviewPolicy))throw new Error('BOM input templates cannot be combined with provenance or gate evaluation.');
  if (parsed.metadata && parsed.metadataTemplate) throw new Error("--metadata and --metadata-template are mutually exclusive.");
  if (parsed.metadataTemplate && !["omop", "generic"].includes(parsed.metadataTemplate)) throw new Error("--metadata-template must be omop or generic.");
  if (parsed.metadataTemplate && (parsed.gate !== "none" || parsed.failOn !== "none" || parsed.policyProfile || parsed.policyOutput || parsed.weightBaseline || parsed.weightOptions || parsed.weightMapping || parsed.outputFormat === "cyclonedx")) throw new Error("--metadata-template creates JSON input only; it cannot evaluate gates, compare weights or export a BOM.");
  if ((parsed.metadata || parsed.metadataTemplate) && (parsed.tensorTable || parsed.encodingInventory || parsed.listSections || ["envelope", "sarif", "spdx", "spdx-3.0.1"].includes(parsed.outputFormat))) throw new Error("Metadata requires summary, json, json-compact or cyclonedx output without a tensor-only projection.");
  if (parsed.weightBaseline && !parsed.weightAnalysis && !parsed.weightOptions && !parsed.weightMapping && /\.onnx(?:[?#].*)?$/i.test(parsed.input)) {
    if(parsed.lineageBaseline)throw Error("Choose --weight-baseline or --lineage-baseline.");
    parsed.lineageBaseline=parsed.weightBaseline;parsed.weightBaseline="";
  }
  if (parsed.weightBaseline || parsed.weightOptions || parsed.weightMapping) parsed.weightAnalysis = true;
  if(parsed.lineageBaseline && !["audit"].includes(parsed.command))throw Error("--lineage-baseline applies only to audit.");
  if(parsed.changePolicy && parsed.command!=="diff")throw Error("--change-policy applies only to diff.");
  if((Object.keys(parsed.inputShapes).length||parsed.fp16Risk) && parsed.command!=="audit")throw Error("--input-shape and --fp16-risk apply only to audit.");
  if((parsed.lineageImportance||parsed.lineagePolicy||parsed.lineageMethodExplicit||parsed.lineageBiasMethod||parsed.lineageMapping||parsed.lineageDeclaration||parsed.lineageControls||parsed.foldBatchNorm)&&!(parsed.command==="lineage"||parsed.command==="diff"||parsed.command==="audit"&&parsed.lineageBaseline))throw Error("Lineage options require lineage, diff, or audit --lineage-baseline.");
  if(parsed.lineagePolicy&&!LINEAGE_POLICIES.includes(parsed.lineagePolicy))throw Error("Unknown lineage acceptance policy.");
  if(!LINEAGE_METHODS.includes(parsed.lineageMethod))throw Error("Unknown lineage method.");
  if (parsed.weightMapping && !parsed.weightBaseline) throw new Error("--weight-mapping requires --weight-baseline.");
  if (parsed.activationBaseline && !parsed.activationEvidence) throw new Error("--activation-baseline requires --activation-evidence.");
  if ((parsed.weightAnalysis || parsed.activationEvidence) && !["audit", "gguf"].includes(parsed.command)) throw new Error("Numerical IR options apply only to audit or gguf.");
  if (parsed.command === "capabilities") {
    validateCapabilitiesInvocation(parsed);
    await preflightOutputDestinations(parsed);
    const capabilities = buildCliCapabilities(VERSION, { defaultTarget: DEFAULT_TARGET, deltaTargets: DEFAULT_DELTA_TARGETS });
    if (parsed.outputFormat === "agent-text") {
      const text = buildAgentCapabilitiesText(capabilities);
      if (parsed.output && parsed.output !== "-") await writeOutputAtomically(parsed.output, text, { noClobber: parsed.noClobber, protectedInputs: outputProtectedInputs(parsed) });
      else process.stdout.write(text);
      return;
    }
    const document = parsed.outputFormat === "agent-json" ? buildAgentCapabilities(capabilities) : capabilities;
    return emitDocument(parsed, document, () => buildCapabilitiesSummary(capabilities));
  }
  if (parsed.command === "integrate") {
    validateAgentIntegrationInvocation(parsed);
    const document = await manageAgentIntegration({
      action: parsed.integrationAction,
      target: parsed.integrationTarget || null,
      apply: parsed.apply,
      version: VERSION,
    });
    return emitDocument(parsed, document, () => buildAgentIntegrationSummary(document));
  }
  // The MCP server is a transport, not an analysis command: it produces no
  // evidence document of its own and therefore declares no output contract in
  // deepbom.cli_capabilities.v1. Every request it serves re-enters this CLI.
  if (parsed.command === "mcp") {
    validateStandaloneCommand(parsed, "mcp", { allowInput: false });
    return runMcpServer({ cliEntry: process.argv[1], version: VERSION });
  }
  if (parsed.command === "self-test") {
    validateStandaloneCommand(parsed, "self-test", { allowInput: false });
    await preflightOutputDestinations(parsed);
    return runSelfTest(parsed);
  }
  if (parsed.command === "batch") {
    validateBatchInvocation(parsed);
    await preflightOutputDestinations(parsed);
    const document = await runBatchCommand(parsed);
    await emitDocument(parsed, document, () => buildBatchSummary(document));
    if (document.failed_count > 0) process.exitCode = 1;
    return;
  }
  if (parsed.command === "explain-rule") {
    validateStandaloneCommand(parsed, "explain-rule", { allowInput: true });
    await preflightOutputDestinations(parsed);
    const document = parsed.listRules || !parsed.input
      ? { schema: "deepbom.rule_explanation_index.v1", rules: listRuleExplanations() }
      : explainRule(parsed.input);
    return emitDocument(parsed, document, () => buildRuleExplanationSummary(document));
  }
  if (parsed.command === "accelerator") {
    validateAcceleratorInvocation(parsed);
    await preflightOutputDestinations(parsed);
    const profile = await collectNvidiaAcceleratorProfile({
      collectorVersion: VERSION,
      deviceIndex: parsed.deviceIndex,
      includeDeviceIdentifiers: parsed.includeDeviceIdentifiers,
    });
    return emitDocument(parsed, profile, () => buildAcceleratorSummary(profile));
  }
  if (!parsed.input) throw new Error("An artifact path is required.");
  validateInvocation(parsed);
  await preflightOutputDestinations(parsed);
  const targetBinding = await resolveTargetBinding(parsed);
  if (parsed.command === "lineage") return runLineageCommand(parsed, targetBinding);
  if (parsed.command === "diff") return runDiffCommand(parsed, targetBinding);

  let resolvedSource = await resolveCliArtifactSource(parsed.input, parsed);
  resolvedSource = await resolveHuggingFaceSafeTensorsClosure(parsed.input, resolvedSource, remoteResolveOptions(parsed));
  const inputPath = resolvedSource.path;
  const input = resolvedSource.virtual_bundle_members
    ? await loadCliBundleMembers(resolvedSource.virtual_bundle_members, "remote-model")
    : await loadCliInput(inputPath);
  if (!resolvedSource.acquisition) await verifyExpectedCliFile(input, parsed.expectedSha256);
  const filename = input.filename;
  const detectedFormat = input.kind === "file" ? detectModelFormat(filename, input.prefix) : "package";
  if (parsed.tensorTable && detectedFormat !== "gguf") {
    throw new Error("--tensors is valid only with the gguf command or a GGUF artifact shorthand.");
  }
  let scanPolicy = resolveScanPolicy((parsed.tensorTable || parsed.encodingInventory) && !parsed.scanExplicit
    && ["gguf", "safetensors"].includes(detectedFormat) ? "structure" : parsed.scan, detectedFormat, input);
  if ((parsed.targetProfile || parsed.targetExplicit) && input.kind === "file" && detectedFormat !== "tflite") {
    throw new Error(`${parsed.targetProfile ? "--target-profile" : "--target"} applies only to TFLite artifacts, received ${detectedFormat}.`);
  }
  if (parsed.externalDataRoot && input.kind !== "file") throw new Error("--external-data-dir applies only to an ONNX or ExecuTorch PTE file.");
  if (parsed.executorchBuild && (input.kind !== "file" || detectedFormat !== "executorch")) {
    throw new Error("--executorch-build applies only to an ExecuTorch PTE artifact.");
  }
  if (input.kind === "file" && ["unsupported", "pytorch_pickle"].includes(detectedFormat)) {
    throw new Error(`Unsupported artifact format: ${detectedFormat}`);
  }
  const execuTorchBuild = parsed.executorchBuild
    ? await readJsonSidecar(parsed.executorchBuild, "executorch_selected_build_attestation") : null;
  const acceleratorProfile = parsed.acceleratorProfile
    ? await readJsonSidecar(parsed.acceleratorProfile, "nvidia_accelerator_profile") : null;
  const reviewPolicyInput = parsed.reviewPolicy
    ? await readJsonSidecar(parsed.reviewPolicy, "review_policy") : null;
  const coreMlComputePlanInput = parsed.coreMlComputePlan
    ? await readJsonSidecar(parsed.coreMlComputePlan, "coreml_compute_plan") : null;
  const edgeTpuCompilerInput = parsed.edgeTpuCompilerEvidence
    ? await readJsonSidecar(parsed.edgeTpuCompilerEvidence, "edgetpu_compiler_evidence") : null;
  const liteRtQualcommInput = parsed.liteRtQualcommEvidence
    ? await readJsonSidecar(parsed.liteRtQualcommEvidence, "litert_qualcomm_compiler_dispatch_evidence") : null;
  const conversionReceiptInput = parsed.conversionReceipt
    ? await readJsonSidecar(parsed.conversionReceipt, "conversion_receipt") : null;
  let preanalyzedOnnx = null;
  if (input.kind === "file" && detectedFormat === "onnx" && resolvedSource.acquisition?.source?.kind === "huggingface" && !parsed.externalDataRoot) {
    const bytes = await readCliFileBytes(input);
    preanalyzedOnnx = analyzeOnnxModel(bytes, filename);
    const locations = [...new Set((preanalyzedOnnx?.onnx_external_data?.tensors || [])
      .map((row) => String(row.normalized_location || "")).filter(Boolean))].sort();
    if (locations.length) resolvedSource = await resolveHuggingFaceOnnxExternalDataClosure(
      parsed.input, resolvedSource, locations, remoteResolveOptions(parsed),
    );
    if (resolvedSource.external_data_members) {
      scanPolicy = resolveOnnxExternalAutoScanPolicy(scanPolicy, parsed.scan, preanalyzedOnnx, resolvedSource.closure);
    }
  }
  let analysis = await analyzeArtifact({
    input,
    filename,
    format: detectedFormat,
    target: targetBinding.value,
    externalDataRoot: parsed.externalDataRoot || resolvedSource.closure?.model_root || "",
    execuTorchBuild,
    scanPolicy,
    preanalyzedOnnx,
    tfMetagraph: parsed.tfMetagraph,
    externalDataMembers: resolvedSource.external_data_members,
  });
  analysis = normalizeAnalysisSummaryContract(analysis);
  const format = String(analysis.format || detectedFormat).toLowerCase();
  if (["unsupported", "pytorch_pickle"].includes(format)) {
    throw new Error(`Unsupported artifact format: ${format}`);
  }
  if (parsed.targetProfile && format !== "tflite") {
    throw new Error(`--target-profile applies only to TFLite artifacts, received ${format}.`);
  }
  if (parsed.targetExplicit && format !== "tflite") {
    throw new Error(`--target applies only to TFLite artifacts, received ${format}.`);
  }
  if (parsed.contract && parsed.command !== "verify") throw new Error("--contract is valid only with the verify command.");
  if (parsed.request && parsed.command !== "explore") throw new Error("--request is valid only with the explore command.");
  if (parsed.externalDataRoot && !["onnx", "executorch"].includes(format)) {
    throw new Error("--external-data-dir applies only to an ONNX or ExecuTorch PTE file.");
  }
  if (parsed.executorchBuild && (format !== "executorch" || analysis.executorch_container !== "pte")) {
    throw new Error("--executorch-build applies only to an ExecuTorch PTE artifact.");
  }
  if (parsed.command === "gguf" && format !== "gguf") {
    throw new Error(`The gguf command requires a GGUF artifact, received ${format}.`);
  }
  if (parsed.encodingInventory && !["gguf", "safetensors", "onnx", "tflite"].includes(format)) {
    throw new Error(`--encoding-inventory requires GGUF, SafeTensors, ONNX, or TFLite tensor evidence, received ${format}.`);
  }
  const llmScenarioRequested = parsed.context || parsed.batch !== 1 || parsed.stateBits !== 16
    || parsed.memoryMib || parsed.images || parsed.tokensPerImage;
  if (llmScenarioRequested && !["tflite", "onnx", "gguf", "safetensors"].includes(format)) {
    throw new Error("LLM token-budget options require a TFLite, ONNX, GGUF, or SafeTensors artifact with a statically derived KV-state contract.");
  }
  if (!parsed.context && (parsed.batch !== 1 || parsed.stateBits !== 16 || parsed.memoryMib || parsed.images || parsed.tokensPerImage)) {
    throw new Error("--batch, --state-bits, --memory-mib, --images, and --tokens-per-image require --context.");
  }
  if ((parsed.images > 0) !== (parsed.tokensPerImage != null)) {
    throw new Error("--images and --tokens-per-image must be provided together.");
  }
  const artifact = input.kind === "file"
    ? { ...(await identifyCliFile(input)), format }
    : packageIdentity(analysis, format, filename);
  if (parsed.expectedSha256 && !resolvedSource.acquisition && artifact.sha256 !== parsed.expectedSha256) {
    throw new Error(`Artifact SHA-256 mismatch: expected ${parsed.expectedSha256}, observed ${artifact.sha256}.`);
  }
  if (resolvedSource.acquisition && !resolvedSource.virtual_bundle_members
      && artifact.sha256 !== resolvedSource.acquisition.file.sha256) {
    throw new Error("Analyzed artifact SHA-256 differs from the remote acquisition receipt.");
  }
  enforceArtifactIdentity(analysis, artifact);
  if (conversionReceiptInput) {
    analysis.conversion_receipt = bindConversionReceipt(conversionReceiptInput.document, {
      filename: artifact.filename,
      format: artifact.format,
      sha256: artifact.sha256,
      byte_length_decimal: String(artifact.size),
    }, { receiptFileSha256: conversionReceiptInput.sha256 });
  }
  analysis.cli_scan_policy = scanPolicy;
  analysis.artifact_set = buildCliArtifactSet(artifact, resolvedSource.acquisition, analysis, resolvedSource.closure);
  if (format === "onnx") attachOnnxContractConflictCapsule(analysis);
  analysis.accelerator_bindings = [];
  if (format === "tflite") {
    analysis.cpu_cost_target_binding = buildCpuCostTargetBinding(analysis.target_profile, {
      bindingSource: targetBinding.bindingSource,
      sourceInput: targetBinding.evidence,
    });
    if (targetBinding.evidence) {
      analysis.cli_target_profile_input = {
        ...targetBinding.evidence,
        resolved_target_id: analysis.target_profile?.id || null,
        resolved_target_profile_sha256: analysis.target_profile?.profile_sha256 || null,
      };
    }
  }
  const artifactSha256 = artifact.sha256;
  if (coreMlComputePlanInput) {
    if (format !== "coreml") throw new Error("--coreml-compute-plan applies only to a Core ML artifact or package.");
    analysis.coreml_compute_plan = parseCoreMlComputePlanDocument(coreMlComputePlanInput.document, analysis, {
      fileSha256: coreMlComputePlanInput.sha256,
    });
    analysis.accelerator_bindings.push(buildCoreMlAcceleratorBinding(analysis, analysis.coreml_compute_plan));
  }
  if (edgeTpuCompilerInput) {
    if (format !== "tflite") throw new Error("--edgetpu-compiler-evidence applies only to a TFLite artifact.");
    analysis.edgetpu_compiler_evidence = parseEdgeTpuCompilerEvidence(edgeTpuCompilerInput.document, analysis, {
      fileSha256: edgeTpuCompilerInput.sha256,
    });
    analysis.accelerator_bindings.push(buildEdgeTpuAcceleratorBinding(analysis, analysis.edgetpu_compiler_evidence));
  }
  if (liteRtQualcommInput) {
    if (format !== "tflite") throw new Error("--litert-qualcomm-evidence applies only to a TFLite artifact.");
    analysis.litert_qualcomm_evidence = parseLiteRtQualcommEvidence(liteRtQualcommInput.document, analysis, {
      fileSha256: liteRtQualcommInput.sha256,
    });
    analysis.accelerator_bindings.push(buildLiteRtQualcommAcceleratorBinding(analysis, analysis.litert_qualcomm_evidence));
  }
  if (["onnx", "tflite"].includes(format)) analysis.on_device_llm = buildOnDeviceLlmContract(analysis);
  if (parsed.llmMemoryProfile && !["gguf", "safetensors"].includes(format)) {
    throw new Error("--llm-memory-profile applies only to GGUF or SafeTensors artifacts with an exact layer-storage contract.");
  }
  if ((parsed.tensorrtLlmConfig || parsed.tensorrtLlmBinding) && format !== "safetensors") {
    throw new Error("--tensorrt-llm-config and --tensorrt-llm-binding apply only to a SafeTensors artifact in this CLI surface.");
  }
  if (parsed.tensorrtLlmConfig) {
    const sidecars = { tensorrt_llm_engine_config: await readJsonSidecar(parsed.tensorrtLlmConfig, "tensorrt_llm_engine_config") };
    if (parsed.tensorrtLlmBinding) sidecars.tensorrt_llm_binding = await readJsonSidecar(parsed.tensorrtLlmBinding, "tensorrt_llm_binding");
    analysis.on_device_llm = buildOnDeviceLlmContract(analysis, { sidecars });
  } else if (parsed.tensorrtLlmBinding) {
    throw new Error("--tensorrt-llm-binding requires --tensorrt-llm-config.");
  }
  if (parsed.llmMemoryProfile) {
    if (!analysis.on_device_llm) analysis.on_device_llm = buildOnDeviceLlmContract(analysis);
    const sidecar = await readJsonSidecar(parsed.llmMemoryProfile, "llm_static_memory_profile");
    analysis.on_device_llm.static_memory_placement = buildLlmStaticMemoryPlacement(analysis.on_device_llm, analysis, sidecar);
  }
  if (parsed.context) {
    if (!analysis.on_device_llm) analysis.on_device_llm = buildOnDeviceLlmContract(analysis);
    const scenario = buildCliLlmTokenBudgetScenario(analysis, parsed.context, {
      imageCount: parsed.images,
      tokensPerImage: parsed.tokensPerImage,
      batchSize: parsed.batch,
      stateBits: parsed.stateBits,
      memoryMib: parsed.memoryMib,
    });
    analysis.llm_token_budget_scenario = scenario;
    analysis.cli_context_scenario = scenario;
  }
  if ((parsed.tensorrtProfile || parsed.tensorrtParserEvidence || parsed.tensorrtEngineInspector) && format !== "onnx") {
    throw new Error("--tensorrt-profile, --tensorrt-parser-evidence, and --tensorrt-engine-inspector apply only to ONNX artifacts.");
  }
  if (format === "onnx") {
    const parserEvidence = parsed.tensorrtParserEvidence ? await readJsonDocument(parsed.tensorrtParserEvidence) : null;
    const engineInspectorEvidence = parsed.tensorrtEngineInspector ? await readJsonDocument(parsed.tensorrtEngineInspector) : null;
    const buildProfile = parsed.tensorrtProfile
      ? await readJsonDocument(parsed.tensorrtProfile)
      : parserEvidence?.build_profile || null;
    analysis.tensorrt_static_preflight = buildTensorRtStaticPreflight(analysis, buildProfile, parserEvidence, engineInspectorEvidence);
    const tensorRtBinding = buildTensorRtAcceleratorBinding(analysis, analysis.tensorrt_static_preflight);
    if (tensorRtBinding) analysis.accelerator_bindings.push(tensorRtBinding);
  }
  if (acceleratorProfile) {
    analysis.accelerator_profile_binding = buildNvidiaAcceleratorProfileBinding(analysis, acceleratorProfile, {
      deviceIndex: parsed.acceleratorDeviceIndex,
    });
    analysis.accelerator_bindings.push(buildNvidiaHostAcceleratorBinding(analysis, analysis.accelerator_profile_binding));
  } else if (parsed.acceleratorDeviceIndex != null) {
    throw new Error("--accelerator-device requires --accelerator-profile.");
  }
  analysis.accelerator_bindings = mergeAcceleratorBindings(
    analysis.accelerator_bindings,
    buildTfliteAcceleratorBindings(analysis),
    buildTfliteAdditionalAcceleratorBindings(analysis),
  );
  const reviewPolicy = reviewPolicyInput ? validateReviewPolicy(reviewPolicyInput.document) : null;
  if (reviewPolicy) {
    analysis.policy_identity = {
      schema: reviewPolicy.schema,
      policy_sha256: reviewPolicy.policy_sha256,
      source_file_sha256: reviewPolicyInput.sha256,
      mode: reviewPolicy.mode,
    };
  } else if (parsed.policyProfile) {
    analysis.policy_identity = {
      schema: "deepbom.gate_policy_profile.v1",
      profile: parsed.policyProfile,
      mode: "builtin_evidence_gate",
    };
  }
  if (Object.keys(parsed.inputShapes).length) {
    if(format!=="onnx")throw Error("--input-shape currently requires ONNX.");
    const {deriveOnnxInputShapeProjection}=await import("../web/lib/onnx-mac-scenario.js");
    analysis.mac_assessment.input_shape_projection=deriveOnnxInputShapeProjection(analysis,parsed.inputShapes);
  }
  if(parsed.lineageBaseline){
    const baseline=await analyzeDiffArtifact(parsed.lineageBaseline,{...parsed,targetExplicit:false,targetProfile:""},targetBinding);
    analysis.weight_lineage=await compareOnnxWeights(baseline,{input,analysis,format},parsed);
    if(parsed.lineagePolicy)analysis.weight_lineage_policy=assessLineagePolicy(analysis.weight_lineage,parsed.lineagePolicy);
  }
  if(parsed.fp16Risk){
    if(format!=="onnx")throw Error("--fp16-risk currently requires ONNX.");
    const {inspectOnnxFp16Risk}=await import("../web/lib/weight-lineage.js");
    analysis.fp16_conversion_risk=await inspectOnnxFp16Risk(input.file,analysis);
  }
  const artifactIrContext = getArtifactIrContext(analysis, {
    ...artifact, artifact_set_sha256: analysis.artifact_set?.artifact_set_sha256 || null,
  });
  const analysisView = requireArtifactIrConsumerView(artifactIrContext?.primary_view);
  if (parsed.metadataTemplate) {
    if (parsed.sections.length || parsed.pointer || parsed.weightAnalysis || parsed.activationEvidence) throw new Error("--metadata-template cannot be combined with analysis selection or numerical evidence.");
    const template = metadataTemplate(artifactIrContext.model_ir, parsed.metadataTemplate);
    return emitDocument({ ...parsed, json: true, outputFormat: "analysis" }, template, () => `${JSON.stringify(template, null, 2)}\n`);
  }
  if (parsed.metadata) {
    const { document: metadata } = await readJsonSidecar(parsed.metadata, "evidence metadata", 2 * 1024 * 1024);
    const observations = await observeLocalEvidence(metadata, parsed.evidenceFiles);
    analysis.provenance_ir = buildProvenanceIr(artifactIrContext.model_ir, metadata, { observations });
  }
  if (parsed.weightAnalysis || parsed.activationEvidence) {
    if (!["audit", "gguf"].includes(parsed.command) || parsed.outputFormat !== "analysis" || parsed.summary || parsed.tensorTable) throw new Error("Optional numerical IR requires audit/gguf with --output-format json (or json-compact).");
    const { buildActivationIr, buildNumericalEvidenceBundle } = await import("../web/lib/activation-ir.js");
    if (parsed.weightAnalysis) {
      const weightSource = input.kind === "file" ? input.file : createArtifactPayloadSource(analysis, input.files);
      const { collectWeightAnalysis, compareWeightAnalyses } = await import("../web/lib/weight-analysis.js");
      const options = parsed.weightOptions ? (await readJsonSidecar(parsed.weightOptions, "weight options")).document : {};
      await weightSource.assertUnchanged?.();
      const numerical = await collectWeightAnalysis(artifactIrContext.model_ir, analysis, weightSource, { options });
      analysis.weight_ir = numerical.weight_ir;
      analysis.weight_analysis = numerical.weight_analysis;
      if (parsed.weightBaseline) {
        const baseline = await analyzeDiffArtifact(parsed.weightBaseline, { ...parsed, targetExplicit: false, targetProfile: "" }, targetBinding);
        const baselineSource = baseline.input.kind === "file" ? baseline.input.file : createArtifactPayloadSource(baseline.analysis, baseline.input.files);
        await baselineSource.assertUnchanged?.();
        const prior = await collectWeightAnalysis(baseline.artifactIrContext.model_ir, baseline.analysis, baselineSource, { options: { ...options, tensor_ids: [], axes: {} } });
        await baselineSource.assertUnchanged?.();
        const mapping = parsed.weightMapping ? (await readJsonSidecar(parsed.weightMapping, "weight comparison mapping")).document : [];
        analysis.weight_comparison = compareWeightAnalyses(prior, numerical, { mapping });
      }
      await weightSource.assertUnchanged?.();
    }
    if (parsed.activationEvidence) analysis.activation_ir = buildActivationIr(artifactIrContext.model_ir, (await readJsonSidecar(parsed.activationEvidence, "activation capture")).document);
    if (parsed.activationBaseline) analysis.activation_baseline_ir = buildActivationIr(artifactIrContext.model_ir, (await readJsonSidecar(parsed.activationBaseline, "reference activation capture")).document);
    const { buildNumericalDetails } = await import("../web/lib/numerical-details.js");
    analysis.numerical_details = buildNumericalDetails(artifactIrContext.model_ir, { weightIr: analysis.weight_ir, activationIr: analysis.activation_ir, baselineActivationIr: analysis.activation_baseline_ir });
    analysis.numerical_evidence_bundle = buildNumericalEvidenceBundle(artifactIrContext.model_ir, analysis.weight_ir, analysis.activation_ir);
  }

  if (parsed.command === "graph") return runGraphCommand(parsed, artifactIrContext);
  if (parsed.command === "visualize") return runVisualizationCommand(parsed, artifactIrContext);
  if (parsed.command === "model-summary") return runModelSummaryCommand(parsed, artifactIrContext);
  if (parsed.command === "placement") return runPlacementCommand(parsed, analysisView, artifact);

  if (parsed.command === "verify") return runVerifyCommand(parsed, analysisView, artifact, artifactIrContext);
  if (parsed.command === "contract") return runContractCaptureCommand(parsed, analysisView, artifact);
  if (parsed.command === "explore") return runExploreCommand(parsed, analysisView, artifact, input, targetBinding.value);

  const generatedAt = resolveGenerationTimestamp(parsed.timestamp);
  const { envelope, summary: reviewSummary } = finishArtifactEvidenceWorkflow(artifactIrContext, {
        hash: artifactSha256,
        fileSizeBytes: artifact.size,
        filename: artifact.filename,
        generatedAt,
        provenance: {
          analyzer: "DEEPBOM",
          version: VERSION,
          command: parsed.command,
          target_profile_id: analysis.target_profile?.id || null,
        },
      });
  const policyResult = reviewPolicy
    ? evaluateReviewPolicy(envelope, reviewPolicy, {
        analyzerVersion: VERSION,
        rulepackVersion: analysis.rulepack_version || null,
        evaluatedAt: generatedAt || new Date().toISOString(),
        sourceFileSha256: reviewPolicyInput.sha256,
      })
    : parsed.policyProfile
      ? evaluateGatePolicyProfile(envelope, parsed.policyProfile)
      : parsed.gate === "defects"
        ? evaluateDefectGate(envelope)
        : parsed.failOn !== "none" ? evaluateFindingPolicy(envelope, parsed.failOn) : null;
  const bomStandard={'cyclonedx':'cyclonedx-1.7','spdx':'spdx-2.3','spdx-3.0.1':'spdx-3.0.1'}[parsed.outputFormat];
  if(parsed.bomInputTemplate)return emitDocument(parsed,bomInputTemplate(envelope,bomStandard),()=> '');
  const bomInput=parsed.bomInput?bindBomInput(await readBomDeclaration(parsed.bomInput),envelope,bomStandard):null;
  let completeDocument = parsed.outputFormat === "cyclonedx"
    ? buildMlBomDocument(analysisView, {
        hash: artifactSha256,
        fileSizeBytes: artifact.size,
        timestamp: generatedAt || new Date().toISOString(),
        ...(analysis.target_profile ? {
          target: analysis.target_profile,
          targetId: analysis.target_profile.id,
        } : {}),
        artifactIr: artifactIrContext.artifact_ir,
      })
    : ["spdx", "spdx-3.0.1"].includes(parsed.outputFormat)
      ? buildSpdxArtifactDocument(envelope, {aiPackageDeclaration:bomInput?.ai_package,version:parsed.outputFormat === "spdx" ? "2.3" : "3.0.1", generatedAt:generatedAt || new Date().toISOString()})
    : parsed.outputFormat === "envelope"
      ? envelope
      : parsed.outputFormat === "sarif"
        ? buildSarifDocument(envelope, { version: VERSION, policyResult })
        : analysis;
  if (parsed.outputFormat === "cyclonedx" && analysis.provenance_ir) completeDocument = projectProvenanceToCycloneDx(completeDocument, analysis.provenance_ir, artifactIrContext.model_ir);
  if(bomInput)completeDocument=applyBomInput(completeDocument,bomInput,envelope);
  if(bomStandard){completeDocument=await buildBomVariant(completeDocument,{variant:parsed.bomVariant||'extended',analysis,evidence:{envelope,artifact_ir:artifactIrContext.artifact_ir,model_ir:artifactIrContext.model_ir,bom_input:bomInput}});validateStandardBom(completeDocument,bomStandard);}
  let mergeReceipt = null;
  if (parsed.mergeBom) {
    const {mergeModelBom,BOM_MERGE_LIMIT}=await import('../web/lib/bom-integration.js');
    const base=await readJsonSidecar(parsed.mergeBom,'product BOM',BOM_MERGE_LIMIT);
    if(parsed.expectedBomSha256 && base.sha256!==parsed.expectedBomSha256.toLowerCase())throw Error('Product BOM SHA-256 mismatch.');
    const merged=await mergeModelBom(base.document,completeDocument,{relationship:parsed.bomRelationship||'inventory',generatedAt:generatedAt||new Date().toISOString()});
    completeDocument=merged.document;mergeReceipt=merged.receipt;
  }
  if (parsed.mcpBomExport) {
    validateStandardBom(completeDocument,bomStandard);
    const data=Buffer.from(JSON.stringify(completeDocument,null,2)+'\n');
    const spdx3=parsed.outputFormat==='spdx-3.0.1';
    completeDocument={schema:'deepbom.bom_export.v1',validation:{native_schema_and_references:'pass',declarations_verified:false},artifact_sha256:artifactSha256,format:parsed.outputFormat,bom_variant:parsed.bomVariant||'extended',filename:parsed.outputFormat==='cyclonedx'?(parsed.mergeBom?'product.cdx.json':'model.cdx.json'):spdx3?'model.spdx3.jsonld':'model.spdx.json',mime_type:parsed.outputFormat==='cyclonedx'?'application/vnd.cyclonedx+json; version=1.7':spdx3?'application/ld+json':'application/spdx+json',byte_length:data.length,file_sha256:createHash('sha256').update(data).digest('hex'),merged:Boolean(parsed.mergeBom),merge_receipt:mergeReceipt,data_base64:data.toString('base64')};
  }

  const document = ["analysis", "summary"].includes(parsed.outputFormat)
    ? selectAnalysisOutput(completeDocument, parsed, reviewSummary, artifactIrContext)
    : completeDocument;
  await emitDocument(parsed, document, () => parsed.tensorTable
    ? (parsed.render === "markdown" ? buildTensorTableMarkdown(document) : buildTensorTable(document))
    : parsed.encodingInventory ? buildEncodingInventoryTable(document)
      : (parsed.render === "markdown" ? buildAuditMarkdown(reviewSummary) : buildHumanSummary(reviewSummary)) + (analysis.provenance_ir ? `\nMetadata links: ${analysis.provenance_ir.verdict.status}\nCoverage: ${JSON.stringify(provenanceSummary(analysis.provenance_ir))}\nMetadata relationships remain declared; publisher authenticity is not verified.\n` : ""));
  if (analysis.provenance_ir) process.exitCode = analysis.provenance_ir.verdict.status === "contradiction_observed" ? 2 : analysis.provenance_ir.verdict.status === "incomplete" ? 3 : 0;
  if(analysis.weight_lineage_policy){const d=analysis.weight_lineage_policy.decision;if(d==="REJECT")process.exitCode=2;else if(d==="HOLD"&&process.exitCode!==2)process.exitCode=3;}
  if (parsed.policyOutput) {
    await writeOutputAtomically(parsed.policyOutput, `${JSON.stringify(policyResult, null, parsed.compact ? 0 : 2)}\n`, { noClobber: parsed.noClobber, protectedInputs: outputProtectedInputs(parsed) });
  }
  if (policyResult?.status === "block") {
    const blockingCount = policyResult.blocking_finding_count ?? policyResult.finding_policy?.blocking_finding_count ?? 0;
    const threshold = policyResult.profile ?? policyResult.fail_on ?? policyResult.finding_policy?.fail_on ?? "configured policy";
    process.stderr.write(`deepbom: review policy blocked (${blockingCount} finding(s) at or above ${threshold}; coverage ${policyResult.coverage_status || "not evaluated"}).\n`);
    process.exitCode = 2;
  }
}

async function resolveTargetBinding(parsed) {
  if (!parsed.targetProfile) return {
    value: parsed.target || DEFAULT_TARGET,
    evidence: null,
    bindingSource: parsed.targetExplicit ? "explicit_id" : "default_assumption",
  };
  if (parsed.targetExplicit) throw new Error("--target and --target-profile are mutually exclusive.");
  const sidecar = await readJsonSidecar(parsed.targetProfile, "target_profile", MAX_TARGET_PROFILE_BYTES);
  const validated = validateCustomTargetSpec(sidecar.document);
  const normalized = canonicalJson(validated);
  return {
    value: JSON.stringify(validated),
    bindingSource: "profile_file",
    evidence: {
      schema: "deepbom.cli_target_profile_input.v1",
      filename: sidecar.path,
      byte_length: sidecar.byte_length,
      source_sha256: sidecar.sha256,
      normalized_profile_sha256: createHash("sha256").update(normalized, "utf8").digest("hex"),
      duplicate_key_validation: "complete",
    },
  };
}

function resolveCliArtifactSource(spec, parsed) {
  return resolveArtifactSource(spec, {
    cacheDir: parsed.cacheDir || undefined,
    expectedSha256: parsed.expectedSha256,
    offline: parsed.offline,
    maximumBytes: BigInt(parsed.maxDownloadGib) * 1024n * 1024n * 1024n,
  });
}

function remoteResolveOptions(parsed) {
  return {
    cacheDir: parsed.cacheDir || undefined,
    expectedSha256: parsed.expectedSha256,
    offline: parsed.offline,
    maximumBytes: BigInt(parsed.maxDownloadGib) * 1024n * 1024n * 1024n,
  };
}

function validateInvocation(parsed) {
  if (parsed.deviceIndex != null || parsed.includeDeviceIdentifiers) {
    throw new Error("--device and --include-device-identifiers apply only to accelerator collect nvidia.");
  }
  if (parsed.targetProfile && parsed.targetExplicit) throw new Error("--target and --target-profile are mutually exclusive.");
  if (parsed.contract && parsed.command !== "verify") throw new Error("--contract is valid only with the verify command.");
  if (parsed.bom && parsed.command !== "verify") throw new Error("--bom is valid only with the verify command.");
  if (parsed.componentRef && !parsed.bom) throw new Error("--component-ref requires --bom.");
  if (parsed.request && parsed.command !== "explore") throw new Error("--request is valid only with the explore command.");
  if ((parsed.sections.length || parsed.pointer || parsed.listSections) && !["audit", "gguf"].includes(parsed.command)) {
    throw new Error("--section, --pointer, and --list-sections are valid only with audit or gguf.");
  }
  if (parsed.tensorTable && !["audit", "gguf", "diff"].includes(parsed.command)) {
    throw new Error("--tensors is valid only with audit, gguf, or diff.");
  }
  if ((parsed.tensorOffset > 0 || parsed.tensorLimit !== null) && !parsed.tensorTable) {
    throw new Error("--tensor-offset and --tensor-limit require --tensors.");
  }
  if (parsed.encodingInventory && !["audit", "gguf"].includes(parsed.command)) throw new Error("--encoding-inventory is valid only with audit or gguf.");
  if (parsed.view && !["graph", "visualize"].includes(parsed.command)) throw new Error("--view is valid only with the graph or visualize command.");
  if (parsed.command === "verify" && Boolean(parsed.contract) === Boolean(parsed.bom)) {
    throw new Error("The verify command requires exactly one of --contract <json> or --bom <CycloneDX-1.7.json>.");
  }
  if (parsed.command === "contract" && parsed.contractAction !== "capture") {
    throw new Error("The contract command supports only: deepbom contract capture <artifact>.");
  }
  if (["diff","lineage"].includes(parsed.command) && !parsed.candidate) throw new Error("The diff command requires baseline and candidate artifacts.");
  if (parsed.executorchBuild && parsed.command !== "audit") throw new Error("--executorch-build is valid only with the audit command.");
  if (parsed.scanExplicit && ["verify", "diff", "explore"].includes(parsed.command)) {
    throw new Error(`--scan is not accepted by the ${parsed.command} command.`);
  }
  if (parsed.acceleratorProfile && !["audit", "gguf", "graph"].includes(parsed.command)) {
    throw new Error("--accelerator-profile is valid only with audit, gguf, or graph.");
  }
  if ((parsed.coreMlComputePlan || parsed.edgeTpuCompilerEvidence || parsed.liteRtQualcommEvidence)
      && !["audit", "graph", "placement"].includes(parsed.command)) {
    throw new Error("Compiled accelerator evidence is valid only with audit, graph, or placement.");
  }
  if ((parsed.reviewPolicy || parsed.policyProfile) && !["audit", "gguf"].includes(parsed.command)) {
    throw new Error("--policy and --review-policy are valid only with audit or gguf.");
  }
  if (parsed.acceleratorDeviceIndex != null && !parsed.acceleratorProfile) {
    throw new Error("--accelerator-device requires --accelerator-profile.");
  }
  const policySourceCount = Number(Boolean(parsed.policyProfile)) + Number(Boolean(parsed.reviewPolicy))
    + Number(parsed.failOnExplicit) + Number(parsed.gate !== "none");
  if (policySourceCount > 1) throw new Error("--policy, --gate, --review-policy, and --fail-on are mutually exclusive policy sources.");
  if (parsed.policyOutput && parsed.failOn === "none" && !parsed.reviewPolicy && !parsed.policyProfile && parsed.gate === "none") throw new Error("--policy-output requires --policy, --gate, --fail-on, or --review-policy.");
  if (parsed.noClobber && !parsed.output && !parsed.policyOutput) throw new Error("--no-clobber requires --output or --policy-output.");
  if (parsed.noClobber && parsed.output === "-" && !parsed.policyOutput) {
    throw new Error("--no-clobber cannot protect stdout; provide a file path with --output.");
  }
  if (parsed.policyOutput === "-") throw new Error("--policy-output requires a file path; use --output - for the primary document.");
  if (parsed.timestamp && parsed.command !== "contract" && parsed.outputFormat === "analysis" && parsed.failOn === "none" && parsed.gate === "none" && !parsed.policyProfile) {
    throw new Error("--timestamp applies only to envelope, CycloneDX, SARIF, or finding-policy evidence.");
  }
  if (["verify", "diff", "explore"].includes(parsed.command) && (parsed.failOn !== "none" || parsed.gate !== "none" || parsed.policyProfile || parsed.policyOutput)) {
    throw new Error(`The ${parsed.command} command does not accept finding-policy options.`);
  }
  if (["verify", "diff", "explore"].includes(parsed.command) && parsed.timestamp) {
    throw new Error(`The ${parsed.command} command does not accept --timestamp.`);
  }
  if (parsed.output && parsed.output !== "-" && parsed.policyOutput
      && path.resolve(parsed.output) === path.resolve(parsed.policyOutput)) {
    throw new Error("--output and --policy-output must identify different files.");
  }
  if (["verify", "diff", "explore"].includes(parsed.command)) assertCommandOutputFormat(parsed, parsed.command);
  if (parsed.command === "graph") {
    if (parsed.failOn !== "none" || parsed.gate !== "none" || parsed.policyProfile || parsed.policyOutput) throw new Error("The graph command does not accept finding-policy options.");
    if (parsed.timestamp) throw new Error("The graph command is deterministic and does not accept --timestamp.");
    if (parsed.contract || parsed.request) throw new Error("The graph command does not accept verify or redesign sidecars.");
  }
  if (parsed.command === "visualize") {
    if (parsed.failOn !== "none" || parsed.gate !== "none" || parsed.policyProfile || parsed.policyOutput || parsed.reviewPolicy) throw new Error("The visualize command does not accept finding-policy options.");
    if (parsed.timestamp) throw new Error("The visualize command is deterministic and does not accept --timestamp.");
    if (parsed.contract || parsed.request || parsed.bom) throw new Error("The visualize command does not accept verify, BOM, or redesign sidecars.");
  }
  if (parsed.command === "model-summary") {
    if (parsed.failOn !== "none" || parsed.gate !== "none" || parsed.policyProfile || parsed.policyOutput || parsed.reviewPolicy) throw new Error("The model-summary command does not accept finding-policy options.");
    if (parsed.timestamp) throw new Error("The model-summary command is deterministic and does not accept --timestamp.");
    if (parsed.contract || parsed.request || parsed.bom) throw new Error("The model-summary command does not accept verify, BOM, or redesign sidecars.");
  }
  if (parsed.command === "placement") {
    if (parsed.failOn !== "none" || parsed.gate !== "none" || parsed.policyProfile || parsed.policyOutput || parsed.reviewPolicy) throw new Error("The placement command does not accept finding-policy options.");
    if (parsed.timestamp) throw new Error("The placement command is deterministic and does not accept --timestamp.");
    if (parsed.contract || parsed.request) throw new Error("The placement command does not accept verify or redesign sidecars.");
    if (parsed.formatExplicit) throw new Error("The placement command emits deepbom.placement_comparison.v1; --format is not supported.");
  } else if (parsed.placementProfilesExplicit) {
    throw new Error("--profiles is valid only with the placement command.");
  }
}

async function runPlacementCommand(parsed, analysis, artifact) {
  const runtimeEvidence = analysis.coreml_compute_plan || null;
  const execution = buildExecutionPlacementEvidence(analysis, runtimeEvidence);
  const document = parsed.placementProfiles == null
    ? execution.placement_comparison
    : buildPlacementComparison(analysis, execution.static_profiles, { selectedProfileIds: parsed.placementProfiles });
  await emitDocument(parsed, document, () => buildPlacementSummary(document, artifact));
}

function outputProtectedInputs(parsed) {
  return ["input", "candidate", "targetProfile", "contract", "bom", "request", "reviewPolicy",
    "tensorrtProfile", "tensorrtParserEvidence", "tensorrtEngineInspector", "tensorrtLlmConfig",
    "tensorrtLlmBinding", "llmMemoryProfile", "conversionReceipt", "acceleratorProfile",
    "coreMlComputePlan", "edgeTpuCompilerEvidence", "liteRtQualcommEvidence", "executorchBuild",
    "lineageImportance", "lineageBaseline", "lineageMapping", "lineageDeclaration", "lineageControls",
    "changePolicy", "weightBaseline", "weightOptions", "weightMapping", "activationEvidence",
    "activationBaseline", "metadata", "evidenceFiles", "bomInput", "mergeBom"]
    .map(key => parsed[key]).filter(value => typeof value === "string" && value && !/^(?:https?|hf):\/\//i.test(value));
}

async function preflightOutputDestinations(parsed) {
  const paths = [parsed.output === "-" ? "" : parsed.output, parsed.policyOutput].filter(Boolean);
  for (const [index, outputPath] of paths.entries()) {
    await assertOutputPreservesInputs(outputPath, [...outputProtectedInputs(parsed), ...paths.filter((_, i) => i !== index)]);
  }
  if (!parsed.noClobber) return;
  for (const outputPath of paths) {
    if (await outputExists(outputPath)) throw new Error(`Output already exists: ${path.resolve(outputPath)}`);
  }
}

function validateCapabilitiesInvocation(parsed) {
  if (parsed.input) throw new Error("The capabilities command does not accept an artifact path.");
  assertNoOptions(parsed, [
    "targetProfile", "contract", "request", "context", "images", "tokensPerImage", "batch", "stateBits", "memoryMib", "tensorrtProfile",
    "tensorrtParserEvidence", "tensorrtEngineInspector", "tensorrtLlmConfig", "tensorrtLlmBinding",
    "llmMemoryProfile", "conversionReceipt", "acceleratorProfile", "coreMlComputePlan", "edgeTpuCompilerEvidence", "liteRtQualcommEvidence", "externalDataRoot", "executorchBuild", "policyOutput", "cacheDir", "expectedSha256", "offline",
  ], "capabilities");
  if (parsed.targetExplicit || parsed.failOn !== "none" || parsed.gate !== "none" || parsed.policyProfile) throw new Error("The capabilities command does not accept target or finding-policy options.");
  if (parsed.sections.length || parsed.pointer || parsed.listSections || parsed.tensorTable || parsed.encodingInventory) throw new Error("The capabilities command does not accept analysis-selection options.");
  if (parsed.deviceIndex != null || parsed.includeDeviceIdentifiers) throw new Error("The capabilities command does not accept NVIDIA collector options.");
  if (parsed.acceleratorDeviceIndex != null) throw new Error("The capabilities command does not accept --accelerator-device.");
  if (parsed.scanExplicit) throw new Error("The capabilities command does not accept --scan.");
  if (parsed.placementProfilesExplicit) throw new Error("The capabilities command does not accept --profiles.");
  if (parsed.maxDownloadExplicit) throw new Error("The capabilities command does not accept --max-download-gib.");
  if (parsed.timestamp) throw new Error("The capabilities command does not accept --timestamp.");
  if (parsed.noClobber && !parsed.output) throw new Error("--no-clobber requires --output.");
  if (parsed.noClobber && parsed.output === "-") throw new Error("--no-clobber cannot protect stdout; provide a file path with --output.");
  if (parsed.formatExplicit && parsed.outputFormat !== "agent-json") throw new Error("The capabilities command supports only --format agent-json.");
  if (parsed.outputFormat === "agent-json" && parsed.json) throw new Error("--format agent-json conflicts with --json.");
}

function validateBatchInvocation(parsed) {
  if (!parsed.input) throw new Error("The batch command requires a deepbom.batch_manifest.v1 path.");
  if (!parsed.batchOutputDir) throw new Error("The batch command requires --batch-output-dir <directory>.");
  if (parsed.candidate || parsed.targetExplicit || parsed.targetProfile || parsed.contract || parsed.request
      || parsed.sections.length || parsed.pointer || parsed.listSections || parsed.tensorTable || parsed.encodingInventory
      || parsed.scanExplicit || parsed.policyProfile || parsed.reviewPolicy || parsed.gate !== "none" || parsed.failOn !== "none"
      || parsed.context || parsed.batch !== 1 || parsed.stateBits !== 16 || parsed.memoryMib || parsed.images || parsed.tokensPerImage
      || parsed.offline || parsed.cacheDir || parsed.expectedSha256 || parsed.maxDownloadExplicit || parsed.timestamp) {
    throw new Error("The batch command accepts only its manifest, --batch-output-dir, JSON/compact output, --output, and --no-clobber.");
  }
  if (parsed.outputFormat !== "analysis") throw new Error("The batch command emits deepbom.batch_result.v1 and does not accept --output-format.");
}

async function runBatchCommand(parsed) {
  const manifestPath = path.resolve(parsed.input);
  const manifestBytes = await readFile(manifestPath);
  const manifest = parseStrictJson(new TextDecoder().decode(manifestBytes), "batch manifest");
  if (manifest.schema !== "deepbom.batch_manifest.v1" || !Array.isArray(manifest.artifacts)
      || !manifest.artifacts.length || manifest.artifacts.length > 10_000) {
    throw new Error("Batch manifest must be deepbom.batch_manifest.v1 with 1..10000 artifacts.");
  }
  const ids = new Set();
  const root = path.dirname(manifestPath);
  const outputRoot = path.resolve(parsed.batchOutputDir);
  await mkdir(outputRoot, { recursive: true });
  const results = [];
  for (const item of manifest.artifacts) {
    const id = String(item?.id || "");
    const relativePath = String(item?.path || "").replaceAll("\\", "/");
    const expectedSha256 = String(item?.expected_sha256 || "").toLowerCase();
    const scan = String(item?.scan || "auto").toLowerCase();
    const outputFormat = String(item?.output || "envelope").toLowerCase();
    if (!/^[a-z0-9][a-z0-9_.-]{0,127}$/i.test(id) || ids.has(id)) throw new Error(`Batch artifact id is invalid or duplicated: ${id || "<empty>"}.`);
    ids.add(id);
    if (!relativePath || relativePath.startsWith("/") || /^[A-Za-z]:/.test(relativePath)
        || relativePath.split("/").some((part) => !part || part === "." || part === "..")) {
      throw new Error(`Batch artifact ${id} path must be a safe manifest-relative path.`);
    }
    if (!/^[a-f0-9]{64}$/.test(expectedSha256)) throw new Error(`Batch artifact ${id} requires a lowercase expected_sha256.`);
    if (!["auto", "structure", "integrity", "full"].includes(scan)) throw new Error(`Batch artifact ${id} has an invalid scan policy.`);
    if (!["analysis", "envelope", "cyclonedx", "spdx", "spdx-3.0.1", "sarif"].includes(outputFormat)) throw new Error(`Batch artifact ${id} has an invalid output kind.`);
    const artifactPath = path.resolve(root, ...relativePath.split("/"));
    const containmentPrefix = root.endsWith(path.sep) ? root : `${root}${path.sep}`;
    if (artifactPath !== root && !artifactPath.startsWith(containmentPrefix)) throw new Error(`Batch artifact ${id} escapes the manifest directory.`);
    const outputPath = path.join(outputRoot, `${id}.json`);
    const childArgs = ["audit", artifactPath, "--scan", scan, "--expected-sha256", expectedSha256,
      "--output", outputPath, "--no-clobber", "--compact"];
    if (outputFormat !== "analysis") childArgs.push("--output-format", outputFormat);
    const completed = await runCliChild(childArgs);
    let outputSha256 = null;
    if (completed.status === 0) {
      const bytes = await readFile(outputPath);
      JSON.parse(new TextDecoder().decode(bytes));
      outputSha256 = createHash("sha256").update(bytes).digest("hex");
    }
    results.push({
      id,
      path: relativePath,
      expected_sha256: expectedSha256,
      scan,
      output: outputFormat,
      status: completed.status === 0 ? "pass" : "fail",
      exit_code: completed.status,
      output_file: completed.status === 0 ? `${id}.json` : null,
      output_sha256: outputSha256,
      diagnostic: completed.status === 0 ? null : completed.stderr.slice(0, 4096),
    });
  }
  const passed = results.filter((row) => row.status === "pass").length;
  const body = {
    schema: "deepbom.batch_result.v1",
    manifest: {
      filename: path.basename(manifestPath),
      sha256: createHash("sha256").update(manifestBytes).digest("hex"),
      artifact_count: manifest.artifacts.length,
    },
    execution: "sequential_bounded_child_processes",
    output_directory_name: path.basename(outputRoot),
    passed_count: passed,
    failed_count: results.length - passed,
    results,
    interpretation_boundary: "The batch result records deterministic per-artifact CLI outcomes. It does not combine artifacts into one model, infer lineage, or turn a policy result into release authorization.",
  };
  return { ...body, batch_result_sha256: createHash("sha256").update(canonicalJson(body)).digest("hex") };
}

function runCliChild(args) {
  const nodeHost = /^node(?:\.exe)?$/i.test(path.basename(process.execPath));
  const command = process.execPath;
  const commandArgs = nodeHost ? [process.argv[1], ...args] : args;
  return new Promise((resolve, reject) => {
    const child = spawn(command, commandArgs, { cwd: process.cwd(), env: process.env, windowsHide: true });
    let stderr = "";
    child.stderr.on("data", (chunk) => { if (stderr.length < 4096) stderr += String(chunk).slice(0, 4096 - stderr.length); });
    child.on("error", reject);
    child.on("close", (code) => resolve({ status: Number.isInteger(code) ? code : 1, stderr }));
  });
}

function validateAgentIntegrationInvocation(parsed) {
  if (!new Set(["install", "status", "remove"]).has(parsed.integrationAction)) throw new Error("The integrate command requires codex, claude-code, generic, status, or remove.");
  if (parsed.integrationAction !== "status" && !parsed.integrationTarget) throw new Error(`deepbom integrate ${parsed.integrationAction} requires a target.`);
  if (parsed.integrationAction === "status" && parsed.apply) throw new Error("deepbom integrate status does not accept --apply.");
  assertNoOptions(parsed, [
    "targetProfile", "contract", "request", "context", "images", "tokensPerImage", "batch", "stateBits", "memoryMib",
    "tensorrtProfile", "tensorrtParserEvidence", "tensorrtEngineInspector", "tensorrtLlmConfig", "tensorrtLlmBinding",
    "llmMemoryProfile", "conversionReceipt", "acceleratorProfile", "coreMlComputePlan", "edgeTpuCompilerEvidence",
    "liteRtQualcommEvidence", "externalDataRoot", "executorchBuild", "policyOutput", "reviewPolicy", "cacheDir",
    "expectedSha256", "offline",
  ], "integrate");
  if (parsed.input || parsed.candidate || parsed.targetExplicit || parsed.failOn !== "none" || parsed.gate !== "none" || parsed.policyProfile) {
    throw new Error("The integrate command does not accept artifact, target, or finding-policy options.");
  }
  if (parsed.sections.length || parsed.pointer || parsed.listSections || parsed.tensorTable || parsed.encodingInventory || parsed.scanExplicit || parsed.placementProfilesExplicit || parsed.maxDownloadExplicit || parsed.timestamp) {
    throw new Error("The integrate command does not accept analysis-selection, scan, placement, download, or timestamp options.");
  }
  if (parsed.outputFormat !== "analysis") throw new Error("The integrate command emits deepbom.agent_integration.v1 and does not accept --format.");
}

function validateAcceleratorInvocation(parsed) {
  if (parsed.input || parsed.candidate) throw new Error("The accelerator collect nvidia command does not accept an artifact path.");
  if (parsed.acceleratorAction !== "collect" || parsed.acceleratorProvider !== "nvidia") {
    throw new Error("The accelerator command requires: deepbom accelerator collect nvidia.");
  }
  assertNoOptions(parsed, [
    "targetProfile", "contract", "request", "context", "images", "tokensPerImage", "batch", "stateBits", "memoryMib", "tensorrtProfile",
    "tensorrtParserEvidence", "tensorrtEngineInspector", "tensorrtLlmConfig", "tensorrtLlmBinding",
    "llmMemoryProfile", "conversionReceipt", "acceleratorProfile", "coreMlComputePlan", "edgeTpuCompilerEvidence", "liteRtQualcommEvidence", "externalDataRoot", "executorchBuild", "policyOutput", "cacheDir", "expectedSha256", "offline",
  ], "accelerator collect nvidia");
  if (parsed.acceleratorDeviceIndex != null) throw new Error("The collector uses --device, not --accelerator-device.");
  if (parsed.gate !== "none" || parsed.policyProfile || parsed.sections.length || parsed.pointer || parsed.listSections || parsed.tensorTable || parsed.encodingInventory) throw new Error("The accelerator command does not accept gate or analysis-selection options.");
  if (parsed.scanExplicit) throw new Error("The accelerator collect nvidia command does not accept --scan.");
  if (parsed.placementProfilesExplicit) throw new Error("The accelerator collect nvidia command does not accept --profiles.");
  if (parsed.targetExplicit || parsed.failOn !== "none") throw new Error("The accelerator collect nvidia command does not accept target or finding-policy options.");
  if (parsed.maxDownloadExplicit) throw new Error("The accelerator collect nvidia command does not accept --max-download-gib.");
  if (parsed.timestamp) throw new Error("The accelerator collect nvidia command records its observation time and does not accept --timestamp.");
  if (parsed.noClobber && !parsed.output) throw new Error("--no-clobber requires --output.");
  if (parsed.noClobber && parsed.output === "-") throw new Error("--no-clobber cannot protect stdout; provide a file path with --output.");
  if (parsed.formatExplicit) throw new Error("The accelerator command emits deepbom.accelerator_profile.v1; --format is not supported.");
}

function validateStandaloneCommand(parsed, command, { allowInput }) {
  if (!allowInput && (parsed.input || parsed.candidate)) throw new Error(`The ${command} command does not accept an artifact path.`);
  if (parsed.candidate) throw new Error(`The ${command} command accepts at most one rule identifier.`);
  assertNoOptions(parsed, [
    "targetProfile", "contract", "request", "context", "images", "tokensPerImage", "batch", "stateBits", "memoryMib",
    "tensorrtProfile", "tensorrtParserEvidence", "tensorrtEngineInspector", "tensorrtLlmConfig", "tensorrtLlmBinding",
    "llmMemoryProfile", "conversionReceipt", "acceleratorProfile", "coreMlComputePlan", "edgeTpuCompilerEvidence",
    "liteRtQualcommEvidence", "externalDataRoot", "executorchBuild", "policyOutput", "reviewPolicy", "cacheDir",
    "expectedSha256", "offline",
  ], command);
  if (parsed.targetExplicit || parsed.failOn !== "none" || parsed.gate !== "none" || parsed.policyProfile) throw new Error(`The ${command} command does not accept target or finding-policy options.`);
  if (parsed.sections.length || parsed.pointer || parsed.listSections || parsed.tensorTable || parsed.encodingInventory) throw new Error(`The ${command} command does not accept analysis-selection options.`);
  if (parsed.deviceIndex != null || parsed.includeDeviceIdentifiers || parsed.acceleratorDeviceIndex != null) throw new Error(`The ${command} command does not accept device options.`);
  if (parsed.scanExplicit || parsed.placementProfilesExplicit || parsed.maxDownloadExplicit || parsed.timestamp) throw new Error(`The ${command} command does not accept scan, placement, download, or timestamp options.`);
  if (parsed.outputFormat !== "analysis") throw new Error(`The ${command} command emits its own evidence schema.`);
}

async function runSelfTest(parsed) {
  const checks = [];
  const wasmPath = await resolveRuntimeAsset("tflite_wasm_audit_bg.wasm");
  const wasm = await readFile(wasmPath);
  const wasmSha256 = createHash("sha256").update(wasm).digest("hex");
  await initializeTfliteWasm();
  checks.push({ id: "tflite_wasm_asset", status: runtime_guard() === 0 ? "pass" : "fail", sha256: wasmSha256 });

  const probePath = await resolveSelfTestProbePath();
  const probeBytes = await readFile(probePath);
  const probeSha256 = createHash("sha256").update(probeBytes).digest("hex");
  if (EXPECTED_SELF_TEST_SHA256 && probeSha256 !== EXPECTED_SELF_TEST_SHA256) {
    throw new Error("The packaged self-test probe failed its release SHA-256 check.");
  }
  const analysis = analyzeOnnxModel(probeBytes, "deepbom-self-test.onnx");
  enforceArtifactIdentity(analysis, {
    filename: "deepbom-self-test.onnx",
    format: "onnx",
    sha256: probeSha256,
    size: probeBytes.length,
  });
  analysis.artifact_set = buildSingleFileArtifactSet({
    filename: analysis.filename,
    format: analysis.format,
    sha256: probeSha256,
    byteLength: probeBytes.length,
  });
  const artifactIrContext = getArtifactIrContext(analysis, {
    filename: analysis.filename,
    format: analysis.format,
    sha256: probeSha256,
    size: probeBytes.length,
    artifact_set_sha256: analysis.artifact_set.artifact_set_sha256,
  });
  const envelope = buildArtifactEvidenceEnvelope(artifactIrContext.primary_view, {
    hash: probeSha256,
    fileSizeBytes: probeBytes.length,
    filename: analysis.filename,
  });
  const envelopeValidation = validateArtifactEvidenceEnvelope(envelope);
  checks.push({ id: "onnx_probe_analysis", status: analysis.operator_count > 0 ? "pass" : "fail", operator_count: analysis.operator_count });
  checks.push({ id: "artifact_evidence_envelope", status: envelopeValidation.valid ? "pass" : "fail", errors: envelopeValidation.errors });
  const cyclonedx = buildMlBomDocument(artifactIrContext.primary_view, {
    hash: probeSha256,
    fileSizeBytes: probeBytes.length,
    timestamp: "2000-01-01T00:00:00.000Z",
    artifactIr: artifactIrContext.artifact_ir,
  });
  checks.push({ id: "cyclonedx_1_7_export", status: cyclonedx?.specVersion === "1.7" ? "pass" : "fail", spec_version: cyclonedx?.specVersion || null });
  const status = checks.every((row) => row.status === "pass") ? "pass" : "fail";
  const document = {
    schema: "deepbom.cli_self_test.v1",
    version: VERSION,
    status,
    checks,
    interpretation_boundary: "This deterministic installation check verifies packaged assets and one bounded parser/export path. It is not a full hardware, runtime, or corpus validation.",
  };
  if (status !== "pass") throw new Error(`DEEPBOM self-test failed: ${checks.filter((row) => row.status !== "pass").map((row) => row.id).join(", ")}`);
  return emitDocument(parsed, document, () => buildSelfTestSummary(document));
}

async function resolveSelfTestProbePath() {
  const candidates = [
    path.resolve(CLI_MODULE_DIRECTORY, "deepbom-self-test.onnx"),
    path.resolve(CLI_MODULE_DIRECTORY, "../web/samples/gpu_partition_probe.onnx"),
  ];
  for (const candidate of candidates) {
    try {
      await access(candidate);
      return candidate;
    } catch {
      // Packaged channels and the source checkout place the same probe differently.
    }
  }
  throw new Error(`Required self-test probe was not found. Checked: ${candidates.join(", ")}`);
}


async function lineageOptions(parsed) {
  return {method:parsed.lineageMethod,importanceSource:parsed.lineageImportance?(await loadCliInput(parsed.lineageImportance)).file:null,biasMethod:parsed.lineageBiasMethod||null,foldBatchNorm:parsed.foldBatchNorm,
    controls:parsed.lineageControls?(await readJsonSidecar(parsed.lineageControls,"lineage controls")).document:null,
    declaration:parsed.lineageDeclaration?(await readJsonSidecar(parsed.lineageDeclaration,"lineage declaration")).document:null,
    mapping:parsed.lineageMapping?(await readJsonSidecar(parsed.lineageMapping,"lineage tensor mapping")).document:[]};
}
async function compareOnnxWeights(baseline,candidate,parsed) {
  if(![baseline.format,candidate.format].every(f=>["onnx","tflite","safetensors","gguf"].includes(f)))throw Error("Weight lineage requires ONNX, TFLite, SafeTensors or GGUF artifacts.");
  const {verifyWeightLineage}=await import("../web/lib/weight-lineage.js");
  return verifyWeightLineage({baselineSource:baseline.input.file,candidateSource:candidate.input.file,
    baselineAnalysis:baseline.analysis,candidateAnalysis:candidate.analysis,...await lineageOptions(parsed)});
}
async function runLineageCommand(parsed,targetBinding) {
  if(!["analysis","summary","cyclonedx","spdx","spdx-3.0.1"].includes(parsed.outputFormat))throw Error("Lineage output supports JSON, summary, CycloneDX 1.7 and SPDX 2.3/3.0.1.");
  const baseline=await analyzeDiffArtifact(parsed.input,parsed,targetBinding,{expectedSha256:parsed.expectedSha256});
  const candidate=await analyzeDiffArtifact(parsed.candidate,parsed,targetBinding);
  const receipt=await compareOnnxWeights(baseline,candidate,parsed);
  candidate.analysis.weight_lineage=receipt;
  const policy=parsed.lineagePolicy?assessLineagePolicy(receipt,parsed.lineagePolicy):null;
  if(policy)candidate.analysis.weight_lineage_policy=policy;
  let output=policy?{schema:"deepbom.lineage_assessment.v1",receipt,policy}:receipt;
  const standard={"cyclonedx":"cyclonedx-1.7","spdx":"spdx-2.3","spdx-3.0.1":"spdx-3.0.1"}[parsed.outputFormat];
  if(standard){
    const view=candidate.artifactIrContext.primary_view;
    const envelope=buildArtifactEvidenceEnvelope(view,{filename:candidate.artifact.filename,sha256:candidate.artifact.sha256,fileSizeBytes:candidate.artifact.size});
    const bom=parsed.outputFormat==="cyclonedx"
      ?buildMlBomDocument(view,{hash:candidate.artifact.sha256,fileSizeBytes:candidate.artifact.size,artifactIr:candidate.artifactIrContext.artifact_ir})
      :buildSpdxArtifactDocument(envelope,{version:parsed.outputFormat==="spdx"?"2.3":"3.0.1",generatedAt:new Date().toISOString()});
    output=await buildBomVariant(bom,{variant:parsed.bomVariant||"extended",analysis:candidate.analysis,evidence:{weight_lineage:receipt,...(policy?{weight_lineage_policy:policy}:{}),envelope}});
    validateStandardBom(output,standard);
  }
  await emitDocument(parsed,output,()=>lineageSummary(receipt)+(policy?"Policy: "+policy.policy.id+" → "+policy.decision+"\nReasons: "+(policy.reasons.join(", ")||"requirements satisfied")+"\n":""));
  process.exitCode=policy?(policy.decision==="ACCEPT"?0:policy.decision==="REJECT"?2:3):receipt.status==="consistent"?0:receipt.status==="mismatch"?2:3;
}
function lineageSummary(receipt) {
  const c=receipt.coverage, summary=summarizeWeightLineage(receipt);
  return "DEEPBOM "+VERSION+" weight lineage consistency\nBaseline SHA-256: "+receipt.baseline.sha256+"\nCandidate SHA-256: "+receipt.candidate.sha256+
    "\nResult: "+receipt.status+" | "+c.matched+" matched | "+c.out_of_bound+" out of bound | "+c.unmatched+" unmatched | "+c.not_assessed+" not assessed\n"+
    "Compared values: "+c.compared_values+"\nAssessed candidate values: "+summary.values.assessed+" / "+(summary.values.candidate??"unknown")+" (scoped records)\nNumerical conditions: "+summary.numerical.status+"; clipping="+summary.numerical.clipped_values+"; half-step exceedances="+summary.numerical.half_step_exceedances+"; INT32 range exceedances="+summary.numerical.int32_out_of_range+"; saturation contradictions="+summary.numerical.saturation_contradictions+"\nUnmatched reference tensors: "+summary.coverage.reference_unmatched+"\nNext: "+summary.next_action+"\nHypothesis: "+receipt.hypothesis.method+"; Conv-BN fold: "+receipt.hypothesis.fold_batchnorm+"\n"+receipt.interpretation_boundary+"\n";
}

async function runDiffCommand(parsed, targetBinding) {
  assertCommandOutputFormat(parsed, "diff");
  assertNoOptions(parsed, [
    "contract", "request", "context", "images", "tokensPerImage", "batch", "stateBits", "memoryMib", "tensorrtProfile", "tensorrtParserEvidence", "tensorrtEngineInspector",
    "tensorrtLlmConfig", "tensorrtLlmBinding", "llmMemoryProfile", "conversionReceipt", "externalDataRoot", "executorchBuild",
  ], "diff");
  const baseline = await analyzeDiffArtifact(parsed.input, parsed, targetBinding, { expectedSha256: parsed.expectedSha256 });
  const candidate = await analyzeDiffArtifact(parsed.candidate, parsed, targetBinding);
  if (baseline.format !== candidate.format) {
    throw new Error(`The diff command requires matching artifact formats, received ${baseline.format} and ${candidate.format}.`);
  }
  let tfliteDeploymentDelta = null;
  if (baseline.format === "tflite") {
    const targetIds = parsed.targetProfile
      ? [targetBinding.value, ...DEFAULT_DELTA_TARGETS]
      : parsed.targetExplicit
        ? [targetBinding.value, ...DEFAULT_DELTA_TARGETS.filter((id) => id !== parsed.target)]
        : [...DEFAULT_DELTA_TARGETS];
    tfliteDeploymentDelta = compute_deployment_delta(
      await readCliFileBytes(baseline.input),
      baseline.input.filename,
      await readCliFileBytes(candidate.input),
      candidate.input.filename,
      JSON.stringify(targetIds),
    );
    tfliteDeploymentDelta.change_impact = classifyDeploymentDeltaImpact(tfliteDeploymentDelta);
    tfliteDeploymentDelta = JSON.parse(JSON.stringify(tfliteDeploymentDelta));
  }
  let document = buildSemanticArtifactDiff(
    baseline.artifactIrContext.artifact_ir,
    candidate.artifactIrContext.artifact_ir,
    { tfliteDeploymentDelta },
  );
  if (baseline.source.acquisition || candidate.source.acquisition) {
    document = rehashSemanticDiff({
      ...document,
      cli_artifact_sources: {
        baseline: baseline.source.acquisition,
        candidate: candidate.source.acquisition,
      },
    });
  }
  if (targetBinding.evidence && baseline.format === "tflite") {
    document = rehashSemanticDiff({ ...document, cli_target_profile_input: targetBinding.evidence });
  }
  if(baseline.format==="onnx"||parsed.lineageImportance||parsed.lineagePolicy||parsed.lineageMethodExplicit)document=rehashSemanticDiff({...document,weight_lineage:await compareOnnxWeights(baseline,candidate,parsed)});
  if(parsed.lineagePolicy){const p=assessLineagePolicy(document.weight_lineage,parsed.lineagePolicy);document=rehashSemanticDiff({...document,weight_lineage_policy:p});process.exitCode=p.decision==="REJECT"?2:p.decision==="HOLD"?3:0;}
  if(parsed.changePolicy){
    const {evaluateChangePolicy}=await import("../web/lib/change-policy.js");
    const policy=(await readJsonSidecar(parsed.changePolicy,"allowed change policy")).document;
    document=rehashSemanticDiff({...document,change_policy:evaluateChangePolicy(document,policy,{
      baselineBytes:baseline.format==="onnx"?await readCliFileBytes(baseline.input):null,
      candidateBytes:candidate.format==="onnx"?await readCliFileBytes(candidate.input):null,
      baselineAnalysis:baseline.analysis,candidateAnalysis:candidate.analysis})});
    if(document.change_policy.status==="block")process.exitCode=2;
    else if(document.change_policy.status==="pending"&&process.exitCode!==2)process.exitCode=3;
  }
  validateSemanticArtifactDiff(document);
  const output = parsed.tensorTable ? buildTensorDiffProjection(document, baseline.analysis, candidate.analysis, parsed) : document;
  return emitDocument(parsed, output, () => parsed.render === "markdown"
    ? (parsed.tensorTable ? buildTensorDiffMarkdown(output) : buildDiffMarkdown(document))
    : (parsed.tensorTable ? buildTensorDiffSummary(output) : buildDiffSummary(document)));
}

async function analyzeDiffArtifact(spec, parsed, targetBinding, { expectedSha256 = "" } = {}) {
  const options = {
    cacheDir: parsed.cacheDir || undefined,
    expectedSha256,
    offline: parsed.offline,
    maximumBytes: BigInt(parsed.maxDownloadGib) * 1024n * 1024n * 1024n,
  };
  let source = await resolveArtifactSource(spec, options);
  source = await resolveHuggingFaceSafeTensorsClosure(spec, source, options);
  const input = source.virtual_bundle_members
    ? await loadCliBundleMembers(source.virtual_bundle_members, "remote-model")
    : await loadCliInput(source.path);
  if (!source.acquisition) await verifyExpectedCliFile(input, expectedSha256);
  const detectedFormat = input.kind === "file" ? detectModelFormat(input.filename, input.prefix) : "package";
  if (input.kind === "file" && ["unsupported", "pytorch_pickle"].includes(detectedFormat)) {
    throw new Error(`Unsupported artifact format: ${detectedFormat}`);
  }
  let scanPolicy = resolveScanPolicy(parsed.command==="lineage"&&["gguf","safetensors"].includes(detectedFormat)?"structure":"auto", detectedFormat, input);
  let preanalyzedOnnx = null;
  if (input.kind === "file" && detectedFormat === "onnx" && source.acquisition?.source?.kind === "huggingface") {
    const bytes = await readCliFileBytes(input);
    preanalyzedOnnx = analyzeOnnxModel(bytes, input.filename);
    const locations = [...new Set((preanalyzedOnnx?.onnx_external_data?.tensors || [])
      .map((row) => String(row.normalized_location || "")).filter(Boolean))].sort();
    if (locations.length) source = await resolveHuggingFaceOnnxExternalDataClosure(spec, source, locations, options);
    if (source.external_data_members) scanPolicy = resolveOnnxExternalAutoScanPolicy(scanPolicy, "auto", preanalyzedOnnx, source.closure);
  }
  let analysis = await analyzeArtifact({
    input,
    filename: input.filename,
    format: detectedFormat,
    target: targetBinding.value,
    externalDataRoot: source.closure?.model_root || "",
    execuTorchBuild: null,
    scanPolicy,
    preanalyzedOnnx,
    externalDataMembers: source.external_data_members,
  });
  analysis = normalizeAnalysisSummaryContract(analysis);
  const format = String(analysis.format || detectedFormat).toLowerCase();
  if (["unsupported", "pytorch_pickle"].includes(format)) throw new Error(`Unsupported artifact format: ${format}`);
  if ((parsed.targetProfile || parsed.targetExplicit) && format !== "tflite") {
    throw new Error(`${parsed.targetProfile ? "--target-profile" : "--target"} applies only to TFLite artifacts, received ${format}.`);
  }
  const artifact = input.kind === "file"
    ? { ...(await identifyCliFile(input)), format }
    : packageIdentity(analysis, format, input.filename);
  if (expectedSha256 && !source.acquisition && artifact.sha256 !== expectedSha256) {
    throw new Error(`Artifact SHA-256 mismatch: expected ${expectedSha256}, observed ${artifact.sha256}.`);
  }
  if (source.acquisition && !source.virtual_bundle_members
      && artifact.sha256 !== source.acquisition.file.sha256) {
    throw new Error("Analyzed artifact SHA-256 differs from the remote acquisition receipt.");
  }
  enforceArtifactIdentity(analysis, artifact);
  analysis.cli_scan_policy = scanPolicy;
  analysis.artifact_set = buildCliArtifactSet(artifact, source.acquisition, analysis, source.closure);
  if (format === "onnx") attachOnnxContractConflictCapsule(analysis);
  if (format === "tflite") {
    analysis.cpu_cost_target_binding = buildCpuCostTargetBinding(analysis.target_profile, {
      bindingSource: targetBinding.bindingSource,
      sourceInput: targetBinding.evidence,
    });
  }
  const artifactIrContext = getArtifactIrContext(analysis, {
    ...artifact,
    artifact_set_sha256: analysis.artifact_set?.artifact_set_sha256 || null,
  });
  if (!artifactIrContext) throw new Error(`Canonical Artifact IR could not be constructed for ${artifact.filename}.`);
  return { source, input, format, artifact, analysis, artifactIrContext };
}

function rehashSemanticDiff(document) {
  const { semantic_diff_sha256: _ignored, ...body } = document;
  return { ...body, semantic_diff_sha256: createHash("sha256").update(canonicalJson(body)).digest("hex") };
}

function classifyDeploymentDeltaImpact(delta) {
  const graph = delta.graph_delta || {};
  const alignment = delta.alignment || {};
  const rows = delta.alignment_rows || [];
  const integrationReasons = [];
  const deploymentReasons = [];
  const taskReasons = [];
  if (graph.input_contract_changed) integrationReasons.push("external_input_contract_changed");
  if (graph.output_contract_changed) integrationReasons.push("external_output_contract_changed");
  if ((alignment.added_op_count || 0) > 0 || (alignment.removed_op_count || 0) > 0) integrationReasons.push("operator_topology_changed");
  if (rows.some((row) => row.output_shape_changed === true)) integrationReasons.push("internal_shape_contract_changed");
  if (rows.some((row) => row.quantization_transition === true)) integrationReasons.push("quantization_contract_changed");
  if (Number(graph.signed_total_macs || 0) !== 0) deploymentReasons.push("nominal_compute_changed");
  if (Number(graph.signed_predicted_effective_chain_breaks || 0) !== 0) deploymentReasons.push("predicted_partition_boundary_changed");
  if (Number(graph.signed_delegated_mac_ratio || 0) !== 0) deploymentReasons.push("predicted_delegated_mac_ratio_changed");
  if ((delta.target_deltas || []).some((row) => Number(row.signed_delta_us || 0) !== 0)) deploymentReasons.push("modeled_target_cost_changed");
  const byteIdentityChanged = delta.baseline?.sha256 !== delta.candidate?.sha256;
  if (byteIdentityChanged) taskReasons.push("artifact_bytes_changed_task_behavior_not_statically_established");
  const categories = [
    impactCategory("integration_revalidation", integrationReasons),
    impactCategory("deployment_reassessment", deploymentReasons),
    impactCategory("task_performance_reassessment", taskReasons),
  ];
  return {
    schema: "deepbom.change_impact.v1",
    categories,
    highest_action: integrationReasons.length ? "integration_revalidation"
      : deploymentReasons.length ? "deployment_reassessment"
        : taskReasons.length ? "task_performance_reassessment" : "no_change_observed",
    documentation_only_status: byteIdentityChanged ? "not_established_from_artifact_delta" : "not_applicable_no_byte_change",
    interpretation_boundary: "Categories identify engineering evidence that should be revisited. They do not determine a regulatory submission path, release authorization, clinical significance, or whether changed bytes are metadata-only without a signed conversion or build receipt.",
  };
}

function impactCategory(id, reasons) {
  return { id, required: reasons.length > 0, reasons: [...new Set(reasons)] };
}

async function runVerifyCommand(parsed, analysis, artifact, artifactIrContext) {
  assertCommandOutputFormat(parsed, "verify");
  if (parsed.bom) {
    const sidecar = await readJsonSidecar(parsed.bom, "cyclonedx_1_7_bom", MAX_JSON_SIDECAR_BYTES);
    const expectedBom = buildMlBomDocument(analysis, {
      hash: artifact.sha256,
      fileSizeBytes: artifact.size,
      timestamp: "1970-01-01T00:00:00.000Z",
      artifactIr: artifactIrContext?.artifact_ir || null,
      evidenceMode: "standalone",
    });
    const document = reconcileCycloneDx17Artifact({
      bom: sidecar.document,
      expectedBom,
      additionalExpectedBoms: [buildPublicCycloneDx17ArtifactContract(analysis, {
        hash: artifact.sha256,
        fileSizeBytes: artifact.size,
        generatedAt: "1970-01-01T00:00:00.000Z",
        artifactIr: artifactIrContext?.artifact_ir || null,
      })],
      artifact,
      componentRef: parsed.componentRef,
      bomSource: {
        filename: sidecar.path,
        byte_length: sidecar.byte_length,
        sha256: sidecar.sha256,
        duplicate_key_validation: "complete",
      },
    });
    await emitDocument(parsed, document, () => parsed.render === "markdown"
      ? buildBomReconciliationMarkdown(document) : buildBomReconciliationSummary(document));
    process.exitCode = document.gate_result === "block" ? 2 : document.gate_result === "pending" ? 3 : 0;
    return;
  }
  const ledger = buildInterfaceQuantizationContractLedger(analysis);
  if (!Array.isArray(ledger.parameters) || ledger.parameters.length === 0) {
    throw new Error(`${artifact.format} does not expose a serialized external interface contract for verification.`);
  }
  const sidecar = await readJsonSidecar(parsed.contract, "production_interface_contract", MAX_JSON_SIDECAR_BYTES);
  const comparison = compareInterfaceContracts(ledger, sidecar.document, artifact.sha256);
  const document = {
    schema: "deepbom.cli_interface_contract_verification.v1",
    command: "verify",
    artifact,
    target_profile: analysis.target_profile || null,
    declaration: {
      filename: sidecar.path,
      byte_length: sidecar.byte_length,
      sha256: sidecar.sha256,
      duplicate_key_validation: "complete",
    },
    interface_contract_ledger: ledger,
    comparison,
    interpretation_boundary: "This command compares serialized external tensor ABI facts with one supplied declaration. It does not establish preprocessing semantics that are absent from both sources, runtime assignment, inference correctness, task accuracy, clinical validity, or release readiness.",
  };
  await emitDocument(parsed, document, () => parsed.render === "markdown" ? buildVerifyMarkdown(document) : buildVerifySummary(document));
  process.exitCode = comparison.gate_result === "pass" ? 0 : comparison.gate_result === "block" ? 2 : 3;
}

async function runContractCaptureCommand(parsed, analysis, artifact) {
  assertCommandOutputFormat(parsed, "contract capture");
  const ledger = buildInterfaceQuantizationContractLedger(analysis);
  if (!Array.isArray(ledger.parameters) || ledger.parameters.length === 0) {
    throw new Error(`${artifact.format} does not expose a serialized external interface contract for capture.`);
  }
  const capturedAt = resolveGenerationTimestamp(parsed.timestamp) || new Date().toISOString();
  const body = {
    schema: "deepbom.artifact_derived_interface_baseline.v1",
    source_kind: "artifact_derived_baseline",
    captured_at: capturedAt,
    artifact_sha256: artifact.sha256,
    artifact: { filename: artifact.filename, format: artifact.format, byte_length: artifact.size },
    analyzer: {
      name: "DEEPBOM",
      semantic_version: VERSION,
      build_commit: ANALYZER_METADATA.buildCommit,
      build_content_sha256: ANALYZER_METADATA.buildContentSha256,
      rulepack_version: ANALYZER_METADATA.rulepackVersion,
      rulepack_sha256: ANALYZER_METADATA.rulepackSha256,
    },
    interface_contract_ledger_sha256: ledger.ledger_sha256,
    parameters: ledger.parameters,
    interpretation_boundary: "This is an artifact-derived baseline for later serialized external-interface comparison. It is not an approved production declaration, implementation attestation, runtime contract, task-quality result, or release authorization.",
  };
  const document = {
    ...body,
    baseline_contract_sha256: createHash("sha256").update(canonicalJson(body)).digest("hex"),
  };
  return emitDocument(parsed, document, () => buildContractCaptureSummary(document));
}

async function runExploreCommand(parsed, analysis, artifact, input, target) {
  assertCommandOutputFormat(parsed, "explore");
  if (artifact.format !== "tflite" || input.kind !== "file") {
    throw new Error(`The explore command supports standalone TFLite artifacts only, received ${artifact.format}.`);
  }
  const requestSidecar = parsed.request
    ? await readJsonSidecar(parsed.request, "redesign_request", MAX_JSON_SIDECAR_BYTES)
    : null;
  const request = requestSidecar?.document || {
    schema: "deepbom.redesign_request.v1",
    source_sha256: artifact.sha256,
    input_height: null,
    input_width: null,
    width_multiplier: 1,
    activation_dtype: "source",
    block_edits: [],
  };
  if (!request || typeof request !== "object" || Array.isArray(request)) {
    throw new Error("The redesign request must be a JSON object.");
  }
  const boundRequest = { ...request, source_sha256: request.source_sha256 || artifact.sha256 };
  const bytes = await readCliFileBytes(input);
  const pareto = explore_tflite_redesign_pareto(bytes, artifact.filename, target, boundRequest);
  pareto.artifact = artifact;
  pareto.target_profile = analysis.target_profile || null;
  if (requestSidecar) {
    pareto.request_input = {
      filename: requestSidecar.path,
      byte_length: requestSidecar.byte_length,
      sha256: requestSidecar.sha256,
      duplicate_key_validation: "complete",
    };
  }
  if (analysis.cli_target_profile_input) pareto.cli_target_profile_input = analysis.cli_target_profile_input;
  return emitDocument(parsed, pareto, () => buildExploreSummary(pareto));
}

async function runGraphCommand(parsed, artifactIrContext) {
  const artifactIr = artifactIrContext.artifact_ir;
  const modelIr = artifactIrContext.model_ir;
  const graph = artifactIrContext.graph_ir;
  if (parsed.view === "source") {
    const hierarchy = artifactIrContext.model_hierarchy;
    const view = projectModelHierarchy(modelIr, hierarchy, { selected: parsed.sourceGroup || null, expanded: parsed.sourceGroup ? [parsed.sourceGroup] : [] });
    const text = parsed.outputFormat === "json" ? `${JSON.stringify({ model_ir: modelIr, model_hierarchy: hierarchy, view }, null, parsed.compact ? 0 : 2)}\n`
      : parsed.outputFormat === "svg" ? renderModelHierarchySvg(view, { theme: "monochrome" })
        : parsed.outputFormat === "html" ? renderModelHierarchyHtml(view) : null;
    if (text === null) throw new Error("Source hierarchy graph supports svg, html and json. Use model-summary --level source for tables.");
    if (parsed.output && parsed.output !== "-") await writeOutputAtomically(parsed.output, text, { noClobber: parsed.noClobber, protectedInputs: outputProtectedInputs(parsed) });
    else process.stdout.write(text);
    return;
  }
  if (parsed.outputFormat === "png") {
    const exported = exportGraphPng(graph, { view: parsed.view, modelIr, hierarchy: artifactIrContext.model_hierarchy });
    if (parsed.output && parsed.output !== "-") await writeOutputAtomically(parsed.output, exported.bytes, { noClobber: parsed.noClobber, protectedInputs: outputProtectedInputs(parsed) });
    else process.stdout.write(exported.bytes);
    return;
  }
  const exported = exportGraphVisualization(graph, { view: parsed.view, format: parsed.outputFormat, compact: parsed.compact, artifactIr, modelIr, hierarchy: artifactIrContext.model_hierarchy });
  if (parsed.output && parsed.output !== "-") await writeOutputAtomically(parsed.output, exported.text, { noClobber: parsed.noClobber, protectedInputs: outputProtectedInputs(parsed) });
  else process.stdout.write(exported.text);
}

async function initializeTfliteWasm() {
  const wasm = await readFile(await resolveRuntimeAsset("tflite_wasm_audit_bg.wasm"));
  if (EXPECTED_TFLITE_WASM_SHA256 && createHash("sha256").update(wasm).digest("hex") !== EXPECTED_TFLITE_WASM_SHA256) {
    throw new Error("Packaged TFLite WASM failed its release SHA-256 check.");
  }
  initTfliteWasm({ module: wasm });
}

async function emitDocument(parsed, document, humanBuilder) {
  const explicitHumanSummary = parsed.outputFormat === "summary" || parsed.render === "markdown";
  const machineReadable = !explicitHumanSummary && (parsed.json || parsed.compact || Boolean(parsed.output) || parsed.outputFormat !== "analysis"
    || parsed.sections?.length || parsed.pointer || parsed.listSections);
  const text = explicitHumanSummary || !machineReadable
    ? humanBuilder()
    : `${JSON.stringify(document, bigintReplacer, parsed.compact ? 0 : 2)}\n`;
  if (parsed.output && parsed.output !== "-") await writeOutputAtomically(parsed.output, text, { noClobber: parsed.noClobber, protectedInputs: outputProtectedInputs(parsed) });
  else process.stdout.write(text);
}

function assertCommandOutputFormat(parsed, command) {
  if (!new Set(["analysis", "summary"]).has(parsed.outputFormat)) {
    throw new Error(`The ${command} command emits its own evidence schema; --format ${parsed.outputFormat} is not supported.`);
  }
}

async function runVisualizationCommand(parsed, artifactIrContext) {
  const views = parsed.view === "all" ? MODEL_IR_VIEW_IDS : parsed.view.split(",");
  if (parsed.outputFormat === "json") {
    const bundle = buildModelIrVisualizationBundle(artifactIrContext.model_ir, { views, orientation: parsed.orientation, manifestVersion: parsed.manifestVersion, hierarchy: artifactIrContext.model_hierarchy });
    const text = `${JSON.stringify(bundle.manifest, null, parsed.compact ? 0 : 2)}\n`;
    if (parsed.output && parsed.output !== "-") await writeOutputAtomically(parsed.output, text, { noClobber: parsed.noClobber, protectedInputs: outputProtectedInputs(parsed) });
    else process.stdout.write(text);
    return;
  }
  const { files } = modelIrVisualizationFiles(artifactIrContext.model_ir, { views, orientation: parsed.orientation, manifestVersion: parsed.manifestVersion, hierarchy: artifactIrContext.model_hierarchy });
  const pngFiles = exportModelIrVisualizationPngFiles(artifactIrContext.model_ir, { views, orientation: parsed.orientation, manifestVersion: parsed.manifestVersion, hierarchy: artifactIrContext.model_hierarchy });
  const pngManifest = {
    schema: "deepbom.model_ir_png_derivation_manifest.v1",
    model_ir_sha256: artifactIrContext.model_ir.model_ir_sha256,
    resolution_dpi: 300,
    color_contract: "black_white_only",
    canonical_source: "hash_bound_svg_page",
    files: pngFiles.map(({ name, sha256, source_svg_sha256, derivation }) => ({ name, sha256, source_svg_sha256, derivation })),
    interpretation_boundary: "PNG pages are deterministic black-and-white derivatives for document systems that cannot preserve SVG. The SVG pages remain the canonical vector views.",
  };
  files.push(...pngFiles, { name: "model-views/png-derivation-manifest.json", data: `${JSON.stringify(pngManifest, null, 2)}\n` });
  const bytes = buildStoreZip(files);
  if (parsed.output && parsed.output !== "-") await writeOutputAtomically(parsed.output, bytes, { noClobber: parsed.noClobber, protectedInputs: outputProtectedInputs(parsed) });
  else process.stdout.write(bytes);
}

async function runModelSummaryCommand(parsed, artifactIrContext) {
  const source = parsed.level === "source" || (parsed.level === "auto" && parsed.outputFormat !== "json" && artifactIrContext.model_ir.program.operations.length > 0);
  const document = parsed.sourceQuery ? queryModelHierarchy(artifactIrContext.model_ir, artifactIrContext.model_hierarchy,
    { parent_ref: parsed.sourceGroup || null, offset: parsed.sourceOffset, limit: parsed.sourceLimit, search: parsed.sourceSearch })
    : source ? projectModelHierarchy(artifactIrContext.model_ir, artifactIrContext.model_hierarchy,
    { selected: parsed.sourceGroup || null, expanded: parsed.sourceGroup ? [parsed.sourceGroup] : [] })
    : buildModelSummary(artifactIrContext.model_ir, { level: parsed.level });
  const text = parsed.outputFormat === "json"
    ? `${JSON.stringify(document, bigintReplacer, parsed.compact ? 0 : 2)}\n`
    : source ? renderModelHierarchyTable(document, parsed.outputFormat)
    : parsed.outputFormat === "markdown"
      ? renderModelSummaryMarkdown(document)
      : renderModelSummaryTable(document);
  if (parsed.output && parsed.output !== "-") await writeOutputAtomically(parsed.output, text, { noClobber: parsed.noClobber, protectedInputs: outputProtectedInputs(parsed) });
  else process.stdout.write(text);
}

function assertNoOptions(parsed, names, command) {
  const used = names.filter((name) => {
    const value = parsed[name];
    return Boolean(value) && value !== 1 && value !== 16;
  });
  if (used.length) throw new Error(`The ${command} command does not accept: ${used.map(optionName).join(", ")}.`);
}

function optionName(name) {
  if (name === "externalDataRoot") return "--external-data-dir";
  return `--${name.replace(/[A-Z]/g, (character) => `-${character.toLowerCase()}`)}`;
}

async function analyzeArtifact({ input, filename, format, target, externalDataRoot, execuTorchBuild, scanPolicy, preanalyzedOnnx = null, externalDataMembers = null, tfMetagraph }) {
  if(tfMetagraph!==undefined&&format!=="tensorflow_protobuf"&&input.bundleKind!=="tensorflow_savedmodel"&&input.kind!=="bundle")throw Error('--tf-metagraph requires SavedModel or GraphDef');
  if (input.kind === "bundle") {
    const parsed = await readArtifactBundle(input.files, {
      scanMode: scanPolicy.effective_mode,
      metaGraphIndex: tfMetagraph,
      onProgress: buildBundleScanProgressReporter(input.files),
    });
    await verifyBundleSnapshot(input.files, parsed.analysis.artifact_bundle?.files);
    return parsed.analysis;
  }
  if (format === "tflite") {
    const bytes = await readCliFileBytes(input);
    await initializeTfliteWasm();
    const analysis = normalizeTfliteAnalysisContract(
      analyze_tflite_for_target(bytes, filename, target || DEFAULT_TARGET),
    );
    if (analysis.total_macs == null || !analysis.ops?.length) {
      analysis.delegation_repair_error = analysis.total_macs == null
        ? "Delegation repair is not assessed: the primary-subgraph MAC ledger is symbolic or incomplete. Bind runtime dimensions before projecting delegation counterfactuals."
        : "Delegation repair is not assessed: no operators are available.";
    } else analysis.delegation_repair = compute_delegation_repair(bytes, filename, target || DEFAULT_TARGET);
    return analysis;
  }
  if (format === "onnx") {
    const bytes = await readCliFileBytes(input);
    const structural = preanalyzedOnnx || analyzeOnnxModel(bytes, filename);
    if (externalDataMembers && scanPolicy.effective_mode === "structure") {
      structural.onnx_external_data_structure_binding = buildOnnxExternalDataStructureBinding(structural, externalDataMembers);
      return structural;
    }
    const externalDataFiles = externalDataMembers
      ? await loadOnnxExternalDataMembers(structural, externalDataMembers)
      : await loadOnnxExternalData(input.path, structural, externalDataRoot);
    return externalDataFiles.length ? analyzeOnnxModel(bytes, filename, null, { externalDataFiles }) : structural;
  }

  if (format === "executorch") {
    const bytes = await readCliFileBytes(input);
    const buildOptions = execuTorchBuild ? {
      selectedBuildAttestation: execuTorchBuild.document,
      selectedBuildInput: {
        schema: EXECUTORCH_SELECTED_BUILD_INPUT_SCHEMA,
        path: execuTorchBuild.path,
        byte_length: execuTorchBuild.byte_length,
        file_sha256: execuTorchBuild.sha256,
        attestation_sha256: execuTorchBuild.document?.attestation_sha256,
        duplicate_key_validation: "complete",
      },
    } : {};
    const structural = analyzeExecuTorchModel(bytes, filename, buildOptions);
    if (structural.executorch_container !== "pte") {
      if (externalDataRoot || execuTorchBuild) throw new Error("ExecuTorch PTD files do not accept external-data or selected-build sidecars.");
      return structural;
    }
    if (!structural.executorch_program?.external_tensor_data?.required_name_count) return structural;
    const externalDataFiles = await loadExecuTorchExternalData(input.path, externalDataRoot);
    return externalDataFiles.length ? analyzeExecuTorchModel(bytes, filename, { ...buildOptions, externalDataFiles }) : structural;
  }

  if (format === "gguf" || format === "safetensors") {
    return (await readMetadataModelFile(input.file, format, {
      scanMode: scanPolicy.effective_mode,
      onProgress: buildTensorScanProgressReporter(input.file.size),
    })).analysis;
  }
  if (format === "coreml") return (await readCoreMlModelFile(input.file)).analysis;
  if (format === "tensorflow_protobuf") {
    const bytes = await readCliFileBytes(input);
    return analyzeTensorFlowProtobuf(bytes, filename, {metaGraphIndex:tfMetagraph??0});
  }
  if (format === "hdf5") return (await readHdf5EnvelopeFile(input.file, filename)).analysis;
  if (["keras", "pt2"].includes(format)) return (await readZipModelEnvelopeFile(input.file, filename, format)).analysis;
  if (format === "pytorch_checkpoint") {
    const prefix = input.prefix || new Uint8Array();
    const zip = prefix.length >= 4 && prefix[0] === 0x50 && prefix[1] === 0x4b && prefix[2] === 0x03 && prefix[3] === 0x04;
    if (zip) return (await readZipModelEnvelopeFile(input.file, filename, format)).analysis;
    const bytes = await readCliFileBytes(input);
    return analyzeLegacyPyTorchEnvelope(bytes, filename);
  }
  throw new Error(`No analyzer is registered for ${format}.`);
}

function resolveScanPolicy(requested, format, input) {
  const mode = String(requested || "auto").toLowerCase();
  if (!["auto", "structure", "integrity", "full"].includes(mode)) {
    throw new Error("--scan must be auto, structure, integrity, or full.");
  }
  if (input.kind === "bundle") {
    const size = input.files.reduce((sum, file) => sum + file.size, 0);
    const safeTensors = input.files.some((file) => /\.safetensors(?:\.index\.json)?$/i.test(file.name));
    if (safeTensors) {
      const effective = mode === "auto"
        ? size > METADATA_STRUCTURE_DEFAULT_BYTES ? "structure" : size > METADATA_INTEGRITY_DEFAULT_BYTES ? "integrity" : "full"
        : mode;
      return createScanPolicy(mode, effective, effective === "structure"
        ? "manifest_bound_shard_headers_and_tensor_directories_payload_numerical_scan_skipped"
        : "manifest_bound_shards_streamed_with_payload_integrity", size);
    }
    if (!new Set(["auto", "full"]).has(mode)) throw new Error("Core ML package inputs currently support --scan full only.");
    return createScanPolicy(mode, "full", "coreml_package_analyzer_requires_complete_manifest_selected_file_set", size);
  }
  const size = input.file.size;
  if (["gguf", "safetensors"].includes(format)) {
    const effective = mode === "auto"
      ? size > METADATA_STRUCTURE_DEFAULT_BYTES ? "structure" : size > METADATA_INTEGRITY_DEFAULT_BYTES ? "integrity" : "full"
      : mode;
    return createScanPolicy(mode, effective, effective === "structure"
      ? "range_parsed_header_and_tensor_directory_payload_numerical_scan_skipped"
      : "range_parsed_header_and_streamed_full_declared_tensor_payloads", size);
  }
  if (mode !== "auto" && mode !== "full") {
    throw new Error(`${format} does not provide a truthful ${mode} scan path; use --scan full.`);
  }
  if (["tflite", "onnx", "executorch", "tensorflow_protobuf", "pytorch_checkpoint"].includes(format) && size > MAX_IN_MEMORY_EXECUTABLE_ARTIFACT_BYTES) {
    throw new Error(`${format} artifact is ${size} bytes and exceeds the ${MAX_IN_MEMORY_EXECUTABLE_ARTIFACT_BYTES}-byte fail-closed monolithic parser limit. Use an external-data or sharded representation where the format supports it; this CLI will not risk an unbounded full-file allocation.`);
  }
  return createScanPolicy(mode, "full", format === "coreml"
    ? "range_parsed_coreml_protobuf_and_payload_contract"
    : ["hdf5", "keras", "pt2", "pytorch_checkpoint"].includes(format)
      ? "bounded_safe_envelope_parse_without_framework_object_construction"
      : format === "tensorflow_protobuf"
        ? "bounded_tensorflow_protobuf_static_parse_without_graph_execution"
        : "complete_serialized_executable_artifact_parse", size);
}

function resolveOnnxExternalAutoScanPolicy(current, requested, analysis, closure) {
  if (String(requested || "auto").toLowerCase() !== "auto") return current;
  const elements = onnxExternalInitializerElementCount(analysis);
  if (elements == null || elements <= BigInt(MAX_ONNX_DECODED_ELEMENTS)) return current;
  const totalBytes = (closure?.members || []).reduce((sum, member) => {
    const value = member?.byte_length?.number ?? Number(member?.byte_length?.decimal);
    return Number.isSafeInteger(value) && value >= 0 ? sum + value : sum;
  }, 0);
  return createScanPolicy(
    "auto",
    "structure",
    `onnx_external_initializer_elements_${elements}_exceed_decoder_safety_limit_${MAX_ONNX_DECODED_ELEMENTS}`,
    totalBytes,
  );
}

function createScanPolicy(requested, effective, reason, byteLength) {
  return {
    schema: "deepbom.cli_scan_policy.v1",
    requested_mode: requested,
    effective_mode: effective,
    artifact_byte_length: { decimal: String(byteLength), number: Number.isSafeInteger(byteLength) ? byteLength : null },
    reason,
    boundary: effective === "structure"
      ? "Header, metadata, tensor descriptors, serialized ranges, and storage cardinality are assessed. Tensor payload numerical integrity is explicitly not assessed."
      : "Full declared tensor payload ranges are streamed for container integrity where supported. Executable graph formats use their complete parser contract; runtime execution remains outside scope.",
  };
}

function buildTensorScanProgressReporter(totalBytes) {
  if (!process.stderr.isTTY && process.env.DEEPBOM_PROGRESS !== "1") return undefined;
  let last = 0;
  return (event) => {
    const now = Date.now();
    if (now - last < 1000 && event.index + 1 < event.count) return;
    last = now;
    process.stderr.write(`deepbom: PAYLOAD ${event.index + 1}/${event.count} ${event.tensor} ${event.bytes_read}/${event.tensor_bytes} bytes (artifact ${totalBytes} bytes)\n`);
  };
}

function buildBundleScanProgressReporter(files) {
  if (!process.stderr.isTTY && process.env.DEEPBOM_PROGRESS !== "1") return undefined;
  const totalBytes = files.reduce((sum, file) => sum + Number(file.size || 0), 0);
  let last = 0;
  return (event = {}) => {
    const now = Date.now();
    if (now - last < 1000 && event.phase !== "complete") return;
    last = now;
    const index = Number.isSafeInteger(event.index) ? event.index + 1 : null;
    const count = Number.isSafeInteger(event.count) ? event.count : null;
    const item = index != null && count != null ? ` ${index}/${count}` : "";
    const pathLabel = event.path ? ` ${String(event.path).slice(0, 120)}` : "";
    process.stderr.write(`[${String(event.phase || "ANALYZE").toUpperCase()}]${item}${pathLabel} · package ${formatProgressBytes(totalBytes)}\n`);
  };
}

function formatProgressBytes(value) {
  const bytes = Number(value || 0);
  if (bytes < 1024) return `${bytes} B`;
  const units = ["KiB", "MiB", "GiB", "TiB"];
  let amount = bytes / 1024;
  let index = 0;
  while (amount >= 1024 && index < units.length - 1) { amount /= 1024; index += 1; }
  return `${amount.toFixed(amount >= 100 ? 0 : amount >= 10 ? 1 : 2)} ${units[index]}`;
}

function packageIdentity(analysis, format, filename) {
  const sha256 = String(analysis?.model_sha256 || "").toLowerCase();
  const size = Number(analysis?.file_size_bytes);
  if (!/^[a-f0-9]{64}$/.test(sha256)) throw new Error("Package analyzer did not emit a canonical SHA-256 identity.");
  if (!Number.isSafeInteger(size) || size <= 0) throw new Error("Package analyzer did not emit a valid aggregate byte size.");
  return { filename, format, size, sha256 };
}

function buildCliArtifactSet(artifact, acquisition, analysis, closure) {
  const bundleFiles = Array.isArray(analysis?.artifact_bundle?.files) ? analysis.artifact_bundle.files : [];
  const closureFiles = Array.isArray(closure?.members) ? closure.members : [];
  const sourceFiles = closureFiles.length ? closureFiles : bundleFiles;
  if (!acquisition && !sourceFiles.length) {
    return buildSingleFileArtifactSet({
      filename: artifact.filename,
      format: artifact.format,
      sha256: artifact.sha256,
      byteLength: artifact.size,
    });
  }
  const primaryIndex = sourceFiles.length ? selectArtifactSetPrimary(sourceFiles) : 0;
  const files = sourceFiles.length ? sourceFiles.map((row, index) => ({
    role: index === primaryIndex ? "primary" : artifactSetRole(row.role),
    path: String(row.path),
    sha256: String(row.sha256),
    byte_length: normalizeExactBytes(row.byte_length),
  })) : [{
    role: "primary",
    path: artifact.filename,
    sha256: artifact.sha256,
    byte_length: { decimal: String(artifact.size), number: artifact.size },
  }];
  return finalizeArtifactSet({
    schema: "deepbom.artifact_set.v1",
    evidence_class: "OBSERVED_ACQUISITION",
    source: acquisition?.source || {
      kind: "local",
      canonical_locator: `local:${artifact.filename}`,
      immutability: { kind: "sha256", value: artifact.sha256 },
    },
    subject: {
      filename: artifact.filename,
      format: artifact.format,
      sha256: artifact.sha256,
      byte_length: { decimal: String(artifact.size), number: artifact.size },
      identity_basis: sourceFiles.length ? "canonical_manifest_bound_file_set" : "artifact_file_bytes",
    },
    files,
    trust: {
      remote_code_execution: "forbidden",
      pickle_execution: "forbidden",
      model_code_execution: "forbidden",
    },
  });
}

function selectArtifactSetPrimary(files) {
  const preferred = ["shard_index", "package_manifest", "root_model"];
  for (const role of preferred) {
    const index = files.findIndex((row) => row.role === role);
    if (index >= 0) return index;
  }
  return 0;
}

function artifactSetRole(role) {
  if (["tensor_shard", "weights"].includes(role)) return "shard";
  if (["architecture_config", "quantization_config", "configuration"].includes(role)) return "configuration";
  if (["shard_index", "package_manifest"].includes(role)) return "manifest";
  return "sidecar";
}

function normalizeExactBytes(value) {
  const decimal = String(value?.decimal ?? value);
  const exact = BigInt(decimal);
  return { decimal, number: exact <= BigInt(Number.MAX_SAFE_INTEGER) ? Number(exact) : null };
}

async function resolveRuntimeAsset(filename) {
  const packageAssetRoot = path.resolve(CLI_MODULE_DIRECTORY, "../pkg");
  const roots = [
    process.env.DEEPBOM_RUNTIME_ASSET_DIR,
    packageAssetRoot,
    path.resolve(path.dirname(process.execPath), "pkg"),
    path.resolve(path.dirname(process.execPath), "deepbom-assets"),
  ].filter(Boolean);
  const candidates = [...new Set(roots.map((root) => path.join(root, filename)))];
  for (const candidate of candidates) {
    try {
      await access(candidate);
      return candidate;
    } catch {
      // Continue through the deterministic asset search order.
    }
  }
  throw new Error(`Required runtime asset ${filename} was not found. Checked: ${candidates.join(", ")}`);
}

function enforceArtifactIdentity(analysis, artifact) {
  if (!analysis || typeof analysis !== "object") throw new Error("Analyzer returned no document.");
  const observedFormat = String(analysis.format || "").toLowerCase();
  if (observedFormat && observedFormat !== artifact.format) {
    throw new Error(`Analyzer format mismatch: detected ${artifact.format}, returned ${observedFormat}.`);
  }
  const observedSha = String(analysis.model_sha256 || "").toLowerCase();
  if (observedSha && observedSha !== artifact.sha256) {
    throw new Error("Analyzer artifact SHA-256 differs from the CLI input SHA-256.");
  }
  analysis.format = artifact.format;
  analysis.filename = analysis.filename || artifact.filename;
  analysis.file_size_bytes = analysis.file_size_bytes ?? artifact.size;
  analysis.model_sha256 = artifact.sha256;
}

function buildCliLlmTokenBudgetScenario(analysis, textTokens, {
  imageCount = 0, tokensPerImage = null, batchSize = 1, stateBits = 16, memoryMib = null,
} = {}) {
  const capacityBytes = memoryMib == null ? null : BigInt(memoryMib) * 1024n * 1024n;
  const scenario = buildLlmTokenBudgetScenario(analysis, {
    textTokens,
    imageCount,
    tokensPerImage,
    batchSize,
    stateStorageBits: stateBits,
    memoryCapacityBytes: capacityBytes,
    source: "cli_argument",
  });
  const totalContext = scenario.token_budget.total_context_tokens.value;
  const contract = analysis.gguf?.semantic_contract;
  const keyHeadWidth = contract?.attention_key_length || contract?.derived_attention_head_width;
  const valueHeadWidth = contract?.attention_value_length || contract?.derived_attention_head_width;
  const decoderReady = totalContext != null && [
    contract?.block_count,
    contract?.attention_head_count_kv,
    keyHeadWidth,
    valueHeadWidth,
    contract?.tokenizer?.vocabulary_count,
    contract?.embedding_length,
    contract?.feed_forward_length,
    contract?.attention_head_count,
  ].every(isPositiveSafeInteger) && keyHeadWidth === valueHeadWidth;
  const { scenario_sha256: _baseScenarioSha256, ...scenarioBody } = scenario;
  const body = {
    ...scenarioBody,
    context_length: totalContext,
    text_context_length: textTokens,
    image_count: imageCount,
    tokens_per_image: tokensPerImage,
    image_token_count: scenario.token_budget.image_tokens.value,
    batch_size: batchSize,
    state_storage_bits: stateBits,
    context_source: "cli_argument",
    serialized_context_length: scenario.serialized_context_contract.context_length,
    kv_state_projection: scenario.state_projection,
    compute_projection: decoderReady ? buildCanonicalGatedDecoderProjection({
      vocabularySize: contract.tokenizer.vocabulary_count,
      hiddenSize: contract.embedding_length,
      intermediateSize: contract.feed_forward_length,
      layerCount: contract.block_count,
      attentionHeadCount: contract.attention_head_count,
      kvHeadCount: contract.attention_head_count_kv,
      headWidth: keyHeadWidth,
      contextLength: totalContext,
    }) : null,
    compute_projection_status: decoderReady ? "assessed_registered_canonical_decoder_scenario"
      : "not_emitted_without_registered_gguf_canonical_decoder_contract",
    memory_feasibility: {
      ...scenario.memory_feasibility,
      logical_kv_state_bytes: scenario.state_projection.state_kind === "transformer_kv"
        ? scenario.memory_feasibility.logical_state_bytes : null,
    },
  };
  return { ...body, scenario_sha256: createHash("sha256").update(canonicalJson(body)).digest("hex") };
}

function isPositiveSafeInteger(value) {
  return Number.isSafeInteger(value) && value > 0;
}

function buildHumanSummary(summary) {
  const artifact = summary.artifact;
  const verdict = summary.verdict;
  const lines = [
    `DEEPBOM ${VERSION} deployment-artifact audit`,
    reviewSummaryHeadline(summary),
    `Artifact: ${artifact.filename} (${String(artifact.format || "unknown").toUpperCase()}, ${formatBytes(artifact.byte_length)})`,
    `Identity: sha256:${artifact.sha256}`,
    `Artifact IR: sha256:${artifact.artifact_ir_sha256}`,
    graphSummaryLine(summary.graph),
    storageSummaryLine(summary.storage),
    "",
    `${verdict.artifact_defect_count} Artifact defects`,
    `${verdict.caution_count} Cautions`,
    `${verdict.evidence_needed_count} Evidence needed`,
  ].filter((line) => line !== null);
  for (const [label, findings] of [
    ["Defect", summary.findings.artifact_defects],
    ["Caution", summary.findings.cautions],
    ["Evidence", summary.findings.evidence_needed],
  ]) {
    for (const finding of findings.slice(0, 2)) lines.push(`  ${label} ${finding.id}: ${finding.title}`);
    if (findings.length > 2) lines.push(`  ${label}: ${findings.length - 2} more; use --section findings`);
  }
  lines.push("");
  lines.push(`Coverage: ${summary.coverage.assessed} assessed | ${summary.coverage.partial} partial | ${summary.coverage.unavailable} unavailable in this analysis`);
  if (["risk", "warn"].includes(summary.quantization?.max_risk)) {
    lines.push(`Quantization: ${summary.quantization.max_risk} at #${summary.quantization.max_risk_op_index ?? "?"} ${summary.quantization.max_risk_op_name || "operator"}`);
  }
  if (summary.target.id) lines.push(`Target: ${summary.target.label || summary.target.id} (${summary.target.binding_source || "binding source recorded"})`);
  if (summary.rulepack.version || summary.rulepack.sha256) lines.push(`Rulepack: ${summary.rulepack.version || "version not declared"}${summary.rulepack.sha256 ? ` | sha256:${summary.rulepack.sha256}` : ""}`);
  lines.push(`Evidence boundary: ${verdict.scope}`);
  lines.push("");
  lines.push(`Reproduce: ${summary.reproduction.shell_command}`);
  lines.push("Next: --section findings | --output-format json | --output-format cyclonedx");
  return `${lines.join("\n")}\n`;
}

function graphSummaryLine(graph = {}) {
  if (graph.operator_count == null && graph.mac_confidence === "not_applicable") return "Graph: executable graph not serialized by this artifact format";
  if (graph.operator_count == null && graph.tensor_count == null) return "Graph: not serialized by this artifact format";
  const macs = formatMacEvidence(graph);
  return `Graph: ${graph.operator_count ?? "unknown"} operators | ${graph.tensor_count ?? "unknown"} tensors | ${macs} (${graph.mac_confidence || "partial"})`;
}

function buildAuditMarkdown(summary) {
  const findingRows = [
    ...summary.findings.artifact_defects.map((row) => ["Artifact defect", row.id, row.title, row.evidence_class]),
    ...summary.findings.cautions.map((row) => ["Caution", row.id, row.title, row.evidence_class]),
    ...summary.findings.evidence_needed.map((row) => ["Evidence needed", row.id, row.title, row.evidence_class]),
  ];
  return [
    "# DEEPBOM artifact audit",
    "",
    reviewSummaryHeadline(summary),
    "",
    `- Artifact: \`${markdownEscape(summary.artifact.filename)}\``,
    `- Format: ${String(summary.artifact.format || "unknown").toUpperCase()}`,
    `- SHA-256: \`${summary.artifact.sha256}\``,
    `- Artifact defects: **${summary.verdict.artifact_defect_count}**`,
    `- Cautions: **${summary.verdict.caution_count}**`,
    `- Evidence needed: **${summary.verdict.evidence_needed_count}**`,
    "",
    markdownTable(["Class", "ID", "Finding", "Evidence"], findingRows),
    "",
    `> ${summary.verdict.scope}`,
    "",
    `Reproduce: \`${markdownEscape(summary.reproduction.shell_command)}\``,
    "",
  ].join("\n");
}

function buildTensorTableMarkdown(document) {
  return [
    "# DEEPBOM tensor table",
    "",
    `- Artifact: \`${markdownEscape(document.artifact?.filename || "artifact")}\``,
    `- Tensor count: ${document.tensor_count}`,
    `- Assignment SHA-256: \`${document.tensor_encoding_assignment_sha256 || "not assessed"}\``,
    "",
    markdownTable(["Index", "Tensor", "Encoding", `Shape (${document.shape_order})`, "Elements", "Bits/element", "Bytes"],
      document.tensors.map((row) => [row.index, row.name, row.encoding, `[${row.shape.join(", ")}]`, row.element_count, row.effective_bits_per_element, row.byte_length])),
    "",
    `> ${document.interpretation_boundary}`,
    "",
  ].join("\n");
}

function storageSummaryLine(storage) {
  if (!storage) return null;
  const encodings = storage.encodings.map((row) => `${row.dtype} ${row.tensor_count}`).join(", ") || "none declared";
  const shards = storage.shard_count > 1 ? ` | ${storage.shard_count} shards (${storage.index_binding_status})` : "";
  const bytes = storage.unknown_byte_length_tensor_count > 0
    ? `${formatBytes(storage.declared_tensor_bytes)} known subtotal; ${storage.unknown_byte_length_tensor_count} tensor byte length(s) unknown`
    : formatBytes(storage.declared_tensor_bytes);
  return `Storage: ${storage.tensor_count} tensors | ${bytes} | ${encodings}${shards} | integrity ${storage.numerical_integrity_status}`;
}

function selectAnalysisOutput(analysis, parsed, reviewSummary, artifactIrContext) {
  if (parsed.tensorTable) return buildTensorTableProjection(analysis, reviewSummary, parsed);
  if (parsed.encodingInventory) return buildEncodingInventoryProjection(analysis, reviewSummary);
  if (parsed.listSections) return {
    schema: "deepbom.analysis_sections.v1",
    artifact: reviewSummary.artifact,
    sections: availableAnalysisSections(analysis),
  };
  if (parsed.pointer) {
    const contextKey = parsed.pointer.split("/")[1];
    const root = ["artifact_ir", "model_ir", "model_summary", "model_hierarchy"].includes(contextKey)
      ? { [contextKey]: artifactIrContext[contextKey] } : analysis;
    const resolved = resolveJsonPointer(root, parsed.pointer);
    if (!resolved.found) throw new Error(`JSON Pointer does not resolve: ${parsed.pointer} (${resolved.reason}).`);
    return {
      schema: "deepbom.analysis_pointer_result.v1",
      artifact: reviewSummary.artifact,
      pointer: parsed.pointer,
      value: resolved.value,
    };
  }
  if (parsed.sections.length) {
    const sections = {};
    for (const section of parsed.sections) {
      if (section === "summary") sections.summary = reviewSummary;
      else if (section === "findings") sections.findings = reviewSummary.findings;
      else if (section === "artifact_ir") sections.artifact_ir = artifactIrContext.artifact_ir;
      else if (section === "model_ir") sections.model_ir = artifactIrContext.model_ir;
      else if (section === "model_summary") sections.model_summary = artifactIrContext.model_summary;
      else if (section === "model_hierarchy") sections.model_hierarchy = artifactIrContext.model_hierarchy;
      else if (Object.prototype.hasOwnProperty.call(analysis, section)) sections[section] = analysis[section];
      else {
        const aliases = analysisSectionAliases(analysis)[section];
        if (!aliases) throw new Error(`Unknown analysis section: ${section}. Use --list-sections.`);
        sections[section] = aliases;
      }
    }
    return {
      schema: "deepbom.analysis_selection.v1",
      artifact: reviewSummary.artifact,
      artifact_ir_sha256: artifactIrContext.artifact_ir.artifact_ir_sha256,
      sections,
    };
  }
  return analysis;
}

function availableAnalysisSections(analysis) {
  return [...new Set([
    "summary", "findings", "artifact_ir", "model_ir", "model_summary", "model_hierarchy", "shapes", "quantization", "memory", "placement",
    ...Object.keys(analysis || {}).filter((key) => analysis[key] && typeof analysis[key] === "object"),
  ])].sort();
}

function analysisSectionAliases(analysis) {
  return {
    shapes: { inputs: analysis.inputs || [], outputs: analysis.outputs || [], inference: analysis.onnx_shape_inference || null },
    quantization: { status: analysis.quantization_status || null, weight_integrity: analysis.weight_integrity || null, bindings: analysis.onnx_quantization_binding || null },
    memory: { tensor_liveness: analysis.tensor_liveness || null, tensor_arena_plan: analysis.tensor_arena_plan || null, size_breakdown: analysis.size_breakdown || null, llm_memory: analysis.on_device_llm?.memory_feasibility || null },
    placement: { accelerator_bindings: analysis.accelerator_bindings || [], xnnpack_chains: analysis.xnnpack_chains || [], tensorrt_static_preflight: analysis.tensorrt_static_preflight || null },
  };
}

function resolveJsonPointer(root, pointer) {
  if (pointer === "") return { found: true, value: root };
  if (!pointer.startsWith("/") || /~(?:[^01]|$)/.test(pointer)) return { found: false, reason: "invalid_rfc6901_syntax" };
  let value = root;
  for (const encoded of pointer.slice(1).split("/")) {
    const token = encoded.replace(/~1/g, "/").replace(/~0/g, "~");
    if (value == null || typeof value !== "object" || !Object.prototype.hasOwnProperty.call(value, token)) return { found: false, reason: `missing_token:${token}` };
    value = value[token];
  }
  return { found: true, value };
}

function buildVerifySummary(document) {
  const comparison = document.comparison;
  const lines = [
    `DEEPBOM ${VERSION} external-interface contract verification`,
    `Artifact: ${document.artifact.filename}`,
    `Identity: sha256:${document.artifact.sha256}`,
    `Declaration: ${document.declaration.filename} | sha256:${document.declaration.sha256}`,
    `Result: ${comparison.gate_result.toUpperCase()} | ${comparison.status}`,
    `Parameters: ${comparison.declared_parameter_count}/${comparison.expected_parameter_count} declared/expected`,
    `Mismatches: ${comparison.mismatch_count}`,
    `Input-range resolution warnings: ${comparison.input_domain_warning_count || 0}`,
  ];
  for (const mismatch of comparison.mismatches.slice(0, 8)) {
    lines.push(`  - ${mismatch.parameter_id || "document"}: ${mismatch.field} expected=${displayValue(mismatch.expected)} declared=${displayValue(mismatch.declared)}`);
  }
  if (comparison.mismatches.length > 8) lines.push(`  - ${comparison.mismatches.length - 8} more; use --json for the complete ledger`);
  lines.push(`Evidence boundary: ${document.interpretation_boundary}`);
  for(const row of comparison.input_domain_checks || []) lines.push(`  Input range ${row.parameter_id}: ${row.status}; maximum distance beyond reconstruction centers ${row.maximum_clipping ?? 'not assessed'}`);
  lines.push("Exit codes: 0 pass (inspect retained resolution warnings), 2 contradiction/invalid declaration, 3 incomplete release binding.");
  return `${lines.join("\n")}\n`;
}

function buildDiffSummary(delta) {
  const graph = delta.graph_delta || {};
  const quantization = delta.quantization_delta || {};
  const storage = delta.storage_delta || {};
  const tflite = delta.tflite_deployment_delta || null;
  const worst = tflite?.target_deltas?.find((row) => row.target_id === tflite.worst_relative_delta_target_id) || null;
  const lines = [
    `DEEPBOM ${VERSION} deterministic semantic artifact diff`,
    `Baseline: ${delta.baseline.filename} | sha256:${delta.baseline.sha256}`,
    `Candidate: ${delta.candidate.filename} | sha256:${delta.candidate.sha256}`,
    `Format: ${delta.format}`,
    `Graph: ${graph.matched_operator_count ?? 0} matched | ${graph.changed_operator_count ?? 0} changed | ${graph.added_operator_count ?? 0} added | ${graph.removed_operator_count ?? 0} removed`,
    `Quantization: ${quantization.changed_record_count ?? 0} changed | ${quantization.added_record_count ?? 0} added | ${quantization.removed_record_count ?? 0} removed`,
    `Storage: ${storage.changed_object_count ?? 0} changed | ${storage.added_object_count ?? 0} added | ${storage.removed_object_count ?? 0} removed`,
    `Change action: ${String(delta.change_impact?.highest_action || "not assessed").replaceAll("_", " ")}`,
  ];
  for (const category of delta.change_impact?.categories || []) {
    if (category.required) lines.push(`  - ${category.id.replaceAll("_", " ")}: ${category.reasons.join(", ")}`);
  }
  if(delta.weight_lineage)lines.push(lineageSummary(delta.weight_lineage).trim());
  if(delta.change_policy)lines.push("Allowed change policy: "+delta.change_policy.status);
  if (tflite) lines.push(`TFLite modeled targets: ${tflite.target_count}`);
  for (const target of tflite?.target_deltas || []) {
    lines.push(`  - ${target.target_id}: ${formatSigned(target.signed_delta_us, " us")} | ${formatSignedPercent(target.relative_delta)}`);
  }
  if (worst) lines.push(`Largest relative modeled delta: ${worst.target_id} (${formatSignedPercent(worst.relative_delta)})`);
  lines.push(`Evidence boundary: ${delta.interpretation_boundary}`);
  return `${lines.join("\n")}\n`;
}

function buildDiffMarkdown(delta) {
  const rows = (delta.change_impact?.categories || []).map((row) => [row.id, row.required ? "review" : "no change observed", row.reasons.join(", ")]);
  return [
    "# DEEPBOM semantic artifact diff",
    "",
    `- Baseline SHA-256: \`${delta.baseline.sha256}\``,
    `- Candidate SHA-256: \`${delta.candidate.sha256}\``,
    `- Format: ${delta.format}`,
    `- Highest action: **${delta.change_impact?.highest_action || "not assessed"}**`,
    "",
    markdownTable(["Category", "Status", "Reasons"], rows),
    "",
    `> ${delta.interpretation_boundary}`,
    "",
  ].join("\n");
}

function buildTensorDiffProjection(delta, baselineAnalysis, candidateAnalysis, parsed = {}) {
  const alignment = delta.storage_delta?.object_alignment || [];
  const changed = alignment.filter((row) => row.status !== "unchanged").map((row) => {
    const baselineEncoding = tensorEncoding(row.baseline);
    const candidateEncoding = tensorEncoding(row.candidate);
    return {
      tensor: row.baseline?.name || row.candidate?.name || row.subject_key,
      status: row.status,
      baseline_encoding: baselineEncoding,
      candidate_encoding: candidateEncoding,
      baseline_shape: row.baseline?.shape || null,
      candidate_shape: row.candidate?.shape || null,
      baseline_byte_length_decimal: row.baseline?.serialized_byte_length_decimal ?? null,
      candidate_byte_length_decimal: row.candidate?.serialized_byte_length_decimal ?? null,
      changed_fields: row.changed_fields || [],
    };
  });
  const histogram = new Map();
  for (const row of changed) {
    const key = `${tensorEncodingLabel(row.baseline_encoding)} -> ${tensorEncodingLabel(row.candidate_encoding)}`;
    histogram.set(key, (histogram.get(key) || 0) + 1);
  }
  const assignmentHash = (analysis, side) => analysis?.on_device_llm?.storage?.tensor_encoding_assignment_sha256
    || createHash("sha256").update(canonicalJson(alignment.map((row) => row[side]).filter(Boolean)
      .map((row) => ({ name: row.name, dtype: tensorEncoding(row), shape: row.shape, byte_length: row.serialized_byte_length_decimal }))
      .sort((a, b) => String(a.name).localeCompare(String(b.name))))).digest("hex");
  const offset = Math.min(nonNegativeInteger(parsed.tensorOffset) ?? 0, changed.length);
  const requestedLimit = positiveSafeIntegerOrNull(parsed.tensorLimit);
  const end = requestedLimit === null ? changed.length : Math.min(changed.length, offset + requestedLimit);
  const body = {
    schema: "deepbom.tensor_encoding_diff.v1",
    semantic_diff_sha256: delta.semantic_diff_sha256,
    format: delta.format,
    baseline: { ...delta.baseline, tensor_encoding_assignment_sha256: assignmentHash(baselineAnalysis, "baseline") },
    candidate: { ...delta.candidate, tensor_encoding_assignment_sha256: assignmentHash(candidateAnalysis, "candidate") },
    transition_histogram: [...histogram].sort(([left], [right]) => left.localeCompare(right)).map(([transition, tensor_count]) => ({ transition, tensor_count })),
    changed_tensor_count: changed.length,
    tensors: changed.slice(offset, end),
    pagination: {
      offset,
      limit: requestedLimit,
      total: changed.length,
      complete: end >= changed.length,
      next_offset: end < changed.length ? end : null,
    },
    interpretation_boundary: "Tensor rows compare serialized storage coordinates with the same names or canonical IDs. They do not prove training lineage, semantic layer identity, runtime precision, or task-quality impact.",
  };
  return { ...body, tensor_diff_sha256: createHash("sha256").update(canonicalJson(body)).digest("hex") };
}

function tensorEncoding(row) {
  return row?.encoding || row?.dtype || null;
}

function tensorEncodingLabel(value) {
  if (!value) return "absent";
  if (typeof value === "string") return value;
  return String(value.name || value.dtype || value.encoding || "unknown");
}

function buildTensorDiffSummary(document) {
  const lines = [
    `DEEPBOM ${VERSION} tensor encoding diff`,
    `Baseline assignment: sha256:${document.baseline.tensor_encoding_assignment_sha256}`,
    `Candidate assignment: sha256:${document.candidate.tensor_encoding_assignment_sha256}`,
    `Changed tensors: ${document.changed_tensor_count}`,
    ...document.transition_histogram.map((row) => `  - ${row.transition}: ${row.tensor_count}`),
    `Evidence boundary: ${document.interpretation_boundary}`,
    "",
  ];
  return lines.join("\n");
}

function buildTensorDiffMarkdown(document) {
  return [
    "# DEEPBOM tensor encoding diff",
    "",
    `- Baseline assignment SHA-256: \`${document.baseline.tensor_encoding_assignment_sha256}\``,
    `- Candidate assignment SHA-256: \`${document.candidate.tensor_encoding_assignment_sha256}\``,
    `- Changed tensors: **${document.changed_tensor_count}**`,
    "",
    markdownTable(["Transition", "Tensor count"], document.transition_histogram.map((row) => [row.transition, row.tensor_count])),
    "",
    markdownTable(["Tensor", "Status", "Baseline", "Candidate", "Changed fields"], document.tensors.map((row) => [
      row.tensor, row.status, tensorEncodingLabel(row.baseline_encoding), tensorEncodingLabel(row.candidate_encoding), row.changed_fields.join(", "),
    ])),
    "",
    `> ${document.interpretation_boundary}`,
    "",
  ].join("\n");
}

function buildVerifyMarkdown(document) {
  const rows = document.comparison.mismatches.map((item) => [
    item.parameter_id || "document", item.field, displayValue(item.expected), displayValue(item.declared),
  ]);
  return [
    `# DEEPBOM external-interface verification`,
    "",
    `- Artifact: \`${markdownEscape(document.artifact.filename)}\``,
    `- SHA-256: \`${document.artifact.sha256}\``,
    `- Result: **${document.comparison.gate_result.toUpperCase()}** (${markdownEscape(document.comparison.status)})`,
    "",
    markdownTable(["Parameter", "Field", "Artifact", "Declaration"], rows),
    markdownTable(["Input range", "Status", "Maximum endpoint distance"], (document.comparison.input_domain_checks || []).map(row=>[row.parameter_id,row.status,row.maximum_clipping])),
    "",
    `> ${document.interpretation_boundary}`,
    "",
  ].join("\n");
}

function buildBomReconciliationSummary(document) {
  const lines = [
    `DEEPBOM ${VERSION} BOM-to-artifact reconciliation`,
    `Artifact: ${document.artifact.filename} | sha256:${document.artifact.sha256}`,
    `BOM: ${document.bom_source?.filename || "supplied document"}${document.bom_source?.sha256 ? ` | sha256:${document.bom_source.sha256}` : ""}`,
    `Binding: ${document.binding.status}${document.subject?.bom_ref ? ` | ${document.subject.bom_ref}` : ""}`,
    `Result: ${document.result_label} | ${document.status}`,
    `Fields: ${document.counts.match} match | ${document.counts.mismatch} mismatch | ${document.counts.absent_in_bom} absent | ${document.counts.not_assessable_from_artifact} not assessable | ${document.counts.unsupported_mapping} unsupported`,
  ];
  const coverage = document.property_coverage;
  if (coverage) lines.push(`BOM properties: ${coverage.supplied} supplied | ${coverage.accounted} accounted | ${coverage.compared} compared | ${coverage.counts.not_assessable_from_artifact} not assessable | ${coverage.counts.unsupported_mapping} unsupported | ${coverage.duplicate_occurrences} duplicate occurrences`);
  lines.push(`Coverage: ${document.coverage_complete ? "complete within stated field scope" : "partial; no full verification claim"}`);
  for (const diagnostic of document.binding.diagnostics || []) lines.push(`Binding detail: ${diagnostic}`);
  for (const item of document.comparisons.filter((row) => row.status !== "match").slice(0, 12)) {
    lines.push(`  - ${item.status}: ${item.field}`);
  }
  if (document.comparisons.filter((row) => row.status !== "match").length > 12) lines.push("  - additional rows are available in JSON output");
  lines.push(`Evidence boundary: ${document.interpretation_boundary}`);
  lines.push("Exit codes: 0 no contradiction, 2 artifact contradiction, 3 invalid declaration or ambiguous subject binding.");
  return `${lines.join("\n")}\n`;
}

function buildBomReconciliationMarkdown(document) {
  const rows = document.comparisons.map((item) => [
    item.field, item.status, displayValue(item.artifact_observation), displayValue(item.bom_declaration), item.comparison_basis,
  ]);
  return [
    "# DEEPBOM BOM-to-artifact reconciliation",
    "",
    `- Artifact: \`${markdownEscape(document.artifact.filename)}\``,
    `- Artifact SHA-256: \`${document.artifact.sha256}\``,
    `- Binding: **${markdownEscape(document.binding.status)}**`,
    `- Result: **${document.result_label}** (${markdownEscape(document.status)})`,
    "",
    `- Property coverage: ${document.property_coverage ? `${document.property_coverage.accounted}/${document.property_coverage.supplied} supplied occurrences accounted; ${document.property_coverage.compared} compared` : "not assessed; subject unresolved"}`,
    `- Coverage complete within stated scope: ${document.coverage_complete}`,
    "",
    markdownTable(["Field", "Status", "Artifact observation", "BOM declaration", "Basis"], rows),
    "",
    `> ${document.interpretation_boundary}`,
    "",
  ].join("\n");
}

function buildContractCaptureSummary(document) {
  return [
    `DEEPBOM ${VERSION} artifact-derived interface baseline`,
    `Artifact: ${document.artifact.filename} | sha256:${document.artifact_sha256}`,
    `Parameters: ${document.parameters.length}`,
    `Ledger: sha256:${document.interface_contract_ledger_sha256}`,
    `Baseline: sha256:${document.baseline_contract_sha256}`,
    `Evidence boundary: ${document.interpretation_boundary}`,
    "",
  ].join("\n");
}

function markdownTable(headers, rows) {
  const cell = (value) => markdownEscape(displayValue(value ?? "")).replaceAll("\n", "<br>");
  return [
    `| ${headers.map(cell).join(" | ")} |`,
    `| ${headers.map(() => "---").join(" | ")} |`,
    ...rows.map((row) => `| ${row.map(cell).join(" | ")} |`),
  ].join("\n");
}

function markdownEscape(value) {
  return String(value ?? "").replaceAll("|", "\\|").replaceAll("`", "\\`");
}

function buildTensorTableProjection(analysis, reviewSummary, parsed = {}) {
  const tensorDataOffset = nonNegativeInteger(analysis.gguf?.tensor_data_offset);
  const completeTensors = (analysis.tensors || []).map((tensor) => {
    const elementCount = exactTensorElementCount(tensor.shape);
    const byteLength = nonNegativeInteger(tensor.byte_length);
    const relativeStart = nonNegativeInteger(tensor.data_offset);
    const relativeEnd = nonNegativeInteger(tensor.data_end);
    const effectiveBits = elementCount !== null && elementCount !== 0n && byteLength !== null
      ? formatRatio(BigInt(byteLength) * 8n, elementCount, 6)
      : null;
    return {
      index: nonNegativeInteger(tensor.index),
      name: String(tensor.name || ""),
      encoding: String(tensor.dtype || "unknown"),
      shape: Array.isArray(tensor.shape) ? tensor.shape : [],
      element_count: elementCount === null ? null : elementCount.toString(),
      effective_bits_per_element: effectiveBits,
      block_elements: nonNegativeInteger(tensor.block_elements),
      block_bytes: nonNegativeInteger(tensor.block_bytes),
      byte_length: byteLength,
      file_byte_start: tensorDataOffset !== null && relativeStart !== null ? tensorDataOffset + relativeStart : null,
      file_byte_end_exclusive: tensorDataOffset !== null && relativeEnd !== null ? tensorDataOffset + relativeEnd : null,
    };
  });
  const offset = Math.min(nonNegativeInteger(parsed.tensorOffset) ?? 0, completeTensors.length);
  const requestedLimit = positiveSafeIntegerOrNull(parsed.tensorLimit);
  const end = requestedLimit === null ? completeTensors.length : Math.min(completeTensors.length, offset + requestedLimit);
  const tensors = completeTensors.slice(offset, end);
  return {
    schema: "deepbom.tensor_table.v1",
    artifact: reviewSummary.artifact,
    scan_policy: analysis.cli_scan_policy || null,
    tensor_count: completeTensors.length,
    returned_tensor_count: tensors.length,
    pagination: {
      offset,
      limit: requestedLimit,
      total: completeTensors.length,
      complete: end >= completeTensors.length,
      next_offset: end < completeTensors.length ? end : null,
    },
    encoding_inventory: analysis.on_device_llm?.storage?.encoding_inventory || [],
    encoding_inventory_sha256: analysis.on_device_llm?.storage?.encoding_inventory_sha256 || null,
    encoding_inventory_signature_basis: analysis.on_device_llm?.storage?.encoding_inventory_signature_basis || null,
    tensor_encoding_assignment_sha256: analysis.on_device_llm?.storage?.tensor_encoding_assignment_sha256 || null,
    tensor_encoding_assignment_signature_basis: analysis.on_device_llm?.storage?.tensor_encoding_assignment_signature_basis
      ? `${analysis.on_device_llm.storage.tensor_encoding_assignment_signature_basis} For this table, each row's encoding value is projected as the signature field dtype.`
      : null,
    shape_order: "gguf_ne_order_innermost_first",
    columns: ["index", "name", "encoding", "shape", "element_count", "effective_bits_per_element", "block_elements", "block_bytes", "byte_length", "file_byte_start", "file_byte_end_exclusive"],
    tensors,
    interpretation_boundary: "Observed serialized tensor directory and derived storage ratios only. The table does not establish the quantization recipe, calibration or importance-matrix use, lineage, runtime placement, or model quality.",
  };
}

function positiveSafeIntegerOrNull(value) {
  return Number.isSafeInteger(value) && value > 0 ? value : null;
}

function exactTensorElementCount(shape) {
  const count = shapeElementCount(shape);
  return count ? BigInt(count.decimal) : null;
}

function buildEncodingInventoryProjection(analysis, reviewSummary) {
  const format = String(analysis.format || reviewSummary.artifact?.format || "unknown").toLowerCase();
  const shapeOrder = format === "gguf" ? "gguf_ne_order_innermost_first" : "declared_format_dimension_order";
  const assignments = (analysis.tensors || []).map((tensor) => {
    const elementCount = exactTensorElementCount(tensor.shape);
    const byteLength = firstNonNegativeInteger(tensor.byte_length, tensor.initializer_available_bytes,
      tensor.initializer_bytes, tensor.buffer_data_length);
    return {
      index: nonNegativeInteger(tensor.index),
      name: String(tensor.name || ""),
      encoding: String(tensor.dtype || "UNKNOWN"),
      shape: Array.isArray(tensor.shape) ? tensor.shape : [],
      element_count_decimal: elementCount === null ? null : elementCount.toString(),
      byte_length_decimal: byteLength === null ? null : String(byteLength),
      effective_bits_per_element: elementCount !== null && elementCount !== 0n && byteLength !== null
        ? formatRatio(BigInt(byteLength) * 8n, elementCount, 6) : null,
      parameterization: String(tensor.quantization_parameterization || (Number(tensor.block_elements || 0) > 1 ? "format_defined_block" : "not_declared")),
      axis: Number.isSafeInteger(tensor.quantization_axis) ? tensor.quantization_axis : null,
      block_elements: nonNegativeInteger(tensor.block_elements),
      block_bytes: nonNegativeInteger(tensor.block_bytes),
      scale_count: nonNegativeInteger(tensor.quant_scales ?? tensor.scale_count),
      zero_point_count: nonNegativeInteger(tensor.quant_zero_points ?? tensor.zero_point_count),
    };
  }).sort((left, right) => Number(left.index ?? 0) - Number(right.index ?? 0) || left.name.localeCompare(right.name));
  const aggregate = new Map();
  for (const row of assignments) {
    const current = aggregate.get(row.encoding) || {
      encoding: row.encoding, tensor_count: 0, element_count: 0n, byte_length: 0n, complete_elements: true, complete_bytes: true,
    };
    current.tensor_count += 1;
    if (row.element_count_decimal === null) current.complete_elements = false;
    else current.element_count += BigInt(row.element_count_decimal);
    if (row.byte_length_decimal === null) current.complete_bytes = false;
    else current.byte_length += BigInt(row.byte_length_decimal);
    aggregate.set(row.encoding, current);
  }
  const encodings = [...aggregate.values()].map((row) => ({
    encoding: row.encoding,
    tensor_count: row.tensor_count,
    element_count_decimal: row.complete_elements ? row.element_count.toString() : null,
    byte_length_decimal: row.complete_bytes ? row.byte_length.toString() : null,
    effective_bits_per_element: row.complete_elements && row.complete_bytes && row.element_count !== 0n
      ? formatRatio(row.byte_length * 8n, row.element_count, 6) : null,
  })).sort((left, right) => {
    const leftBytes = left.byte_length_decimal === null ? -1n : BigInt(left.byte_length_decimal);
    const rightBytes = right.byte_length_decimal === null ? -1n : BigInt(right.byte_length_decimal);
    return leftBytes === rightBytes ? left.encoding.localeCompare(right.encoding) : leftBytes > rightBytes ? -1 : 1;
  });
  return {
    schema: "deepbom.tensor_encoding_inventory.v1",
    artifact: reviewSummary.artifact,
    format,
    scan_policy: analysis.cli_scan_policy || null,
    shape_order: shapeOrder,
    tensor_count: assignments.length,
    encoding_count: encodings.length,
    encodings,
    assignments,
    encoding_inventory_sha256: createHash("sha256").update(canonicalJson(encodings)).digest("hex"),
    encoding_inventory_signature_basis: "SHA-256 over UTF-8 RFC8785-JCS canonical JSON of the complete emitted encodings array in emitted order.",
    tensor_encoding_assignment_sha256: createHash("sha256").update(canonicalJson(assignments)).digest("hex"),
    tensor_encoding_assignment_signature_basis: "SHA-256 over UTF-8 RFC8785-JCS canonical JSON of the complete emitted assignments array sorted by numeric index then name.",
    interpretation_boundary: "Format-neutral serialized tensor encoding evidence only. Quantizer execution, calibration or importance-matrix use, source lineage, runtime kernels, and task quality are not inferred.",
  };
}

function firstNonNegativeInteger(...values) {
  for (const value of values) {
    const number = nonNegativeInteger(value);
    if (number !== null) return number;
  }
  return null;
}

function formatRatio(numerator, denominator, digits) {
  if (denominator === 0n) return null;
  const scale = 10n ** BigInt(digits);
  const rounded = (numerator * scale + denominator / 2n) / denominator;
  const whole = rounded / scale;
  const fraction = String(rounded % scale).padStart(digits, "0").replace(/0+$/, "");
  return fraction ? `${whole}.${fraction}` : String(whole);
}

function buildTensorTable(document) {
  const rows = [
    `DEEPBOM ${VERSION} serialized tensor table`,
    `Artifact: ${document.artifact.filename} | sha256:${document.artifact.sha256}`,
    `Tensors: ${document.tensor_count} | scan ${document.scan_policy?.effective_mode || "unknown"}`,
    "INDEX\tNAME\tENCODING\tSHAPE (GGUF ne0..; innermost first)\tBITS/ELEMENT\tBYTES\tFILE BYTE RANGE [start,end)",
  ];
  for (const tensor of document.tensors) {
    rows.push([
      tensor.index,
      tensor.name.replace(/[\t\r\n]+/g, " "),
      tensor.encoding,
      `[${tensor.shape.join("x")}]`,
      tensor.effective_bits_per_element ?? "unknown",
      tensor.byte_length ?? "unknown",
      tensor.file_byte_start === null || tensor.file_byte_end_exclusive === null
        ? "unknown"
        : `${tensor.file_byte_start},${tensor.file_byte_end_exclusive}`,
    ].join("\t"));
  }
  rows.push(`Assignment: sha256:${document.tensor_encoding_assignment_sha256 || "unavailable"}`);
  rows.push(`Evidence boundary: ${document.interpretation_boundary}`);
  rows.push("Machine-readable: add --json or --compact, or write with --output <path>.");
  return `${rows.join("\n")}\n`;
}

function buildEncodingInventoryTable(document) {
  const rows = [
    `DEEPBOM ${VERSION} format-neutral tensor encoding inventory`,
    `Artifact: ${document.artifact.filename} | sha256:${document.artifact.sha256}`,
    `Format: ${document.format} | tensors ${document.tensor_count} | encodings ${document.encoding_count}`,
    "ENCODING\tTENSORS\tELEMENTS\tBYTES\tBITS/ELEMENT",
  ];
  for (const row of document.encodings) rows.push([
    row.encoding,
    row.tensor_count,
    row.element_count_decimal ?? "N/A",
    row.byte_length_decimal ?? "N/A",
    row.effective_bits_per_element ?? "N/A",
  ].join("\t"));
  rows.push(`Inventory: sha256:${document.encoding_inventory_sha256}`);
  rows.push(`Assignment: sha256:${document.tensor_encoding_assignment_sha256}`);
  rows.push(`Evidence boundary: ${document.interpretation_boundary}`);
  return `${rows.join("\n")}\n`;
}

function buildBatchSummary(document) {
  const rows = [
    `DEEPBOM ${VERSION} deterministic batch audit`,
    `Manifest: ${document.manifest.filename} | sha256:${document.manifest.sha256}`,
    `Results: ${document.passed_count} pass | ${document.failed_count} fail`,
  ];
  for (const row of document.results) rows.push(`  - ${row.id}: ${row.status.toUpperCase()} | ${row.path}${row.output_file ? ` -> ${row.output_file}` : ""}`);
  rows.push(`Evidence boundary: ${document.interpretation_boundary}`);
  return `${rows.join("\n")}\n`;
}

function buildExploreSummary(pareto) {
  const frontier = (pareto.candidates || []).filter((candidate) => candidate.pareto_optimal);
  const lines = [
    `DEEPBOM ${VERSION} deterministic TFLite redesign exploration`,
    `Artifact: ${pareto.artifact.filename} | sha256:${pareto.source_sha256}`,
    `Target: ${pareto.target_profile?.label || pareto.target_id} (${pareto.target_id})`,
    `Candidates: ${pareto.evaluated_candidate_count} evaluated | ${pareto.accepted_candidate_count} accepted | ${pareto.rejected_candidate_count} rejected`,
    `Pareto frontier: ${pareto.frontier_candidate_count}`,
  ];
  for (const candidate of frontier.slice(0, 8)) {
    const request = candidate.request || {};
    lines.push(`  - ${candidate.candidate_id}: ${request.input_height}x${request.input_width}, width ${formatDecimal(request.width_multiplier, 3)} | ${formatDecimal(candidate.modeled_latency_ms, 3)} ms modeled | ${formatInteger(candidate.parameter_elements)} parameters`);
  }
  if (frontier.length > 8) lines.push(`  - ${frontier.length - 8} more; use --json for the complete candidate ledger`);
  lines.push(`Evidence boundary: ${pareto.interpretation_boundary}`);
  return `${lines.join("\n")}\n`;
}

function buildPlacementSummary(comparison, artifact) {
  const lines = [
    `DEEPBOM ${VERSION} N-way placement comparison`,
    `Artifact: ${artifact.filename}`,
    `Identity: sha256:${artifact.sha256}`,
    `Profiles: ${comparison.rows.length}/${comparison.available_profile_ids.length} selected/available`,
  ];
  if (!comparison.rows.length) lines.push("Placement: not applicable; no static execution profile exists for this artifact class.");
  for (const row of comparison.rows) {
    lines.push(`  - ${row.profile_id}: ${row.conditionally_eligible_ops}/${row.op_count} conditionally eligible | ${row.definite_exclusion_ops} excluded | ${row.unresolved_ops} unresolved | ${row.boundary_edge_count} logical boundary edges`);
  }
  lines.push(`Evidence boundary: ${comparison.interpretation_boundary}`);
  lines.push("Machine output: rerun with --json or --compact for source identities, exact state counts, and boundary payloads.");
  return `${lines.join("\n")}\n`;
}

function buildCapabilitiesSummary(capabilities) {
  const commands = capabilities.commands.map((row) => row.name).join(", ");
  const formats = capabilities.inputs.standalone_extensions.join(", ");
  return [
    `DEEPBOM ${capabilities.cli_version} CLI capabilities`,
    `Commands: ${commands}`,
    `Standalone inputs: ${formats}`,
    "Machine discovery: rerun with --json or --compact.",
    "Canonical automation outputs: envelope, CycloneDX 1.7, and SARIF 2.1.0.",
    "Exit codes: 0 pass, 1 invocation/analysis failure, 2 policy or verification block, 3 incomplete verification binding.",
    "",
  ].join("\n");
}

function buildAgentCapabilitiesText(capabilities) {
  return [
    `DEEPBOM ${capabilities.cli_version}: local static evidence for serialized AI deployment artifacts.`,
    `Use: deepbom <artifact> for a bounded summary; add --tensors for GGUF tensor storage; use diff for two same-format artifacts; use verify with --contract or --bom for explicit reconciliation.`,
    `Inputs: ${capabilities.inputs.standalone_extensions.join(", ")} plus supported package directories and immutable hash-bound remote sources.`,
    "Start with summary, then request --section, --pointer, --tensors, or --encoding-inventory. Prefer --error-format json for recovery.",
    "Do not use DEEPBOM to infer runtime assignment, latency, energy, model accuracy, safety, clinical validity, lineage, or regulatory conformity.",
    "Local files are not uploaded. Remote access occurs only for explicit immutable remote inputs and may write a content-addressed cache.",
    "Exit: 0 completed/no contradiction; 1 invocation or analysis failure; 2 configured policy or verification contradiction; 3 incomplete or ambiguous binding.",
    "",
  ].join("\n");
}

function buildAgentIntegrationSummary(document) {
  const rows = document.integrations || [document];
  const lines = [`DEEPBOM agent integration: ${document.action}`];
  for (const row of rows) {
    lines.push(`  ${row.target}: ${row.status} (${row.destination})`);
    for (const change of row.changes || []) lines.push(`    ${change.status}: ${change.path}`);
  }
  if (document.next_command) lines.push(`Apply: ${document.next_command}`);
  lines.push("");
  return lines.join("\n");
}

function buildSelfTestSummary(document) {
  return [
    `DEEPBOM ${document.version} installation self-test: ${document.status.toUpperCase()}`,
    ...document.checks.map((row) => `  ${row.status === "pass" ? "PASS" : "FAIL"} ${row.id}`),
    `Boundary: ${document.interpretation_boundary}`,
    "",
  ].join("\n");
}

function buildRuleExplanationSummary(document) {
  if (document.schema === "deepbom.rule_explanation_index.v1") {
    return ["Available rule explanations:", ...document.rules.map((row) => `  ${row.rule_id}  ${row.title}`), ""].join("\n");
  }
  if (document.schema === "deepbom.finding_rule_explanation.v1") {
    return [
      `${document.rule_id}: ${document.title}`,
      `Kind: ${document.finding_kind || (document.possible_finding_kinds || []).join(", ")}`,
      `Evidence: ${document.evidence_class_basis}`,
      `Trigger: ${document.trigger_contract}`,
      `Boundary: ${document.false_positive_boundary}`,
      `Remediation: ${document.remediation}`,
      `Implementation: ${document.source_reference?.path || "not recorded"}${document.source_reference?.line ? `:${document.source_reference.line}` : ""}`,
      "",
    ].join("\n");
  }
  return [
    `${document.rule_id}: ${document.title}`,
    `Question: ${document.question}`,
    `Evidence: ${document.evidence_class}`,
    `Method: ${document.method}`,
    `Implementation: ${document.implementation}`,
    ...document.limitations.map((value) => `Boundary: ${value}`),
    "",
  ].join("\n");
}

function buildAcceleratorSummary(profile) {
  const lines = [
    `DEEPBOM ${VERSION} NVIDIA accelerator observation`,
    `Profile: sha256:${profile.profile_sha256}`,
    `Devices: ${profile.devices.length}`,
  ];
  for (const device of profile.devices) {
    lines.push(`  - GPU ${device.index}: ${device.name} | CC ${device.compute_capability} | ${formatBytes(device.memory_total_bytes.decimal)}`);
  }
  lines.push(`Driver: ${profile.software.nvidia_driver.version}`);
  lines.push(`CUDA toolkit: ${profile.software.cuda_toolkit.version || profile.software.cuda_toolkit.status}`);
  lines.push(`TensorRT: ${profile.software.tensorrt.version || profile.software.tensorrt.status}`);
  lines.push("GPU roofline: not assessable without exact SM and memory-interface contracts.");
  lines.push(`Evidence boundary: ${profile.interpretation_boundary}`);
  return `${lines.join("\n")}\n`;
}

function displayValue(value) {
  if (typeof value === "string") return value;
  return JSON.stringify(value, bigintReplacer);
}

function formatSigned(value, suffix = "") {
  const number = Number(value);
  if (!Number.isFinite(number)) return "not assessable";
  return `${number > 0 ? "+" : ""}${formatDecimal(number, 3)}${suffix}`;
}

function formatSignedPercent(value) {
  const number = Number(value);
  if (!Number.isFinite(number)) return "not assessable";
  const percent = number * 100;
  return `${percent > 0 ? "+" : ""}${formatDecimal(percent, 1)}%`;
}

function formatDecimal(value, maximumFractionDigits = 3) {
  return new Intl.NumberFormat("en-US", { maximumFractionDigits }).format(Number(value));
}

function appendMemoryScenario(lines, memory) {
  if (!memory || typeof memory !== "object") return;
  const lowerBound = exactDecimal(memory.static_lower_bound_bytes?.decimal ?? memory.static_lower_bound_bytes?.value);
  const capacity = exactDecimal(memory.declared_capacity_bytes?.decimal ?? memory.declared_capacity_bytes?.value);
  if (lowerBound === null) return;
  const parts = [`${formatBytes(lowerBound)} static resident-set lower bound`];
  if (capacity !== null) parts.push(`${formatBytes(capacity)} declared capacity`);
  if (memory.status) parts.push(String(memory.status).replaceAll("_", " "));
  lines.push(`Memory scenario: ${parts.join(" | ")}`);
}

function appendTokenBudgetScenario(lines, scenario) {
  if (!scenario || typeof scenario !== "object") return;
  const budget = scenario.token_budget || {};
  const total = exactDecimal(budget.total_context_tokens?.decimal ?? scenario.context_length);
  if (total !== null) {
    const parts = [`${formatInteger(total)} total context tokens`, `${formatInteger(budget.text_tokens ?? scenario.text_context_length ?? total)} text`];
    if (Number(budget.image_count ?? scenario.image_count) > 0) {
      parts.push(`${formatInteger(budget.image_count ?? scenario.image_count)} image(s)`);
      parts.push(`${formatInteger(budget.tokens_per_image ?? scenario.tokens_per_image)} tokens/image`);
    }
    parts.push(scenario.serialized_context_contract?.assessment || "serialized context not assessed");
    lines.push(`Token scenario: ${parts.join(" | ")}`);
  }
  appendMemoryScenario(lines, scenario.memory_feasibility);
}

function evidenceBoundary(format) {
  if (format === "GGUF" || format === "SAFETENSORS") {
    return "the container does not serialize an executable DAG; runtime lowering, placement, latency, and task quality require separate evidence.";
  }
  if (format === "COREML") {
    return "serialized program evidence does not establish observed device placement, latency, task quality, or release readiness.";
  }
  return "static compatibility and cost results do not establish observed runtime assignment, latency, task quality, clinical validity, or release readiness.";
}

function nonNegativeInteger(value) {
  if (value === null || value === undefined || value === "") return null;
  const number = Number(value);
  return Number.isSafeInteger(number) && number >= 0 ? number : null;
}

function exactDecimal(value) {
  if (typeof value === "bigint") return value >= 0n ? value.toString() : null;
  if (typeof value === "string" && /^\d+$/.test(value)) return value;
  return nonNegativeInteger(value);
}

function parseArguments(argv) {
  const values = [...argv];
  const first = values[0] || "";
  if (["-h", "--help", "help"].includes(first)) return { help: true };
  if (["-v", "--version", "version"].includes(first)) return { version: true };
  const command = ["audit", "gguf", "batch", "verify", "contract", "diff", "lineage", "explore", "graph", "visualize", "model-summary", "placement", "capabilities", "accelerator", "self-test", "explain-rule", "integrate", "mcp"].includes(first) ? values.shift() : "audit";
  const contractAction = command === "contract" ? values.shift() || "" : "";
  const acceleratorAction = command === "accelerator" ? values.shift() || "" : "";
  const acceleratorProvider = command === "accelerator" ? values.shift() || "" : "";
  if (command === "integrate" && values.some(value => ["--help", "-h"].includes(value))) return { command, help: true };
  const integrationSelector = command === "integrate" ? values.shift() || "status" : "";
  const integrationAction = command !== "integrate" ? "" : integrationSelector === "remove" ? "remove" : integrationSelector === "status" ? "status" : "install";
  const integrationTarget = command !== "integrate" ? "" : integrationAction === "install"
    ? integrationSelector
    : (values[0] && !values[0].startsWith("-") ? values.shift() : "");
  const parsed = {
    command,
    contractAction,
    acceleratorAction,
    acceleratorProvider,
    integrationAction,
    integrationTarget,
    input: "",
    candidate: "",
    target: DEFAULT_TARGET,
    targetExplicit: false,
    targetProfile: "",
    contract: "",
    bom: "",
    componentRef: "",
    request: "",
    view: command === "graph" ? "architecture" : command === "visualize" ? "all" : "",
    orientation: "portrait",
    manifestVersion: 1, manifestVersionExplicit: false,
    outputFormat: command === "graph" ? "svg" : command === "visualize" ? "bundle" : command === "model-summary" ? "table" : "analysis",
    level: "auto",
    sourceGroup: "",
    sourceQuery: false, sourceOffset: 0, sourceLimit: 40, sourceSearch: "", sourceQueryOptions: false,
    output: "",
    batchOutputDir: "",
    policyOutput: "",
    reviewPolicy: "",
    policyProfile: "",
    failOn: "none",
    failOnExplicit: false,
    gate: "none",
    sections: [],
    pointer: "",
    listSections: false,
    tensorTable: false,
    tensorOffset: 0,
    tensorLimit: null,
    encodingInventory: false,
    noClobber: false,
    errorFormat: "text",
    timestamp: "",
    context: null,
    images: 0,
    tokensPerImage: null,
    batch: 1,
    stateBits: 16,
    memoryMib: null,
    tensorrtProfile: "",
    tensorrtParserEvidence: "",
    tensorrtEngineInspector: "",
    tensorrtLlmConfig: "",
    tensorrtLlmBinding: "",
    llmMemoryProfile: "",
    conversionReceipt: "",
    scan: "auto",
    scanExplicit: false,
    acceleratorProfile: "",
    acceleratorDeviceIndex: null,
    coreMlComputePlan: "",
    edgeTpuCompilerEvidence: "",
    liteRtQualcommEvidence: "",
    placementProfiles: null,
    placementProfilesExplicit: false,
    externalDataRoot: "",
    executorchBuild: "",
    cacheDir: "",
    expectedSha256: "",
    weightAnalysis: false,
    lineageImportance: "", lineagePolicy: "", lineageBaseline: "", lineageMethod: "nearest_even", lineageBiasMethod: "", lineageMapping: "", lineageDeclaration: "", lineageControls: "", foldBatchNorm: false, changePolicy: "", inputShapes: {}, fp16Risk: false,
    weightBaseline: "",
    weightOptions: "",
    weightMapping: "",
    activationEvidence: "",
    activationBaseline: "",
    metadata: "",
    evidenceFiles: "",
    metadataTemplate: "",
    offline: false,
    maxDownloadGib: 50,
    maxDownloadExplicit: false,
    deviceIndex: null,
    includeDeviceIdentifiers: false,
    listRules: false,
    json: false,
    compact: false,
    summary: false,
    formatExplicit: false,
    render: "",
    apply: false,
  };
  while (values.length) {
    const token = values.shift();
    if (token === "--target") {
      parsed.target = requiredValue(values, token);
      parsed.targetExplicit = true;
    }
    else if (token === "--target-profile") parsed.targetProfile = requiredValue(values, token);
    else if (token === "--contract") parsed.contract = requiredValue(values, token);
    else if (token === "--weight-analysis") parsed.weightAnalysis = true;
    else if (token === "--lineage-baseline") parsed.lineageBaseline = requiredValue(values, token);
    else if (token === "--lineage-bias-method") parsed.lineageBiasMethod = requiredValue(values, token);
    else if (token === "--lineage-importance") parsed.lineageImportance = requiredValue(values, token);
    else if (token === "--lineage-policy") parsed.lineagePolicy = requiredValue(values, token);
    else if (token === "--lineage-method") { parsed.lineageMethod = requiredValue(values, token); parsed.lineageMethodExplicit = true; }
    else if (token === "--lineage-controls") parsed.lineageControls = requiredValue(values, token);
    else if (token === "--lineage-declaration") parsed.lineageDeclaration = requiredValue(values, token);
    else if (token === "--lineage-mapping") parsed.lineageMapping = requiredValue(values, token);
    else if (token === "--fold-batchnorm") parsed.foldBatchNorm = true;
    else if (token === "--change-policy") parsed.changePolicy = requiredValue(values, token);
    else if (token === "--fp16-risk") parsed.fp16Risk = true;
    else if (token === "--input-shape") {
      const text=requiredValue(values,token), at=text.indexOf("=");
      if(at<1)throw Error("--input-shape requires name=dim,dim,...");
      const name=text.slice(0,at),parts=text.slice(at+1).split(",");
      if(Object.hasOwn(parsed.inputShapes,name)||!parts.length||parts.some(p=>!/^\d+$/.test(p)||!Number.isSafeInteger(Number(p))||Number(p)<1))throw Error("Invalid or repeated input shape.");
      Object.defineProperty(parsed.inputShapes,name,{value:parts.map(Number),enumerable:true});
    }
    else if (token === "--weight-baseline") parsed.weightBaseline = requiredValue(values, token);
    else if (token === "--weight-options") parsed.weightOptions = requiredValue(values, token);
    else if (token === "--weight-mapping") parsed.weightMapping = requiredValue(values, token);
    else if (token === "--activation-evidence") parsed.activationEvidence = requiredValue(values, token);
    else if (token === "--activation-baseline") parsed.activationBaseline = requiredValue(values, token);
    else if (token === "--metadata") parsed.metadata = requiredValue(values, token);
    else if (token === "--evidence-files") parsed.evidenceFiles = requiredValue(values, token);
    else if (token === "--metadata-template") parsed.metadataTemplate = requiredValue(values, token);
    else if (token === "--bom-variant") parsed.bomVariant = requiredValue(values, token);
    else if (token === "--bom-input") parsed.bomInput = requiredValue(values, token);
    else if (token === "--bom-input-template") parsed.bomInputTemplate = true;
    else if (token === "--merge-bom") parsed.mergeBom = requiredValue(values, token);
    else if (token === "--bom-relationship") parsed.bomRelationship = requiredValue(values, token);
    else if (token === "--expected-bom-sha256") parsed.expectedBomSha256 = requiredValue(values, token);
    else if (token === "--mcp-bom-export") parsed.mcpBomExport = true;
    else if (token === "--bom") parsed.bom = requiredValue(values, token);
    else if (token === "--component-ref") parsed.componentRef = requiredValue(values, token);
    else if (token === "--render") {
      parsed.render = requiredValue(values, token).toLowerCase();
      if (parsed.render !== "markdown") throw new Error("--render currently supports markdown.");
    }
    else if (token === "--request") parsed.request = requiredValue(values, token);
    else if (token === "--view") parsed.view = requiredValue(values, token).toLowerCase();
    else if (token === "--orientation") parsed.orientation = requiredValue(values, token).toLowerCase();
    else if (token === "--manifest-version") { parsed.manifestVersion = positiveInteger(requiredValue(values, token), token); parsed.manifestVersionExplicit = true; }
    else if (token === "--level") parsed.level = requiredValue(values, token).toLowerCase();
    else if (token === "--source-group") parsed.sourceGroup = requiredValue(values, token);
    else if (token === "--source-query") parsed.sourceQuery = true;
    else if (token === "--source-offset") { parsed.sourceOffset = parseNonNegativeInteger(requiredValue(values, token), token); parsed.sourceQueryOptions = true; }
    else if (token === "--source-limit") { parsed.sourceLimit = positiveInteger(requiredValue(values, token), token); parsed.sourceQueryOptions = true; }
    else if (token === "--source-search") { parsed.sourceSearch = requiredValue(values, token); parsed.sourceQueryOptions = true; }
    else if (token === "--context") parsed.context = positiveInteger(requiredValue(values, token), token);
    else if (token === "--images") parsed.images = positiveInteger(requiredValue(values, token), token);
    else if (token === "--tokens-per-image") parsed.tokensPerImage = positiveInteger(requiredValue(values, token), token);
    else if (token === "--batch") parsed.batch = positiveInteger(requiredValue(values, token), token);
    else if (token === "--state-bits") parsed.stateBits = stateBits(requiredValue(values, token));
    else if (token === "--memory-mib") parsed.memoryMib = positiveInteger(requiredValue(values, token), token);
    else if (token === "--tensorrt-profile") parsed.tensorrtProfile = requiredValue(values, token);
    else if (token === "--tensorrt-parser-evidence") parsed.tensorrtParserEvidence = requiredValue(values, token);
    else if (token === "--tensorrt-engine-inspector") parsed.tensorrtEngineInspector = requiredValue(values, token);
    else if (token === "--tensorrt-llm-config") parsed.tensorrtLlmConfig = requiredValue(values, token);
    else if (token === "--tensorrt-llm-binding") parsed.tensorrtLlmBinding = requiredValue(values, token);
    else if (token === "--llm-memory-profile") parsed.llmMemoryProfile = requiredValue(values, token);
    else if (token === "--conversion-receipt") parsed.conversionReceipt = requiredValue(values, token);
    else if (token === "--scan") {
      parsed.scan = requiredValue(values, token).toLowerCase();
      parsed.scanExplicit = true;
    }
    else if (token === "--accelerator-profile") parsed.acceleratorProfile = requiredValue(values, token);
    else if (token === "--accelerator-device") parsed.acceleratorDeviceIndex = parseNonNegativeInteger(requiredValue(values, token), token);
    else if (token === "--coreml-compute-plan") parsed.coreMlComputePlan = requiredValue(values, token);
    else if (token === "--edgetpu-compiler-evidence") parsed.edgeTpuCompilerEvidence = requiredValue(values, token);
    else if (token === "--litert-qualcomm-evidence") parsed.liteRtQualcommEvidence = requiredValue(values, token);
    else if (token === "--profiles") {
      parsed.placementProfiles = parsePlacementProfiles(requiredValue(values, token));
      parsed.placementProfilesExplicit = true;
    }
    else if (token === "--external-data-dir") parsed.externalDataRoot = requiredValue(values, token);
    else if (token === "--executorch-build") parsed.executorchBuild = requiredValue(values, token);
    else if (token === "--cache-dir") parsed.cacheDir = requiredValue(values, token);
    else if (token === "--expected-sha256") parsed.expectedSha256 = requiredValue(values, token).toLowerCase();
    else if (token === "--offline") parsed.offline = true;
    else if (token === "--max-download-gib") {
      parsed.maxDownloadGib = boundedPositiveInteger(requiredValue(values, token), token, 1024);
      parsed.maxDownloadExplicit = true;
    }
    else if (token === "--device") parsed.deviceIndex = parseNonNegativeInteger(requiredValue(values, token), token);
    else if (token === "--include-device-identifiers") parsed.includeDeviceIdentifiers = true;
    else if (token === "--format" || token === "--output-format") {
      if (parsed.summary) throw new Error("--summary conflicts with an explicit --format or --output-format.");
      const outputFormat = requiredValue(values, token).toLowerCase();
      if (outputFormat === "json" || outputFormat === "json-compact") {
        if (["graph", "visualize", "model-summary"].includes(parsed.command)) {
          parsed.outputFormat = "json";
          parsed.compact = outputFormat === "json-compact";
        } else {
          parsed.outputFormat = "analysis";
          parsed.json = outputFormat === "json";
          parsed.compact = outputFormat === "json-compact";
        }
      } else parsed.outputFormat = outputFormat;
      parsed.formatExplicit = true;
    }
    else if (token === "--summary") {
      if (parsed.formatExplicit || parsed.json || parsed.compact) throw new Error("--summary conflicts with --format, --output-format, --json, or --compact.");
      parsed.outputFormat = "summary";
      parsed.summary = true;
      parsed.formatExplicit = true;
    }
    else if (token === "--section") parsed.sections = parseSections(requiredValue(values, token));
    else if (token === "--pointer") parsed.pointer = requiredValue(values, token);
    else if (token === "--list-sections") parsed.listSections = true;
    else if (token === "--tensors") parsed.tensorTable = true;
    else if (token === "--tensor-offset") parsed.tensorOffset = parseNonNegativeInteger(requiredValue(values, token), token);
    else if (token === "--tensor-limit") parsed.tensorLimit = positiveInteger(requiredValue(values, token), token);
    else if (token === "--encoding-inventory") parsed.encodingInventory = true;
    else if (token === "--list" && parsed.command === "explain-rule") parsed.listRules = true;
    else if (token === "--output" || token === "-o") parsed.output = requiredValue(values, token);
    else if (token === "--batch-output-dir") parsed.batchOutputDir = requiredValue(values, token);
    else if (token === "--policy-output") parsed.policyOutput = requiredValue(values, token);
    else if (token === "--review-policy") parsed.reviewPolicy = requiredValue(values, token);
    else if (token === "--policy") {
      parsed.policyProfile = requiredValue(values, token).toLowerCase();
      if (!new Set(["engineering", "regulatory"]).has(parsed.policyProfile)) throw new Error("--policy must be engineering or regulatory.");
    }
    else if (token === "--fail-on") {
      parsed.failOn = normalizeFailOn(requiredValue(values, token));
      parsed.failOnExplicit = true;
    }
    else if (token === "--gate") {
      parsed.gate = requiredValue(values, token).toLowerCase();
      if (parsed.gate !== "defects") throw new Error("--gate must be defects.");
    }
    else if (token === "--no-clobber") parsed.noClobber = true;
    else if (token === "--apply") parsed.apply = true;
    else if (token === "--error-format") parsed.errorFormat = requiredValue(values, token).toLowerCase();
    else if (token === "--tf-metagraph") { const value=requiredValue(values,token);if(!/^\d+$/.test(value)||!Number.isSafeInteger(Number(value)))throw Error('--tf-metagraph requires a nonnegative integer');parsed.tfMetagraph=Number(value); }
    else if (token === "--timestamp") parsed.timestamp = normalizeTimestamp(requiredValue(values, token));
    else if (token === "--json") {
      if (parsed.summary) throw new Error("--json conflicts with --summary.");
      parsed.json = true;
    }
    else if (token === "--compact") {
      if (parsed.summary) throw new Error("--compact conflicts with --summary.");
      parsed.compact = true;
    }
    else if (token === "--help" || token === "-h") parsed.help = true;
    else if (token === "--version" || token === "-v") parsed.version = true;
    else if (token.startsWith("-")) throw new Error(unknownOptionMessage(token));
    else if (!parsed.input) parsed.input = token;
    else if (["diff","lineage"].includes(parsed.command) && !parsed.candidate) parsed.candidate = token;
    else throw new Error(`Unexpected positional argument: ${token}`);
  }
  if (parsed.command === "graph" && (parsed.json || parsed.compact)) {
    if (parsed.formatExplicit && parsed.outputFormat !== "json") throw new Error("--json or --compact conflicts with an explicit non-JSON graph --format.");
    parsed.outputFormat = "json";
  }
  if (parsed.command === "visualize" && (parsed.json || parsed.compact)) {
    if (parsed.formatExplicit && parsed.outputFormat !== "json") throw new Error("--json or --compact conflicts with an explicit non-JSON visualize --format.");
    parsed.outputFormat = "json";
  }
  if (parsed.command === "model-summary" && (parsed.json || parsed.compact)) {
    if (parsed.formatExplicit && parsed.outputFormat !== "json") throw new Error("--json or --compact conflicts with an explicit non-JSON model-summary --format.");
    parsed.outputFormat = "json";
  }
  if (parsed.outputFormat === "summary" && (parsed.json || parsed.compact)) {
    throw new Error("--output-format summary conflicts with --json or --compact.");
  }
  if (parsed.batchOutputDir && parsed.command !== "batch") throw new Error("--batch-output-dir is valid only with the batch command.");
  const outputFormats = parsed.command === "graph"
    ? new Set(["svg", "png", "html", "mermaid", "dot", "json"])
    : parsed.command === "visualize"
      ? new Set(["bundle", "json"])
    : parsed.command === "model-summary"
      ? new Set(["table", "markdown", "json"])
    : parsed.command === "capabilities"
      ? new Set(["analysis", "agent-json", "agent-text"])
      : new Set(["analysis", ...AUDIT_OUTPUT_FORMATS.filter((format) => !["json", "json-compact"].includes(format))]);
  if (!outputFormats.has(parsed.outputFormat)) {
    throw new Error(parsed.command === "graph"
      ? "--format must be svg, png, html, mermaid, dot, or json for graph."
      : parsed.command === "visualize"
        ? "--format must be bundle or json for visualize."
      : parsed.command === "model-summary"
        ? "--format must be table, markdown, json, or json-compact for model-summary."
      : `--format must be ${AUDIT_OUTPUT_FORMATS.join(", ")}.`);
  }
  if (parsed.command === "graph" && !new Set(["structure", "placement", "quantization", "architecture", "source"]).has(parsed.view)) {
    throw new Error("--view must be structure, placement, quantization, architecture, or source.");
  }
  if (!new Set(["text", "json"]).has(parsed.errorFormat)) throw new Error("--error-format must be text or json.");
  if (parsed.apply && parsed.command !== "integrate") throw new Error("--apply is valid only with deepbom integrate.");
  if (parsed.json && parsed.compact) throw new Error("--json and --compact are mutually exclusive.");
  if (parsed.render && !["audit", "gguf", "verify", "diff"].includes(parsed.command)) {
    throw new Error("--render is valid only with audit, gguf, verify, or diff.");
  }
  if (parsed.command === "visualize") {
    const views = parsed.view === "all" ? MODEL_IR_VIEW_IDS : parsed.view.split(",").map((value) => value.trim()).filter(Boolean);
    if (!views.length || views.some((view) => !MODEL_IR_VIEW_IDS.includes(view))) {
      throw new Error(`--view must be all or a comma-separated subset of: ${MODEL_IR_VIEW_IDS.join(", ")}.`);
    }
    if (!new Set(["portrait", "landscape"]).has(parsed.orientation)) throw new Error("--orientation must be portrait or landscape.");
  } else if (parsed.orientation !== "portrait") throw new Error("--orientation is valid only with the visualize command.");
  if (![...MODEL_SUMMARY_LEVELS, "source"].includes(parsed.level)) throw new Error(`--level must be ${[...MODEL_SUMMARY_LEVELS, "source"].join(", ")}.`);
  if (parsed.sourceGroup && !((parsed.command === "graph" && parsed.view === "source") || (parsed.command === "model-summary" && parsed.level === "source"))) throw new Error("--source-group requires graph --view source or model-summary --level source.");
  if (parsed.sourceQuery && (parsed.command !== "model-summary" || parsed.level !== "source" || parsed.outputFormat !== "json")) throw new Error("--source-query requires model-summary --level source --format json.");
  if (parsed.sourceQueryOptions && !parsed.sourceQuery) throw new Error("Source pagination/search options require --source-query.");
  if (parsed.sourceLimit > 100 || parsed.sourceSearch.length > 256) throw new Error("Source query requires limit 1–100 and search at most 256 characters.");
  if (![1, 2].includes(parsed.manifestVersion) || (parsed.command !== "visualize" && parsed.manifestVersionExplicit)) throw new Error("--manifest-version 1|2 is supported by visualize.");
  if (parsed.command !== "model-summary" && parsed.level !== "auto") throw new Error("--level is valid only with the model-summary command.");
  if (parsed.render && (parsed.json || parsed.compact || parsed.outputFormat !== "analysis")) {
    throw new Error("--render markdown cannot be combined with JSON, summary, CycloneDX, SARIF, envelope, or graph output formats.");
  }
  const selectionCount = Number(parsed.sections.length > 0) + Number(Boolean(parsed.pointer))
    + Number(parsed.listSections) + Number(parsed.tensorTable) + Number(parsed.encodingInventory);
  if (selectionCount > 1) throw new Error("--tensors, --encoding-inventory, --section, --pointer, and --list-sections are mutually exclusive.");
  if (selectionCount && parsed.outputFormat !== "analysis") throw new Error("--tensors, --encoding-inventory, --section, --pointer, and --list-sections require JSON analysis output when combined with an explicit output format.");
  return parsed;
}

function parseSections(value) {
  const sections = String(value).split(",").map((item) => item.trim()).filter(Boolean);
  if (!sections.length || sections.some((item) => !/^[a-z0-9_.-]+$/i.test(item))) {
    throw new Error("--section requires a comma-separated list of section names.");
  }
  return [...new Set(sections)];
}

function requiredValue(values, option) {
  const value = values.shift();
  if (!value || value.startsWith("--")) throw new Error(`${option} requires a value.`);
  return value;
}

function parsePlacementProfiles(value) {
  if (String(value).trim().toLowerCase() === "all") return null;
  const profiles = String(value).split(",").map((item) => item.trim()).filter(Boolean);
  if (!profiles.length || profiles.some((item) => !/^[a-z0-9][a-z0-9_.-]*$/i.test(item))) {
    throw new Error("--profiles must be all or a comma-separated list of placement profile IDs.");
  }
  if (new Set(profiles).size !== profiles.length) throw new Error("--profiles must not contain duplicate profile IDs.");
  return profiles;
}

function normalizeTimestamp(value) {
  const milliseconds = Date.parse(value);
  if (!Number.isFinite(milliseconds)) throw new Error("--timestamp must be an ISO-8601 timestamp.");
  return new Date(milliseconds).toISOString();
}

function positiveInteger(value, option) {
  const parsed = Number(value);
  if (!Number.isSafeInteger(parsed) || parsed <= 0) throw new Error(`${option} must be a positive safe integer.`);
  return parsed;
}

function boundedPositiveInteger(value, option, maximum) {
  const parsed = positiveInteger(value, option);
  if (parsed > maximum) throw new Error(`${option} must not exceed ${maximum}.`);
  return parsed;
}

function parseNonNegativeInteger(value, option) {
  const parsed = Number(value);
  if (!Number.isSafeInteger(parsed) || parsed < 0) throw new Error(`${option} must be a non-negative safe integer.`);
  return parsed;
}

function stateBits(value) {
  const parsed = positiveInteger(value, "--state-bits");
  if (![8, 16, 32].includes(parsed)) throw new Error("--state-bits must be 8, 16, or 32.");
  return parsed;
}

function bigintReplacer(_key, value) {
  return typeof value === "bigint" ? value.toString() : value;
}

async function readJsonDocument(filePath) {
  return (await readJsonSidecar(filePath, "JSON document", MAX_JSON_SIDECAR_BYTES)).document;
}

async function readJsonSidecar(filePath, role, maximumBytes = MAX_JSON_SIDECAR_BYTES) {
  const resolved = path.resolve(filePath);
  try {
    const handle=await open(resolved,'r');let bytes;
    try{
      if(!(await handle.stat()).isFile())throw new Error('expected a regular JSON file');
      const buffer=Buffer.alloc(maximumBytes+1);let used=0;
      while(used<buffer.length){const {bytesRead}=await handle.read(buffer,used,buffer.length-used,null);if(!bytesRead)break;used+=bytesRead;}
      bytes=buffer.subarray(0,used);
    }finally{await handle.close();}
    if (bytes.byteLength > maximumBytes) throw new Error(`byte length ${bytes.byteLength} exceeds the ${maximumBytes}-byte limit`);
    const source = new TextDecoder("utf-8", { fatal: true }).decode(bytes);
    return {
      role,
      path: path.basename(resolved),
      byte_length: bytes.byteLength,
      sha256: createHash("sha256").update(bytes).digest("hex"),
      document: parseStrictJson(source, role),
    };
  } catch (error) {
    throw new Error(`Cannot read ${role} JSON ${resolved}: ${error?.message || error}`);
  }
}

function printHelp(command) {
  if (command === "gguf") { printGgufHelp(); printMetadataHelp(); return; }
  process.stdout.write(`DEEPBOM ${VERSION}\n\nUsage:\n  deepbom audit <artifact-or-package> [options]\n  deepbom gguf <artifact.gguf> [options]\n  deepbom verify <artifact> --contract <json> [options]\n  deepbom verify <artifact> --bom <cyclonedx-1.7.json> [--component-ref <bom-ref>]\n  deepbom contract capture <artifact> [-o baseline.interface-contract.json]\n  deepbom batch <manifest.json> --batch-output-dir <directory> [options]\n  deepbom diff <baseline-artifact-or-package> <candidate-artifact-or-package> [options]\n  deepbom lineage <baseline.onnx> <candidate.onnx> [options]\n  deepbom explore <artifact.tflite> [options]\n  deepbom graph <artifact> [options]\n  deepbom visualize <artifact> [options]\n  deepbom accelerator collect nvidia [options]\n  deepbom review <evidence.json> [more.json] [--artifact FILE] --format bundle --output review.zip\n  deepbom receipts <receipt.json> [more.json] --output chain.json\n  deepbom capabilities [--json|--compact]\n\nSupported inputs:\n  Stable or existing: .tflite, .onnx, .gguf, .safetensors, .mlmodel, .pte, .ptd\n  Preview static graph: GraphDef or saved_model.pb\n  Preview safe envelope: .h5, .hdf5, .keras, .pt2, .pt, .pth, .ckpt\n  Packages: .mlpackage directories and sharded SafeTensors repository directories\n\nOptions:\n  --target <id>          TFLite target profile (default: ${DEFAULT_TARGET})\n  --target-profile <json>\n                          Bind a strict custom TFLite target profile (mutually exclusive with --target)\n  --contract <json>      Production external-interface contract for verify\n  --bom <json>           Reconcile CycloneDX 1.7 claims with the selected artifact\n  --component-ref <ref>  Explicitly select a BOM component; hash disagreements still block\n  --expected-sha256 <hex> Require the exact artifact digest before analysis\n  --summary             Compatibility alias for --output-format summary\n  --request <json>       Bound redesign request for explore\n  --external-data-dir <directory>\n                          Resolve ONNX external_data or ExecuTorch PTD sidecars from this directory\n  --context <tokens>     Declared text-token scenario for a statically derived LLM KV contract\n  --images <count>       Declared image count; requires --tokens-per-image\n  --tokens-per-image <count>\n                          Declared projector output tokens per image; never inferred\n  --batch <count>        LLM scenario batch size (default: 1)\n  --state-bits <bits>    LLM state width: 8, 16, or 32 (default: 16)\n  --memory-mib <MiB>     Compare the conditional lower bound with a declared capacity\n  --tensorrt-profile <json>\n                          Bind an ONNX TensorRT native/ORT EP build profile\n  --tensorrt-parser-evidence <json>\n                          Import identity-bound TensorRT parser/build evidence\n  --tensorrt-llm-config <json>\n                          Assess a TensorRT-LLM engine config with SafeTensors\n  --tensorrt-llm-binding <json>\n                          Bind that config to model-source/component digests\n  --llm-memory-profile <json>\n                          Evaluate serialized layer/state lower bounds against declared CPU and accelerator pools\n  --output-format <kind> summary, json, json-compact, envelope, cyclonedx, spdx, spdx-3.0.1, or sarif\n  --weight-analysis     Weight IR plus channels, similarity, SVD, sparsity and quantization; JSON output\n  --lineage-baseline <onnx> Add exhaustive conversion-consistency evidence to audit/BOM
  --lineage-bias-method <method> Override bias quotient: nearest_even or nearest_even_fp32
  --lineage-importance <file>  Bound legacy llama.cpp importance matrix\n  --lineage-policy <name> candidate_parameters, no_clipping, saturation_review, full_reference
  --lineage-method <method> ${LINEAGE_METHODS.join(", ")} (default: nearest_even)
  --lineage-controls <json> Compare per-tensor cosine with labelled control receipts
  --lineage-declaration <json> Bind a retained parent declaration to both pinned files
  --lineage-mapping <json> Explicit [{baseline: name, candidate: name}] tensor pairs
  --fold-batchnorm       Compare explicitly folded Conv-BatchNorm FP32 parameters
  --change-policy <json> Enforce declared allowed changes with diff (0/pass, 2/block, 3/pending)
  --input-shape <name=dims> Bind an ONNX input scenario, e.g. data=1,3,224,224; repeatable
  --fp16-risk            Inspect every supported ONNX initializer for binary16 range loss
  --weight-baseline <artifact>\n                          ONNX defaults to fast lineage; add --weight-analysis for advanced statistics\n  --weight-options <json>\n                          Explicit axes, tensor selection and bounded analysis budgets\n  --weight-mapping <json>\n                          Explicit tensor pairs and candidate axis permutations\n  --activation-evidence <json>\n                          Import hash-bound runtime captures as Activation IR; no execution\n  --activation-baseline <json>\n                          Compare a reference capture for the same artifact; requires --activation-evidence\n  --section <names>      Emit selected analysis sections; use --list-sections to discover names\n  --pointer <pointer>    Emit one RFC 6901 JSON Pointer result with artifact identity\n  --list-sections        List selectable analysis sections for this artifact\n  --gate defects         Exit 2 only when an artifact_defect finding is present\n  --timestamp <iso>      Fixed generation timestamp; SOURCE_DATE_EPOCH is also honored\n  --fail-on <severity>   Compatibility severity gate: informational, low, medium, or high\n  --policy-output <path> Write the deterministic finding-gate decision JSON\n  --output, -o <path>    Atomically write the complete document; use - for stdout\n  --no-clobber           Refuse to replace an existing output or policy file\n  --error-format <kind>  text or json structured stderr (default: text)\n  --json                 Compatibility alias for --output-format json\n  --compact              Compatibility alias for --output-format json-compact\n  --version              Print version\n  --help                 Show this help\n\nSafe-envelope boundary:\n  Keras, HDF5, PT2, and PyTorch checkpoint previews do not construct framework objects or claim an executable graph.\n\nExit codes:\n  0 pass; 1 invocation/input/analysis/output failure; 2 policy or verification block; 3 incomplete verification binding; 4 expected SHA-256 mismatch\n`);
  process.stdout.write("\nAdditional command:\n  deepbom model-summary <artifact> [--level auto|operation|block|storage|source] [--format table|markdown|json|json-compact]\n");
  process.stdout.write("\nSavedModel package preview:\n  TensorFlow SavedModel directories are accepted with bounded member hashing and selected MetaGraph projection (--tf-metagraph, default 0).\n  GraphDef, Keras config, and PT2 JSON expose serialized declarative relationships only; HDF5 fixed numeric datasets and SavedModel variables have bounded numeric inspection; PyTorch checkpoints remain safe-envelope-only.\n");
  process.stdout.write("\nGGUF quick inspection:\n  --tensors              Emit a concise tensor table; add --json or --compact for deepbom.tensor_table.v1\n");
  process.stdout.write("\nFormat-neutral tensor evidence:\n  --encoding-inventory   Emit serialized encoding counts, assignments, and reproducible hashes for GGUF, SafeTensors, ONNX, or TFLite\n");
  process.stdout.write("\nWindows-safe batch audit:\n  deepbom batch <manifest.json> --batch-output-dir <directory> [--json|--compact]\n  Manifest: deepbom.batch_manifest.v1 with safe relative paths and required SHA-256 identities\n");
  process.stdout.write("\nBuilt-in gate profiles:\n  --policy engineering  Block artifact defects; keep cautions and evidence gaps visible\n  --policy regulatory   Block artifact defects and unresolved evidence gaps; this is not a legal-compliance determination\n");
  process.stdout.write("\nHuman-readable audit output:\n  --output-format summary  Emit the bounded projection derived from deepbom.review_summary.v1\n  --summary                Compatibility alias for --output-format summary\n");
  process.stdout.write("\nInstallation and rule checks:\n  deepbom self-test [--json|--compact]\n  deepbom explain-rule <rule-id> [--json|--compact]\n  deepbom explain-rule --list\n");
  process.stdout.write("\nAgent-native local use (no hosted analysis server):\n  deepbom capabilities --format agent-json\n  deepbom integrate codex                  Preview .agents/skills/deepbom\n  deepbom integrate claude-code            Preview .claude/skills/deepbom\n  deepbom integrate generic                Preview skills/deepbom\n  deepbom integrate <target> --apply       Write only managed Skill files\n  deepbom integrate status [target]        Inspect without changing files\n  deepbom integrate remove <target>        Preview managed-file removal\n  deepbom integrate remove <target> --apply  Remove only unchanged managed files\n");
  process.stdout.write("\nAssistant tool access (Model Context Protocol over stdio, local process only):\n  deepbom mcp\n  Tools: deepbom_capabilities, deepbom_audit, deepbom_diff, deepbom_explain_rule\n  Audit default: bounded human summary; request envelope, section, or pointer for detail\n  Local paths: launch directory, or roots declared by DEEPBOM_MCP_ALLOWED_ROOTS\n");
  process.stdout.write("\nNVIDIA accelerator binding:\n  --accelerator-profile <json>\n                          Bind an observed NVIDIA host profile without inferring selected-build or runtime assignment\n  --accelerator-device <index>\n                          Select one device when the bound profile contains multiple NVIDIA devices\n");
  process.stdout.write("\nN-way placement comparison:\n  deepbom placement <artifact> [--profiles <id,id|all>] [--json|--compact]\n  --profiles <ids|all>   Compare selected independent profiles (default: all available profiles)\n");
  process.stdout.write("\nCompiled accelerator evidence:\n  --coreml-compute-plan <json>\n                          Import an artifact- and compiled-model-bound MLComputePlan estimate; not executed placement\n  --edgetpu-compiler-evidence <json>\n                          Import an artifact/compiler/invocation/compiled-artifact-bound Edge TPU operation ledger\n  --litert-qualcomm-evidence <json>\n                          Import an artifact/source/compiler/QNN-plan-bound operation ledger\n");
  process.stdout.write("\nConversion provenance:\n  --conversion-receipt <json>\n                          Bind a self-hashed source/converter/environment receipt to the observed output artifact. Source .pt/.pth/.h5 files are identified by digest only and are never deserialized.\n");
  process.stdout.write("\nSnapshot, provenance, evaluation and change review: deepbom evidence-workflow --help\n");
  process.stdout.write("\nSaved optimization reports: deepbom optimization-report <report.json> --help\n");
  process.stdout.write("\nNVIDIA accelerator observation:\n  deepbom accelerator collect nvidia [--device <index>] [--json|--compact]\n  --device <index>        Collect one NVIDIA device index (default: all devices)\n  --include-device-identifiers\n                          Include raw GPU UUID and PCI bus ID; hashes are always emitted\n");
  process.stdout.write("\nRemote artifact input (Hugging Face links resolve to a fixed commit):\n  https://huggingface.co/owner/repo/blob/main/model.onnx\n  hf://owner/repo@<40-hex-commit>/path\n  gs://bucket/object#generation=<generation>\n  https://host/path#sha256=<64-hex>\n  --expected-sha256 <hex> Add an independent content digest requirement\n  --cache-dir <directory> Use a content-addressed cache directory\n  --offline               Refuse network access and require a verified cache receipt\n  --max-download-gib <n>  Bound one remote download (default: 50, maximum: 1024)\n");
  process.stdout.write("\nBounded scan policy:\n  --scan <mode>           auto, structure, integrity, or full\n  GGUF/SafeTensors use range reads; auto selects structure above 10 GiB and streamed integrity above 2 GiB.\n  Monolithic TFLite/ONNX/ExecuTorch files above 1 GiB fail before full-file allocation.\n");
  process.stdout.write("\nRepeat-review policy:\n  --review-policy <json> Bind required analysis coverage, finding threshold, and identity-scoped expiring exceptions\n  --policy-output <path> Write the deterministic policy decision JSON\n  --policy, --gate, --review-policy, and --fail-on are mutually exclusive policy sources.\n");
  process.stdout.write("\nOutput format selection:\n  --output-format <kind>  Preferred unambiguous spelling for --format\n  --format <kind>         Backward-compatible alias; retained for existing automation\n");
  process.stdout.write("\nDeterministic graph export:\n  deepbom graph <artifact> --output-format svg -o graph.svg\n  --view <kind>           architecture (default), structure, placement, quantization, or source\n  Architecture uses source hierarchy or bounded connected groups; structure retains all operation nodes\n  --source-group <ref>    Select a hierarchy group (source view only)\n  Source view formats: svg, html, json; group boundaries retain external connections\n  --output-format <kind>  svg, png, html, mermaid, dot, or json for graph\n");
  process.stdout.write("\nRegulatory-document model views:\n  deepbom visualize <artifact> --view all --orientation portrait -o model-views.zip\n  --view <ids>            all or comma-separated identity-boundary, architecture-overview, block-detail, exhaustive, static-runtime, observed-runtime\n  --orientation <kind>    portrait or landscape ISO A4\n  --manifest-version <n>  1 (legacy default) or 2 (requested-view conservation)\n  --output-format <kind>  bundle (SVG, captions, manifest) or json manifest\n  These monochrome, hash-bound engineering views do not assert regulatory approval or standard conformance.\n");
  process.stdout.write("\nFormat-neutral Keras-style model summary:\n  deepbom model-summary <artifact> --level auto --format table\n  --level <kind>          auto (hierarchy table/Markdown; stable operation/storage JSON), operation, block, storage, or source\n  --source-group <ref>    Focus and expand a source group\n  --source-query         JSON page of groups; --source-group becomes parent filter\n  --source-offset <n>    Group query offset (default 0)\n  --source-limit <n>     Group query size 1–100 (default 40)\n  --source-search <text> Filter group paths/classes (maximum 256 characters)\n  --format <kind>         table, markdown, json, or json-compact\n  Rows are projections of deepbom.model_ir.v1; storage is not relabeled as trainable parameters and display order is not runtime order.\n");
  process.stdout.write("\nTensorRT optimized-engine option:\n  --tensorrt-engine-inspector <json>\n                          Import identity-bound TensorRT optimized-engine inspector evidence\n");
  process.stdout.write("\nExecuTorch selected-build option:\n  --executorch-build <json>\n                          Bind backend/operator inventories and runtime binary digests to a PTE audit\n");
  process.stdout.write("\nBOM variants (CycloneDX 1.7, SPDX 2.3 / 3.0.1):\n  --bom-variant standard|extended  Standard fields, or full analysis in permitted extension fields (default: extended)\n");
  process.stdout.write("\nProduct BOM integration (audit/gguf --output-format cyclonedx):\n  --merge-bom <json>            Add this model to an existing CycloneDX 1.4–1.7 BOM\n  --bom-relationship <kind>     inventory (default) or explicitly declared dependency\n  --expected-bom-sha256 <hex>   Verify the original product BOM file digest\n  --mcp-bom-export             Return generated BOM file data for the MCP transport\n");
  process.stdout.write("\nBOM declarations (audit/gguf with CycloneDX or SPDX output):\n  --bom-input-template   Create artifact-bound declaration JSON; fill source.name\n  --bom-input <file>     Import declaration JSON or completed SOURCES.md with claim records\n");
  process.stdout.write("\nArtifact reconciliation and baseline capture:\n  deepbom verify <artifact> --bom <cyclonedx-1.7.json> [--component-ref <bom-ref>]\n  deepbom contract capture <artifact> [-o baseline.interface-contract.json]\n  deepbom diff <baseline> <candidate> --tensors\n  --render markdown      Render audit, diff, or verify results as Markdown\n");
  process.stdout.write("\nAgent capability summary:\n  deepbom capabilities --format agent-text\n");
  process.stdout.write("\nAdditional exit code:\n  4 independently supplied artifact SHA-256 mismatch\n");
  printMetadataHelp();
}

function printMetadataHelp() {
  process.stdout.write(`${EVIDENCE_IR_NAME} — optional provenance:\n  --metadata-template <omop|generic>  Create a model-bound JSON input template\n  --metadata <json>                  Add ${PROVENANCE_IR.name} from declared metadata\n  --evidence-files <directory>       Read explicitly mapped local supporting files\n  --section provenance_ir            Select Provenance IR (JSON output)\n  With metadata: exit 2 = contradiction, 3 = incomplete checks, 0 = no observed contradiction.\n  Relationships remain declarations. CycloneDX projection supports 1.7; SPDX metadata projection is not implemented.\n`);
}

const CLI_OPTION_SPELLINGS = Object.freeze([
  "--accelerator-device", "--accelerator-profile", "--apply", "--batch", "--batch-output-dir",
  "--bom", "--cache-dir", "--compact", "--component-ref", "--context", "--contract",
  "--conversion-receipt", "--coreml-compute-plan", "--device", "--edgetpu-compiler-evidence",
  "--encoding-inventory", "--error-format", "--executorch-build", "--expected-sha256", "--fail-on",
  "--format", "--gate", "--help", "--images", "--include-device-identifiers", "--json", "--level",
  "--list", "--list-sections", "--litert-qualcomm-evidence", "--llm-memory-profile", "--max-download-gib", "--manifest-version",
  "--merge-bom", "--bom-relationship", "--expected-bom-sha256", "--mcp-bom-export",
  "--bom-input", "--bom-input-template", "--metadata", "--metadata-template", "--evidence-files", "--memory-mib", "--no-clobber", "--offline", "--orientation", "--output", "--output-format", "--pointer", "--policy",
  "--policy-output", "--profiles", "--render", "--request", "--review-policy", "--scan", "--section",
  "--state-bits", "--summary", "--target", "--target-profile", "--tensor-limit", "--tensor-offset", "--source-group", "--source-query", "--source-offset", "--source-limit", "--source-search",
  "--tensors", "--tensorrt-engine-inspector", "--tensorrt-llm-binding", "--tensorrt-llm-config",
  "--tensorrt-parser-evidence", "--tensorrt-profile", "--timestamp", "--tokens-per-image", "--version", "--view",
]);

function unknownOptionMessage(option) {
  const candidate = CLI_OPTION_SPELLINGS
    .map((known) => ({ known, distance: editDistance(option, known) }))
    .sort((left, right) => left.distance - right.distance || left.known.localeCompare(right.known))[0];
  const suggestion = candidate && candidate.distance <= Math.max(2, Math.floor(String(option).length / 3))
    ? ` Did you mean ${candidate.known}?`
    : "";
  return `Unknown option: ${option}.${suggestion}`;
}

function editDistance(left, right) {
  const a = String(left);
  const b = String(right);
  const row = Array.from({ length: b.length + 1 }, (_, index) => index);
  for (let i = 1; i <= a.length; i += 1) {
    let prior = row[0];
    row[0] = i;
    for (let j = 1; j <= b.length; j += 1) {
      const above = row[j];
      row[j] = Math.min(row[j] + 1, row[j - 1] + 1, prior + (a[i - 1] === b[j - 1] ? 0 : 1));
      prior = above;
    }
  }
  return row[b.length];
}

function printGgufHelp() {
  process.stdout.write(`DEEPBOM ${VERSION}\n\nUsage:\n  deepbom gguf <artifact.gguf> [options]\n\nGGUF inspection:\n  --tensors              Emit a concise tensor table; add --json or --compact for deepbom.tensor_table.v1\n  --scan <mode>           auto, structure, integrity, or full; --tensors defaults to structure\n  --context <tokens>      Bind a conditional text-token scenario\n  --images <count>        Bind image count; requires --tokens-per-image\n  --tokens-per-image <n>  Bind projector tokens per image\n  --batch <count>         Scenario batch size (default: 1)\n  --state-bits <bits>     State width: 8, 16, or 32 (default: 16)\n  --memory-mib <MiB>      Compare the lower bound with a declared capacity\n  --llm-memory-profile <json>\n                         Evaluate serialized layer/state lower bounds against declared pools\n\nEvidence selection:\n  --weight-analysis      Weight IR plus channels, similarity, SVD, sparsity and quantization; JSON output\n  --weight-baseline <artifact>\n                          ONNX defaults to fast lineage; add --weight-analysis for advanced statistics\n  --weight-options <json>\n                          Explicit axes, tensor selection and bounded analysis budgets\n  --weight-mapping <json>\n                          Explicit tensor pairs and candidate axis permutations\n  --activation-evidence <json>\n                          Import hash-bound runtime captures; no execution\n  --section <names>       Emit selected JSON sections\n  --pointer <pointer>     Emit one RFC 6901 JSON Pointer result\n  --list-sections         List selectable sections\n\nOutput and identity:\n  --json                  Pretty machine-readable JSON\n  --compact               Compact machine-readable JSON\n  --output, -o <path>     Atomically write output; use - for stdout\n  --no-clobber            Refuse to replace an output\n  --expected-sha256 <hex> Require an independent artifact digest\n  --cache-dir <directory> Use a content-addressed cache\n  --offline               Refuse network access\n  --help                  Show this GGUF-specific help\n\nEvidence boundary:\n  Serialized structure does not establish recipe execution, calibration or importance-matrix use, lineage, runtime placement, latency, or model quality.\n\nExit codes:\n  0 pass; 1 invocation/input/analysis/output failure; 2 policy block; 3 incomplete verification binding; 4 expected SHA-256 mismatch\n`);
  process.stdout.write("\nFormat-neutral tensor evidence:\n  --encoding-inventory   Emit deepbom.tensor_encoding_inventory.v1\n");
}

main(process.argv.slice(2)).catch((error) => {
  process.stderr.write(renderCliError(error));
  process.exitCode = exitCodeForCliError(error);
});

async function readBomDeclaration(filename){
  const handle=await open(filename,'r');try{const size=(await handle.stat()).size;if(size>BOM_INPUT_LIMIT)throw Error('BOM input exceeds 2 MiB');const bytes=Buffer.alloc(size+1);let offset=0;while(offset<bytes.length){const {bytesRead}=await handle.read(bytes,offset,bytes.length-offset,offset);if(!bytesRead)break;offset+=bytesRead;}if(offset!==size)throw Error('BOM input changed while reading');return new TextDecoder('utf-8',{fatal:true}).decode(bytes.subarray(0,size));}finally{await handle.close();}
}
