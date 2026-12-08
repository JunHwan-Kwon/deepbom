import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import {
  analyzeCoreMlPerChannelLinearFixture, buildCoreMlPerChannelLinearFixture, coreMlLegacyQuantizationSource,
  readCoreMlLegacyQuantizationCorpus,
} from "./coreml-legacy-quantization-corpus-lib.mjs";

const manifest = await readCoreMlLegacyQuantizationCorpus();
assert.equal(manifest.schema, "deepbom.coreml_legacy_quantization_contract_corpus.v1");
assert.equal(manifest.artifact_count, 1);
// This immutable corpus predates the additional reshape-builder source pin.
// Preserve its historical source inventory; every recorded digest must still
// match, and the exact regenerated artifact and numeric baseline below remain
// mandatory. The current builder pin has its own live source verification.
const currentSource = coreMlLegacyQuantizationSource();
const { neural_network_builder, neural_network_builder_sha256, ...historicalSource } = currentSource;
assert.equal(typeof neural_network_builder, "string");
assert.match(neural_network_builder_sha256, /^[a-f0-9]{64}$/);
assert.deepEqual(manifest.generator_source, Object.hasOwn(manifest.generator_source, "neural_network_builder") ? currentSource : historicalSource);
const artifact = manifest.artifacts[0];
assert.equal(artifact.provenance_class, "source_pinned_generated_contract_fixture");
assert.equal(artifact.ecosystem_prevalence_claim, false);
assert.equal(artifact.semantic_granularity, "per_output_channel");
const payload = await readFile(artifact.path);
assert.deepEqual(payload, buildCoreMlPerChannelLinearFixture());
assert.deepEqual(await analyzeCoreMlPerChannelLinearFixture(payload), artifact.baseline);
assert.deepEqual({
  storage: artifact.baseline.weight_storage, bits: artifact.baseline.number_of_bits,
  scheme: artifact.baseline.scheme, granularity: artifact.baseline.granularity, axis: artifact.baseline.axis,
  channels: artifact.baseline.channel_count, scales: artifact.baseline.scale_count, biases: artifact.baseline.bias_count,
  values: artifact.baseline.value_count, finite: artifact.baseline.finite_count,
  levels: artifact.baseline.quant_code_levels_used, assessed: artifact.baseline.quantization_assessment_status,
  per_axis_parameters: artifact.baseline.per_axis_quantized_weight_parameter_count,
}, {
  storage: "raw_quantized", bits: 4, scheme: "linear", granularity: "per_axis", axis: 0,
  channels: 2, scales: 2, biases: 2, values: 18, finite: 18, levels: 16,
  assessed: "assessed", per_axis_parameters: 1,
});
await assert.rejects(
  () => analyzeCoreMlPerChannelLinearFixture(buildCoreMlPerChannelLinearFixture({ scaleCount: 1 })),
  /scale\/bias cardinality does not match quantization axis 0 \(2\)/,
);
console.log("Core ML per-output-channel linear quantization corpus passed (pinned source, exact bytes, packed codes, and fail-closed cardinality). ");
