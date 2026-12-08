// Documentation ownership only. Maturity and extensions come from executable contracts.
// Checks are reproduction entry points, not assertions that a particular run passed.
export const INSPECTION_REFERENCE = {
  tflite: { sources: ['src/lib.rs', 'web/lib/tflite-analysis-contract.js'], checks: ['scripts/check-tflite-subgraph-inventory.mjs', 'scripts/check-tflite-sparse-storage.mjs'] },
  onnx: { sources: ['web/onnx.js', 'web/lib/onnx-operation-cost.js'], checks: ['scripts/check-onnx-operation-cost.mjs', 'scripts/check-onnx-type-sparse-contract.mjs'] },
  gguf: { sources: ['web/lib/gguf-storage-types.js', 'web/lib/serialized-structure-evidence.js'], checks: ['scripts/check-gguf-architecture-encoding-corpus.mjs', 'scripts/check-serialized-structure-evidence.mjs'] },
  safetensors: { sources: ['web/lib/safetensors-quantization-contract.js', 'web/lib/serialized-structure-evidence.js'], checks: ['scripts/check-safetensors-quantization-contract.mjs', 'scripts/check-floating-quantization.mjs'] },
  coreml: { sources: ['web/lib/coreml-mil-program.js', 'web/lib/coreml-blob.js'], checks: ['scripts/check-coreml-mlprogram-analysis.mjs', 'scripts/check-coreml-range-reader.mjs'] },
  executorch: { sources: ['web/executorch.js', 'web/lib/executorch-build-binding.js'], checks: ['scripts/check-executorch-analysis.mjs'] },
  graphdef: { sources: ['web/lib/safe-source-artifacts.js'], checks: ['scripts/check-safe-source-artifacts.mjs', 'scripts/check-model-ir-source-contracts.mjs'] },
  savedmodel: { sources: ['web/lib/safe-source-artifacts.js'], checks: ['scripts/check-safe-source-artifacts.mjs', 'scripts/check-model-ir-source-contracts.mjs'] },
  hdf5: { sources: ['web/lib/safe-source-artifacts.js'], checks: ['scripts/check-safe-source-artifacts.mjs', 'scripts/check-model-ir-source-contracts.mjs'] },
  keras: { sources: ['web/lib/safe-source-artifacts.js'], checks: ['scripts/check-safe-source-artifacts.mjs', 'scripts/check-model-ir-source-contracts.mjs'] },
  pt2: { sources: ['web/lib/safe-source-artifacts.js'], checks: ['scripts/check-safe-source-artifacts.mjs', 'scripts/check-model-ir-source-contracts.mjs'] },
  pytorch_checkpoint: { sources: ['web/lib/safe-source-artifacts.js'], checks: ['scripts/check-safe-source-artifacts.mjs'] },
};
