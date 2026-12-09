# Weight lineage consistency

Available from DEEPBOM 2.7.0. Read the [guide](https://deepbom.org/guides/weight-lineage/) or open [Search](https://deepbom.org/search/#lineage).

The receipt checks complete paired numeric values under a conversion hypothesis. It does not prove historical derivation, authenticate a publisher, establish executable graph equivalence or measure accuracy. Receipt hashes are integrity metadata, not signatures.

- Inputs: two ONNX files, embedded dense numeric graph initializers.
- Alignment: unique exact names, explicit quantized naming convention, unique operator-name/parameter-port pairs, or explicit one-to-one mappings. No shape-only pairing.
- Affine comparison: floating reference to INT8/UINT8/INT16/UINT16/INT32, per-tensor or per-axis. Exact binary-rational half-step and ties-to-even boundary decisions.
- Same dtype: exact decoded value equality. Changed quantized-baseline contracts remain unassessed.
- Optional fold: unambiguous inference Conv→BatchNormalization with recorded FP32 arithmetic and contributing parameters.
- Coverage: every candidate initializer, unmatched references, excluded affine parameters and other tensor scopes. No sampling. 100 million values per tensor.
- Limits: QAT/AdaRound/unspecified methods retain differences without a half-step verdict. Other conversions, nested scopes, missing external data and ambiguous alignment remain explicit.
- Standard BOM projections omit custom receipt data. Extended CycloneDX 1.7/SPDX 2.3/SPDX 3.0.1 preserve it using standards-valid mechanisms.

## Commands

    deepbom lineage fp32.onnx int8.onnx --json -o lineage.json
    deepbom lineage fp32.onnx int8.onnx --fold-batchnorm --output-format cyclonedx -o model.extended.cdx.json
    deepbom audit int8.onnx --lineage-baseline fp32.onnx --output-format spdx-3.0.1 -o model.extended.spdx.json
    deepbom diff before.onnx after.onnx --change-policy policy.json --json
    deepbom audit model.onnx --input-shape data=1,3,224,224 --fp16-risk --json

Lineage returns 0/consistent, 2/mismatch or 3/incomplete. Ordinary diff remains descriptive; an explicit enforced change policy returns 2/block or 3/pending. Audit does not create an implicit release gate.

Local MCP deepbom_diff and deepbom_export_bom use the same core. The BOM tool accepts lineage_baseline, lineage_method and fold_batchnorm and returns a downloadable resource. Allowed-root checks still apply.

## Validation

    node scripts/check-weight-lineage.mjs
    node scripts/check-weight-lineage-integration.mjs
    uv run --with onnx==1.23.2 python scripts/build-public-weight-lineage-fixture.py /path/to/resnet50-v1-12.onnx .local-validation/weight-lineage-public
    node bin/deepbom.mjs lineage /path/to/resnet50-v1-12.onnx .local-validation/weight-lineage-public/resnet50-derived-int8.onnx --json -o intact.json
    node bin/deepbom.mjs lineage /path/to/resnet50-v1-12.onnx .local-validation/weight-lineage-public/resnet50-mutated-int8.onnx --json -o mutated.json

The public fixture script verifies the baseline hash and builds a synthetic per-channel INT8 derivative using NumPy nearest-even rounding. It does not execute inference or claim a publisher release. The validation receipt records source and derived hashes, counts, mutation and observed CLI durations. Timing is environment-dependent, not a performance guarantee.

Official definitions: [QuantizeLinear](https://onnx.ai/onnx/operators/onnx__QuantizeLinear.html), [DequantizeLinear](https://onnx.ai/onnx/operators/onnx__DequantizeLinear.html), [BatchNormalization](https://onnx.ai/onnx/operators/onnx__BatchNormalization.html).

## SDKs

Node: import lineage from the deepbom package and call lineage(referencePath, candidatePath). Optional lineageMethod, foldBatchNorm and lineageMapping mirror the CLI. Python: deepbom.lineage(reference_path, candidate_path), with lineage_method, fold_batchnorm and lineage_mapping. A mismatch raises DeepBomPolicyBlocked; incomplete coverage raises DeepBomIncompleteBinding. Both retain the full receipt in the exception's document field. Normal diff remains descriptive unless an explicit change policy is supplied.

The public receipt schema is https://deepbom.org/schemas/deepbom-weight-lineage-v1.schema.json. Schema validation does not authenticate the producer; recompute from the two artifacts for independent numerical verification.
