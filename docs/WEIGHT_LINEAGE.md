# Weight lineage consistency

Compare supported stored parameters under explicit numerical hypotheses. Read the [guide](https://deepbom.org/guides/weight-lineage/) or open [Search](https://deepbom.org/search/#lineage).

The receipt checks complete paired numeric values under a conversion hypothesis. It does not prove historical derivation, authenticate a publisher, establish executable graph equivalence or measure accuracy. Receipt hashes are integrity metadata, not signatures.

- Inputs: ONNX embedded dense initializers, TFLite constant buffers, SafeTensors and supported GGUF values.
- Alignment: unique exact names, explicit quantized naming convention, unique operator-name/parameter-port pairs, or explicit one-to-one mappings. TFLite method 1.6.0 also binds constants through unique input-anchored operator paths, equal concrete shapes and corresponding ports. All uses of a shared constant must agree. Reordered nodes are supported; duplicate branches, changed geometry and ambiguous consumers remain unpaired. The ordered graph preview includes activations and is not itself a numerical mapping. No shape-only pairing.
- Affine comparison: floating reference to INT8/UINT8/INT16/UINT16/INT32, per-tensor or per-axis. Exact binary-rational half-step and ties-to-even boundary decisions.
- Same dtype: exact decoded value equality. Changed quantized-baseline contracts remain unassessed.
- Optional fold: unambiguous inference Conv→BatchNormalization with recorded FP32 arithmetic and contributing parameters.
- Coverage: every candidate initializer, unmatched references, excluded affine parameters and other tensor scopes. No sampling. ONNX/folding uses a 100-million-value per-tensor decode limit; large SafeTensors/GGUF tensors use bounded windows.
- Limits: QAT/AdaRound/unspecified methods retain differences without a half-step verdict. Other conversions, nested scopes, missing external data and ambiguous alignment remain explicit.
- Standard BOM projections omit custom receipt data. Extended CycloneDX 1.7/SPDX 2.3/SPDX 3.0.1 preserve it using standards-valid mechanisms.

Browser preparation reports each file-reading stage and checks structure overlap, recorded interfaces and possible reversed file roles. Its diagnostic skeleton restores constant-input markers after removing storage adapters, so a dequantized weight is not counted as a second dynamic input. This preparation diagnostic does not change the catalog retrieval metric. Warnings pause automatic execution; a user can review them and continue. UINT8-only storage does not select the signed symmetric INT8 range procedure automatically.

## Commands

    deepbom lineage fp32.onnx int8.onnx --json -o lineage.json
    deepbom lineage fp32.onnx int8.onnx --fold-batchnorm --output-format cyclonedx -o model.extended.cdx.json
    deepbom audit int8.onnx --lineage-baseline fp32.onnx --output-format spdx-3.0.1 -o model.extended.spdx.json
    deepbom diff before.onnx after.onnx --change-policy policy.json --json
    deepbom audit model.onnx --input-shape data=1,3,224,224 --fp16-risk --json

Lineage returns 0/consistent, 2/mismatch or 3/incomplete. Ordinary diff remains descriptive; an explicit enforced change policy returns 2/block or 3/pending. Audit does not create an implicit release gate.

Read a result on three separate axes:

| Axis | Meaning |
| --- | --- |
| Calculation | Agreement with the selected arithmetic procedure, with differing tensors retained. |
| Numerical conditions | Clipping, half-step residuals, nonfinite values and schema cautions. A matching code can still need numerical review. |
| Inspection scope | Assessed candidate values over candidate-record values, plus unmatched references, excluded controls and other scopes. Values read for an observational method are not counted as assessed. |

CLI summaries and Search use the same projection of the receipt. Exit 0 describes conversion consistency under that procedure; it is not release approval. For example, `nearest_even_fp32` can reproduce a clipped code while reporting a clipping exception. The receipt retains that observation for a separately specified acceptance policy. Changing procedures creates a different comparison; no procedure is selected automatically to obtain a match.

Search preserves a completed receipt when an export is cancelled. Because cancellation discards the worker's retained model analysis, rerun the comparison before exporting another BOM. Receipts and Extended BOMs retain the same evidence; Standard BOMs intentionally omit the custom receipt.


Local MCP deepbom_lineage, ONNX deepbom_diff and deepbom_export_bom use the same core. The BOM tool accepts lineage_baseline, lineage_method and fold_batchnorm and returns a downloadable resource. Allowed-root checks still apply.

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

## Version 2.8.0: graph, full-value similarity and pinned declarations

Method `1.1.0` retains all earlier fields and adds `structural_comparison`, `weight_regions`, optional `declaration`, and per-tensor `numerical_similarity`, `decoding`, `floating_conversion`, `streaming` and `permutation_observations` where applicable. Earlier method receipts remain readable and immutable.

The public `lineage` command now accepts ONNX, TFLite, SafeTensors and GGUF. Exact names, explicit mappings or unique operator/port neighborhoods can align supported parameters; shape/layout changes are not guessed. SafeTensors/GGUF tensors larger than one decoding window are compared in bounded windows, including the final values. A single browser file is limited to 512 MiB. ONNX dense initializer decoding and explicit Conv-BN folds retain their per-tensor limits; unavailable external data and nested scopes remain outside the conclusion.

`nearest_even` supports FP32/FP64 to IEEE binary16 and bfloat16 with subnormals and signed zero preserved. It rounds the exact binary64 value directly, avoiding an intermediate FP32 double rounding. Nonfinite operands are counted and not promoted to finite-weight consistency. Existing FP16 range-risk reports remain separate from task accuracy.

`fine_tune` and `distillation` are observational hypotheses. They retain complete paired distances without treating changed values as false ancestry. Same-dtype exact-value comparisons and affine quantization remain separate numerical contracts. For GGUF, full supported block decoding produces distances; an unsupported conversion bound has an explicit reason and does not pass merely because the files share shapes.

Cosine is null for zero-norm vectors or nonfinite pairs. Relative L2 is null when the reference norm is zero. Large and small magnitudes are scaled before accumulation. Per-region labels are equal values, changed values, partial assessment and not assessed, never inferred frozen/retrained layers. Exact bounded axis-permutation observations do not prove that all graph consumers were correspondingly permuted.

### Declaration input

Create `declaration.json` with this contract. Replace example identities and calculate SHA-256 from the exact source text and artifact bytes. `raw_text` must be the retained JSON response or statement, not a paraphrase.

```json
{
  "schema": "deepbom.lineage_declaration.v1",
  "relation": "quantized",
  "parent": {"repository": "publisher/base", "revision": "<exact commit>", "path": "model.onnx", "artifact_sha256": "<64 hex>"},
  "child": {"repository": "publisher/quantized", "revision": "<exact commit>", "path": "model.int8.onnx", "artifact_sha256": "<64 hex>"},
  "source": {"url": "https://huggingface.co/api/models/publisher/quantized", "sha256": "<source-text SHA-256>", "raw_text": "<retained JSON containing base_model>"}
}
```

The retained `base_model` must name the parent. If the source includes a relation or child revision/repository, those must agree too. Both compared artifact hashes must match the declaration. A repository-level parent declaration does not itself identify a parent revision: the receipt labels a caller-selected exact revision explicitly. Source hashes establish integrity, not authorship.

```sh
deepbom lineage reference.onnx candidate.onnx --lineage-declaration declaration.json --json -o receipt.json
```

Optional tensor mapping remains an array of unique `{ "baseline": "name", "candidate": "name" }` pairs. It supplies correspondence, not an assertion that the values match.

Local MCP `deepbom_lineage` accepts `baseline`, `candidate`, `lineage_method`, `lineage_mapping`, `lineage_declaration` and `fold_batchnorm`. Every path is restricted to configured allowed roots. Exit 3 retains incomplete/observational evidence; exit 2 retains a numerical mismatch receipt. Node `lineageDeclaration` and Python `lineage_declaration` accept the same local sidecar path.

## Arithmetic contracts and public comparisons

The default `nearest_even` requires both the exact binary-rational half-step bound and nearest-even code conformance. `nearest_even_fp32` is an explicitly different contract: round the quotient to binary32, then round to the nearest even integer code and apply the stated clipping range. Exact half-step exceedances are still reported, but do not determine that second contract. No tolerance is fitted to the candidate. A match under one contract can fail the other; converter-internal precision is not necessarily preserved in the final artifact.

QLinearConv INT32 bias uses the input-scale × weight-scale contract. Its derivation is retained. Unique Gemm `transB=1`, `alpha=1` parameters can be transposed for MatMul comparison, and Constant tensor attributes can be compared with materialized initializers. The receipt distinguishes kernel weights, bias and other initializers. Unmatched graph constants remain visible.

Public ONNX Model Zoo ResNet50 and MobileNetV2 pairs have separate strict and FP32 receipts linked from Search. All 107 kernel tensors are paired, with every value inspected; some exact arithmetic contracts have residual code differences. These are observations about a stated converter hypothesis, not accusations of an incorrect model or false publisher declaration. Replay the pinned files with:

```sh
node scripts/verify-public-conversion-pairs.mjs --cache-dir /path/to/pinned-files --output-dir /path/to/new-receipts
python scripts/check-public-lineage-numpy.py --cache-dir /path/to/pinned-files --index /path/to/new-receipts/index.json
```

The independent checker requires NumPy and ONNX; it parses files without running the models. Input locations and hashes are in `config/model-search-pairs.v1.json`.

## Labelled control receipts

`--lineage-controls controls.json` (SDK `lineageControls`, Python/MCP `lineage_controls`) accepts up to 16 controls. Each receipt must bind the same reference artifact and arithmetic hypothesis. Per-tensor ranks require identical shapes, dtypes, transformation and numeric contracts. Duplicated artifacts and the query candidate itself are rejected.

```json
{"schema":"deepbom.lineage_controls.v1","controls":[{"known_unrelated":true,"label_source":"Describe the independent reference label here","receipt":{"schema":"deepbom.weight_lineage.v1","...":"complete receipt from the control comparison"}}]}
```

Replace the schematic receipt with a complete validated receipt. Control receipts and labels are imported assertions; they are not re-executed or authenticated. The output is a descriptive empirical rank, never an ancestry probability or p-value. The browser exposes the same optional input alongside declaration and tensor mapping files.


### Range scale before serialization

`--lineage-method symmetric_int8_range` tests a separate, explicit recipe for ONNX weight parameters: symmetric INT8, zero point 0, each reference channel's maximum absolute value divided by 127 in binary64 (all-zero channels use 1), followed by nearest-even integer rounding. Every reconstructed scale must round **exactly** to the serialized FP32 scale. It never fits a scale to the candidate codes. Non-weight affine parameters use the explicit FP32 quotient contract; QLinearConv INT32 bias uses the FP32 product of the serialized input and weight scales. BatchNorm intermediates use the same FP32 fold as `nearest_even_fp32`.

This hypothesis is motivated by [Intel Neural Compressor's range computation](https://github.com/intel/neural-compressor/blob/v1.14.2/neural_compressor/adaptor/ox_utils/util.py); matching it does not identify the converter or its version. It is not applicable to asymmetric or reduced-range weights. The original strict and FP32 quotient contracts remain available. When a selected contract fails, receipts retain full-tensor evaluations of the alternative recipes. They do not choose different arithmetic for individual values or widen the half-step threshold.

A numerically unambiguous scalar/one-element scale and zero-point shape discrepancy can be compared, with a retained schema failure caution. Invalid scales, nonzero INT32 DequantizeLinear zero points, conflicting consumers and incomplete values remain unassessed. The optional DequantizeLinear zero point defaults to zero for every scale channel.

Input-domain comparisons use the caller's explicit `allowed_clipping` when present, including a strict zero limit. If omitted, endpoint differences no larger than one quantization step are `resolution_warning` warnings; larger losses block. Reported clipping is distance beyond reconstruction centers, not measured clipping frequency or task accuracy. The declared range must describe values after preprocessing.


### Different weight and bias arithmetic

`--lineage-method nearest_even_fp32 --lineage-bias-method nearest_even` declares FP32 weight quotients and exact bias quotients. This covers the independently reproduced ONNX Runtime X-ray conversion, which uses FP32 weight division but different bias division. The bias override changes quotient rounding only; the main method still fixes derived scale multiplication and BatchNorm folding. All bias tensors follow the same declared rule. It is rejected for QAT, AdaRound and other non-conversion hypotheses. The selection is retained as `hypothesis.bias_method` in the receipt and is available in Search, local MCP and Python as `lineage_bias_method`, and Node as `lineageBiasMethod`. The range-scale method is selected with `lineage_method="symmetric_int8_range"` in Python or `lineageMethod: "symmetric_int8_range"` in Node.

BN bias parameters are counted as bias, separately from normalization scale and running statistics. ONNX Runtime `com.microsoft.QGemm` opset 1 supports rank-two per-column weight bindings and INT32 bias when `alpha=1`; unsupported opsets or multipliers remain unassessed.


To recreate the independent public X-ray fixture, install the versions recorded in its reproduction receipt, then run `python scripts/reproduce-xray-lineage.py --work-dir NEW_DIRECTORY`. It verifies the original public weight digest before loading a restricted list of known architecture classes. Export and synthetic calibration execute the model; they are fixture preparation, not an accuracy or clinical evaluation. The generated files are not claimed to be identical to a separately supplied external review artifact.


## Conversion profiles and release policies

The next source release shares these profiles across Search, CLI, Node/Python
APIs, local MCP and the remote `deepbom_open_lineage` panel. Remote panels require
explicit local file selection; opening a panel does not complete a comparison.

| Profile | Inputs and checked scope |
| --- | --- |
| `inc_v1_9_symmetric_128`, `inc_v1_9_symmetric_254` | Paired ONNX, source-matched INT8 arithmetic and explicit INT32 casts. Pre-cast range exceedances and saturation contradictions remain separate observations. |
| `gguf_scalar_reference` | Paired GGUF, pinned scalar reference encoders for legacy, K-quant and IQ4_NL. Full block bytes, including scales, are compared. |
| `gguf_scalar_production` | Paired GGUF, pinned production entrypoints; optional legacy llama.cpp importance matrix bound by SHA-256. Supported I-quant entrypoints require their numerical inputs. |
| `fp8_e4m3fn_channel_*` | BF16 reference and E4M3FN candidate, BF16 channel scales. Explicit FP32/BF16 division or reciprocal-multiplication order. Serialized scale selection is not inferred. |
| `fp8_e4m3fn_block128_reciprocal` | BF16 reference, E4M3FN codes and BF16 128×128 block scales. Recomputes the unrounded scale from block maxima using a binary32 reciprocal constant. |

GGUF profiles disable floating-point contraction. They do not claim to reproduce
all compiler-sensitive publisher builds. FP8 profiles do not cover FNUZ, E5M2,
GPTQ/AWQ or optimized calibration recipes. A missing or incompatible input yields
an explicit unassessed record, not a successful conversion.

```sh
deepbom lineage reference.onnx candidate.onnx --fold-batchnorm   --lineage-method inc_v1_9_symmetric_254 --lineage-policy saturation_review
deepbom lineage reference.gguf candidate.gguf   --lineage-method gguf_scalar_production --lineage-importance importance.imatrix
deepbom lineage reference.safetensors candidate.safetensors   --lineage-method fp8_e4m3fn_channel_bf16_divide
```

`--lineage-policy` is optional. Without it, 0/2/3 describes arithmetic consistency,
contradiction or incomplete coverage. With it, 0/2/3 means ACCEPT/REJECT/HOLD under
the named policy. JSON becomes `deepbom.lineage_assessment.v1`, containing the
unchanged receipt and a separately hashed policy result. Extended BOMs retain both;
standard BOMs omit the extension.

- `candidate_parameters`: complete nonempty candidate comparison; numerical exceptions require review.
- `no_clipping`: additionally rejects observed clipping.
- `saturation_review`: rejects a stored code inconsistent with saturation; other clipping remains HOLD until an acceptance bound is supplied.
- `full_reference`: also requires complete reference coverage.

Receipt validation precedes policy evaluation. Confirmed contradictions take
precedence over missing evidence. Current GGUF policy evaluation returns HOLD
where an encoding-specific numerical acceptance bound has not been evaluated;
a byte match alone does not establish that bound. These policies do not establish
behavioral safety or historical ancestry.

In Node use `lineagePolicy` and `lineageImportance`; Python uses `lineage_policy`
and `lineage_importance`. Local MCP uses the same snake-case names and restricts
sidecars to configured allowed roots. Model files are never sent to the remote
DEEPBOM service. The browser shows hashing and comparison progress, cancellation,
and explicit receipt/BOM downloads; chat sharing requires a separate click.

For ChatGPT or Claude remote MCP, use `deepbom_open_lineage` to open the panel, then select both files. Opening the tool alone does not run a comparison or read chat attachments. The browser limit is 512 MiB per file; local MCP and CLI support larger artifacts.
