# Product contract for model conversion evidence

This design governs paired-file comparison, Search and BOM delivery. It distinguishes implemented behavior from the work required to ship additional numerical profiles. Research receipts alone do not establish product support.

## User outcome

A user supplies a reference and a candidate, chooses a declared conversion procedure, and receives three answers:

| Answer | Evidence | User action |
| --- | --- | --- |
| Calculation | Stored values agree, differ, or cannot be assessed under that procedure. | Inspect differing tensors or supply the actual conversion settings. |
| Numerical conditions | Clipping, residual bounds, nonfinite values and schema cautions. | Apply a separately specified acceptance policy. |
| Inspection scope | Assessed values and tensors in each direction, with exclusions and unresolved scopes. | Resolve missing inputs or retain an incomplete conclusion. |

A receipt digest identifies content. It does not authenticate the issuer. A matching procedure does not identify the historical converter or establish inference quality. Search similarity retrieves candidates; it is not an ancestry verdict.

## Implemented flow

1. Choose the two local files. Show format and size errors before running. Keep advanced mapping, declaration and control inputs optional.
2. Run comparison in a worker. Show progress, cancellation and a recoverable failure message. Lock inputs during the run.
3. Put the calculation result, numerical observations and value coverage above the tensor table. Keep detailed structural evidence collapsed. Search and paginate tensor rows without replacing the search input.
4. Offer receipt download, Extended BOM download and Search using the candidate. Validate receipt semantics and candidate digest before attaching comparison evidence to Search.
5. After cancellation, preserve a previously completed receipt. A terminated worker no longer owns the model analysis: rerun before exporting another BOM.

The browser limit is 512 MiB per file, 2 MiB per JSON sidecar, 64 MiB for an importance matrix and five minutes per worker operation. These are resource guards, not promises of completion on every device. Larger files use the CLI. ONNX dense decoding retains its per-tensor bound. SafeTensors/GGUF supported tensors use bounded comparison windows.

CLI and browser summaries share `weight-lineage-summary.js`. JSON receipts remain the source of numerical observations. Without a policy, CLI 0/2/3 means consistent/mismatch/incomplete under the selected procedure. With `--lineage-policy`, the codes mean ACCEPT/REJECT/HOLD and the JSON contains both receipt and policy result. Observed QAT or fine-tuning values are not counted as assessed conversion values.

## Supported comparison and extension boundaries

| Capability | Current product boundary | Admission requirement for the extension |
| --- | --- | --- |
| ONNX affine INT8 and INT32 bias | Three explicit arithmetic procedures; contract-aware QOperator/QDQ and supported dynamic parameter alignment. | Keep operator domain, imported opset, axis, zero-point and scale derivation in the contract. |
| ONNX graph normalization | Bounded static views and unambiguous inference Conv/BatchNorm and channel arithmetic. | Reject ambiguous shared weights, unavailable explicit axes and training semantics; do not infer tensor pairing from shape alone. |
| Published producer arithmetic | Two pinned INC 1.9 profiles and a bounded Softmax opset control rule are implemented; invalid INT32 casts remain visible. | Implement a versioned profile with precise cast semantics, pre-cast domain checks and an independent numerical oracle. |
| GGUF | Pinned portable reference/production encoders compare supported full block payloads, with optional hash-bound importance matrices. Compiler-sensitive FMA profiles remain separate. | Admit each block encoder separately, with source/build identity, intermediate rounding, tensor layout and auxiliary-input digests. Inspect actual tensor types rather than filename labels. |
| FP8 | Explicit E4M3FN channel and 128×128 block procedures compare codes and bind scales; other encodings remain unassessed. | Distinguish E4M3FN/FNUZ and E5M2 variants, scale granularity, scale storage precision, operation order, saturation and special values. |
| Core ML / ExecuTorch | Static artifact inspection is separate from paired numerical conversion support. | Do not expose these as supported lineage inputs until correspondence and value access are tested. |
| Fine-tuning, QAT, AdaRound, GPTQ/AWQ | Similarity or observations do not establish an affine conversion. | A distinct profile must define what can actually be checked; unavailable calibration or optimizer state stays explicit. |

Do not execute arbitrary producer scripts from a model repository. Translate reviewed numerical procedures into bounded, pinned kernels. Preserve upstream license notices. Compiler-sensitive procedures need an explicit numeric contract and a tested implementation, not a search for whichever build happens to match.

## Contract and policy design

Keep these owners separate:

- **Procedure registry:** immutable identifier, version and digest; supported encoding, operator and shape conditions; ordered arithmetic and transforms; required auxiliary identities. Selecting a new procedure creates a new comparison.
- **Receipt:** bound files, selected procedure, correspondence, observations and directional coverage. Preserve value counts as decimal strings and exclude control tensors explicitly.
- **Numerical assessment:** pre-cast range, expected saturation endpoint, reconstruction error and relevant scale. Reproduced overflow remains a numerical observation even when all stored codes match.
- **Policy result:** receipt digest, policy identifier/version/digest and ACCEPT/HOLD/REJECT with reasons. Keep this separate from the receipt's arithmetic status.

The production policy extension must validate semantics and applicability first. Unsupported or malformed evidence cannot authorize ACCEPT. For valid applicable evidence, a confirmed policy contradiction takes precedence over insufficient coverage. Missing evidence produces HOLD. ACCEPT requires a nonempty comparison and every policy requirement satisfied. A caller cannot turn missing fields into defaults that pass.

For INT32 bias, keep three facts distinct: the unbounded rounded integer is outside the dtype; the stored code agrees or disagrees with an explicit saturating conversion; and clipping error is or is not within a specified policy bound. Never present all out-of-range values as the same defect.

Namespaced Extended BOM data carries the complete receipt. Standard exports intentionally omit custom evidence. Preserve official-schema validity, artifact binding, numeric strings and receipt bytes through supported carriers. Authentication and independent recomputation are separate operations.

## Product verification on cached artifacts

The final local validation uses cached public artifacts and retains artifact and
receipt digests. Counts below refer to the evaluated candidate scope, not release
approval or whole-graph equivalence.

| Case and explicit procedure | Final product result | Remaining condition |
| --- | --- | --- |
| MiniLM / dynamic ONNX | 319/319 candidate records; 22,566,105 values assessed | Keep control tensors and reference coverage separate. |
| MobileNetV2 INT8 / QDQ | 108/108 candidate records each | 70 reference-side Clip constants remain. |
| DenseNet / INC 1.9 symmetric-128 | 553/553 candidate records; 8,108,712 values | Numerical policies accept the scoped receipt. |
| EfficientNet-Lite4 / INC 1.9 symmetric-254 | 186 matched records; 120 unused candidate constants remain explicit | 189 pre-cast INT32 exceedances, including seven saturation contradictions; numerical policies reject. |
| ShuffleNet / INC 1.9 symmetric-254 | 146/146 records; 2,270,658 values | 16 pre-cast exceedances; no-clipping rejects and saturation review holds. |
| SqueezeNet QDQ / opset-aware correspondence | 53/53 candidate records; 1,235,500 values | Candidate-parameter policy accepts; reference gaps remain. |
| Qwen2.5 GGUF Q8_0, Q4_0, Q4_K_M | Each comparison matches all 291 records and 630,167,424 values | Byte agreement does not establish a numerical acceptance bound. |
| SmolLM2 GGUF Q8_0 | 272/272 records; 134,515,008 values; packaged engine agrees | GGUF numerical policy remains HOLD. |
| Qwen2.5 GGUF IQ2_M / portable production encoder | 124 matches and 166 differences among 290 records | The selected no-contraction profile does not reproduce this publisher artifact. |
| Qwen3-0.6B FP8 / BF16 division | All 311 scoped records; 751,632,384 values including preserved floating-point tensors | Codes and scales match; 306,238 clipping observations keep acceptance separate. |
| FP8 block128 / reciprocal scale derivation | All codes and scales in three matrices; 146,800,640 values | Only these matrices were inspected; no whole-model conclusion. |

The reciprocal FP8 channel procedure yields 6,212,584 code differences on the
same artifact. This count matches an independent numerical replay. The portable
GGUF WASM and a native build also agree on all 30 tested entrypoint vectors
covering 19 tensor encodings. Real-model runs and boundary fixtures serve
different purposes; neither makes unsupported publisher procedures valid.

## Release gates

| Gate | Required evidence |
| --- | --- |
| Arithmetic | Exact boundary, saturation, nonfinite, large-count, INT64/UINT64, scale/axis/domain and graph-transform regressions. Compare pinned real artifacts; retain every gap and procedure. |
| Receipt semantics | Missing identity or observations, altered counts, impossible conclusions and ambiguous mappings are rejected, including a recomputed digest. Existing receipts remain readable. |
| Channel parity | CLI, SDK, MCP and browser use the same computation. Three Extended BOM carriers retain the same receipt. |
| Interaction | Keyboard focus, filtering, cancellation, invalid input recovery, popup recovery, selected graph node visibility and reading-position restoration. |
| Presentation | List/detail score identity, no upload of local files or names, 390 px layout, dark mode, legible status text and bounded tables. |
| Distribution | Import closure, public-source allowlist, service-worker assets, build identity, immutable compatibility catalog, schema checks and documented boundaries. |
| New numerical profiles | Pinned real-model tests plus independent expected values; mutated operands; unsupported-case behavior; measured time and peak memory. Freeze before testing an additional family. |
| Policy extension | Python/JavaScript or equivalent separate implementations agree on admission, precedence and boundary cases; preserve decisions after BOM transport. Research tests must be moved into maintained product checks before enabling release gates. |

The current browser review uses local Chromium and viewport emulation. Physical mobile devices, Firefox/WebKit, assistive-technology sessions, hosted authentication/billing, production load and cross-platform packaged engines need their own release evidence. Do not infer these from a passing local browser test.

## Rollout

The review build contains the supported ONNX, GGUF and FP8 profiles and the shared policy evaluator. Publish them through a versioned release after channel checks pass. Keep compiler-sensitive GGUF variants and unsupported FP8 encodings outside advertised support. Each profile has an explicit capability entry; rollback uses the previous versioned distribution.

For service observability, retain aggregate operation outcomes, duration buckets, selected public capability and cancellation/error codes. Do not collect model bytes, private filenames, file hashes, tensor names or free-text search queries. Measure completion and recovery rates per capability before making speed or reliability claims. Structural Search needs a separate labelled top-k retrieval evaluation; UI consistency alone does not establish retrieval quality.

Remote MCP opens a dedicated local comparison panel; it cannot read chat attachments automatically. Models stay in the browser. The user explicitly shares a bounded summary, while full receipts and Extended BOMs are downloaded locally. The self-contained panel and worker use an exact static-asset CORS allowlist.
