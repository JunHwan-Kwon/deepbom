# Correctness and channel alignment review: 2.8.3

This review covers the shared artifact evidence pipeline, numerical lineage, standards exports, CLI/MCP/browser summaries and the repository's executable quality gates. It is a bounded regression review, not a claim that every possible model, standard field or arithmetic transformation has been verified.

| Reproduced issue | Correction and regression evidence |
| --- | --- |
| SPDX 3 document IDs changed while self-references and annotation subjects retained the old ID | Generate reference terms from the pinned official JSON-LD context and remap identity/reference fields only. Preserve literal statements and embedded evidence. `check-bom-variants.mjs` exercises authored documents, repeated declaration import and both export variants. |
| CycloneDX variants omitted a document serial | Generate distinct deterministic UUID serials for Standard and Extended documents. Keep component/file identities. The serial is recommended by CycloneDX, not a required field; the old omission was not a schema violation. |
| Tiny weight errors were lost when squared; finite relative distance could overflow prematurely | Scale the error norm independently, avoid overflowing intermediate ratios and retain explicit zero-norm/nonfinite boundaries. `check-numerical-precision.mjs` compares batch and streaming results against 750-digit Decimal calculations for 85 cases and four metrics. |
| Extreme finite FLOAT64 inputs could prevent receipt serialization | Keep the mismatch, serialize an unavailable derived value as null, and record the affected fields in `outside_binary64_range`. Never label an unrepresentable error as zero. Receipt method is 1.2.1; earlier methods remain readable. |
| Exact MAC counts above the safe integer range disappeared from summaries | Preserve the exact decimal string in the envelope and review summary. Reject conflicting numeric/decimal representations. A shared CLI/browser formatter gives explicitly supplied shapes precedence over default batch-one scenarios and labels assumptions. |
| Valid bitsandbytes analysis failed engineering-report conformance | Reconstruct the complete current quantization contract, including semantic status, tensor observations and supplied declarations. Four modified-contract cases remain rejected. Sidecars remain declarations, not authenticated publisher facts. |
| Property taxonomy listed retired structured violation codes as stable scalar output | Remove the retired name from the scalar contract, retain it in the legacy reconciliation set, and enforce disjoint stable/deprecated inventories. |
| Full quality omitted existing lineage, Search and BOM variant checks | Add 18 checks and require the deployment gate's checks to be represented in the full matrix. Keep parser isolation as the stronger full-quality equivalent. |
| Public CI regenerated historical BOMs with the current document-identity recipe | Select the known archived recipe by the recorded generator digest; new builds record a recipe ID. Keep native-field, schema, payload/hash and exact-byte checks. Reject unknown historical generators. Four archive/consumer checks now run in full quality. |
| UI checks and generated documentation drifted from current contracts | Restore 44 px mobile input controls and guide metadata, synchronize source-pinned catalogs, and wait for asynchronous download/why-drawer completion. Test the canonical findings register rather than treating raw parser signals as verdicts. |

## Numerical and public-model evidence

- Rust library: 181 tests passed.
- The independent precision suite retains 2,040 rational-moment comparisons and 510 aggregate-mean checks, with the 85-case lineage oracle added.
- Replayed the pinned official ResNet50/MobileNet QLinear/QDQ pairs. Independent NumPy/ONNX calculations matched 533 quantized tensor comparisons under the selected arithmetic contracts. Original hypotheses and incomplete coverage remain visible.
- Replayed both independently recreated X-ray conversions: each compares 429 tensors and 7,027,218 values. Independent NumPy calculations agree for QDQ and QLinear. These are the public-checkpoint reproductions documented in [the 2.8.2 review](EXTERNAL_REVIEW_2_8_2.md), not the reviewer's unavailable original files.
- X-ray negative controls retained the intended result: one altered tensor is blocked, normal input-domain clipping within one step passes with a warning, and a scale divided by 1024 is blocked.
- CycloneDX 1.7, SPDX 2.3 and SPDX 3.0.1 Standard/Extended exports are checked against the pinned schemas, reference contracts and recovered embedded evidence. A valid schema does not authenticate publisher declarations or establish clinical/task quality.

Reproduce with `scripts/check-numerical-precision.mjs`, `scripts/check-lineage-search-evidence.mjs`, `scripts/verify-public-conversion-pairs.mjs`, `scripts/check-public-lineage-numpy.py`, `scripts/reproduce-xray-lineage.py` and `scripts/check-xray-lineage-numpy.py`. Model inputs and arithmetic recipes remain hash-bound in the existing immutable evidence catalogs.

## Efficiency

Streaming comparisons avoid per-value temporary arrays, unnecessary rescaling after maxima stabilize, and duplicate chunk-local similarity passes. Constant lookup uses a scope index. The syntax checker uses at most four workers and retains deterministic error reporting.

A local microbenchmark of 2,000,000 finite pairs, seven alternating repetitions after warmup, measured a median 79.04 ms before and 59.48 ms after for `StreamingWeightSimilarity.add`. Cosine, RMSE and maximum error were unchanged; relative L2 differed by 2.17e-19. This measures the accumulation kernel on Node 24.12.0 with other checks running, not an end-to-end model-analysis speed guarantee. Independent high-precision comparisons validate the final algorithm.

## Boundaries

A numerical match is consistency with an explicit conversion hypothesis, not historical ancestry. Coordinate permutations and additional training can reduce similarity. Missing shapes, unsupported operators and missing payloads must retain an explicit incomplete/not-assessed result; they must not become fabricated numeric totals. Existing immutable receipts are preserved rather than rewritten under the new method.

## Qualification record

The [machine-readable review record](validation/alignment-2.8.3.json) lists all 323 checks. They passed across the review and corrected reruns, not one uninterrupted full-matrix invocation. The clean deployment gate separately passed 111 checks in 476.380 seconds; installed channel equivalence passed in 275.236 seconds. The first concurrent gate also passed its checks but exceeded the 480-second budget by 2.614 seconds; that observation is retained separately in the delivery ledger.

The deployed build passed a local browser replay of all X-ray values with external requests blocked. Live-origin checks were read-only HTTP and MCP initialization; no model file was selected on the live site.

The historical follow-up validated 474 Standard/Extended BOMs, 474 base BOMs and 216 payload-checkpoint BOMs without rewriting their bytes. The recovered complete analyses conserve 1,179 artifacts and 1,951,953 serialized tensor records; 158 CycloneDX documents retain their independent consumer validation receipt. All six platform jobs and the [2.8.3 installation release](https://github.com/JunHwan-Kwon/deepbom/actions/runs/48289897149) passed; npm, PyPI and crates.io read back 2.8.3.
