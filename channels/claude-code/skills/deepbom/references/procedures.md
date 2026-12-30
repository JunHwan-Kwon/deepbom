# Procedure selection (published engine 2.10.0)

Confirm the installed `lineage --help`. The CLI default is `nearest_even`, not
Automatic. These are hypotheses chosen from parsed storage and supplied conversion
conditions; do not infer a producing quantizer or choose by the resulting verdict.

| Recorded candidate storage / question | Procedures and preconditions |
| --- | --- |
| ONNX/TFLite INT8 or UINT8 | `nearest_even`, `nearest_even_fp32`, `symmetric_int8_range` |
| FP16 or scalar floating-point conversion | Web Automatic uses `nearest_even`. Add `nearest_even_fp32` when explicitly testing FP32 arithmetic; it is a distinct hypothesis, not a universal BF16 verifier. |
| ONNX with supplied INC v1.9 conditions | Add `inc_v1_9_symmetric_128` and/or `inc_v1_9_symmetric_254` as applicable to those conditions; do not infer INC from INT8 alone. |
| SafeTensors FP8 E4M3FN | Both files must be SafeTensors, with BF16 reference matrices. Candidate `F8_E4M3` matrices with BF16 `<weight>_scale` shaped `[rows, 1]`: test the four channel procedures below. BF16 `<weight>_scale_inv` shaped `[ceil(rows/128), ceil(cols/128)]`: `fp8_e4m3fn_block128_reciprocal`. Unsupported FP8/layouts: `unspecified`. |
| Quantized GGUF (Q/IQ/TQ/MXFP/NVFP encodings) | `gguf_scalar_reference`, `gguf_scalar_production` ONLY with a GGUF reference too. Importance-dependent encoding needs the bound matrix. Cross-format source: `unspecified`. |
| Fine-tuning / distillation question | Explicit `fine_tune` / `distillation`: numerical observations, not a conversion verdict. Never select by storage alone. |
| Unknown transformation | `unspecified`; record unassessed values. QAT or AdaRound claims require their own evidence; do not substitute nearest-even. |

Channel FP8 procedures:
- `fp8_e4m3fn_channel_fp32_divide`
- `fp8_e4m3fn_channel_bf16_divide`
- `fp8_e4m3fn_channel_fp32_reciprocal`
- `fp8_e4m3fn_channel_bf16_reciprocal`

Example INT8 set: run the same directional file pair three times, once per method
in the first row, with a distinct output filename. Report `hypothesis.method`,
`status`, and `coverage` from every `deepbom.weight_lineage.v1` receipt. Counts
`matched`/`out_of_bound` describe tensors; `compared_values` is a decimal string
of values. Keep reference gaps and unassessed scopes visible even if status is
`consistent`. Preserve numerical exceptions; NaN/Infinity are not ordinary matches.

Web planning source: https://github.com/JunHwan-Kwon/deepbom/blob/main/web/lib/comparison-procedures.js
The delivery check tests this table against representative parsed storage plans.
