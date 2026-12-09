// QLinearMatMul 10/21: https://onnx.ai/onnx/operators/onnx__QLinearMatMul.html
// Batch dimensions are part of the quantizer shape; they cannot be collapsed
// into a single generic per-axis vector.
export function assessMatMulQuantShape(shape, scaleShape, count, mode) {
  if (!count) return { status: "not_assessed_missing_scale", reason: "scale_parameter_not_decoded" };
  if (count === 1 && scaleShape.length <= 1) return { status: "pass", reason: "scalar_scale" };
  if (shape.length < 2 || shape.some((n) => !Number.isInteger(n) || n <= 0)) {
    return { status: "not_assessed_unknown_tensor_shape", reason: "matrix_shape_is_not_fully_known" };
  }
  const axis = shape.length - (mode === "matrix_row" ? 2 : 1);
  const expected = shape.length === 2 ? [shape[axis]]
    : shape.map((n, i) => i === shape.length - (mode === "matrix_row" ? 1 : 2) ? 1 : n);
  const matches = expected.length === scaleShape.length && expected.every((n, i) => n === scaleShape[i]);
  return matches ? { status: "pass", reason: `scale_shape_matches_${mode}` }
    : { status: "fail", reason: `scale_shape_does_not_match_${mode}_dimensions` };
}

export function isSingletonQuantShapeMismatch(binding) {
  return binding.status === "fail" && ["QuantizeLinear", "DequantizeLinear"].includes(binding.op_name)
    && binding.reasons?.length === 1 && binding.reasons[0] === "scale_zero_point_shape_mismatch"
    && binding.scale_count === 1 && binding.zero_point_count === 1
    && binding.scale_tensor_shape?.length <= 1 && binding.zero_point_tensor_shape?.length <= 1;
}
