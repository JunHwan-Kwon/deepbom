// Preserve the FLOAT boundary contract. These are downstream quantizers, not
// quantization metadata attached to the model's float input tensor.
const VALUE_PRESERVING = new Set(['Identity', 'Reshape', 'Transpose', 'Flatten', 'Squeeze', 'Unsqueeze']);

export function createOnnxInputDomainReader(analysis) {
  if (analysis.format !== 'onnx') return () => null;
  const consumers = new Map();
  for (const op of analysis.ops || []) {
    const name = op.input_names?.[0];
    if (!consumers.has(name)) consumers.set(name, []);
    consumers.get(name).push(op);
  }
  const bindings = new Map();
  for (const binding of analysis.onnx_quantization_binding?.bindings || []) {
    if (binding.op_name === 'QuantizeLinear' && binding.role === 'quantized_output') bindings.set(binding.op_index, binding);
  }
  return input => {
  if (!/^(?:FLOAT|BFLOAT)/.test(input?.dtype || '')) return null;
  const queue = [{ name: input.name, path: [] }], seen = new Set(), quantizers = [];
  for (let cursor = 0; cursor < queue.length; cursor++) {
    const { name, path } = queue[cursor];
    if (seen.has(name)) continue;
    seen.add(name);
    for (const op of consumers.get(name) || []) {
      if (!op.standard_domain) continue;
      const next = [...path, op.index];
      if (op.name === 'QuantizeLinear') {
        const binding = bindings.get(op.index);
        const attribute = op.onnx_attributes?.find(a => a.name === 'precision');
        const precision = attribute ? attribute.int_value : 0;
        quantizers.push({
          op_index: op.index, op_name: op.name, tensor_name: binding?.tensor_name || op.output_names?.[0] || '',
          source_input_name: input.name, value_preserving_path: next,
          division_dtype: precision !== 0 ? (precision === 1 ? 'FLOAT32' : 'UNSUPPORTED')
            : binding?.scale_tensor_dtype || 'UNKNOWN',
          dtype: binding?.tensor_dtype || 'UNKNOWN', binding_status: binding?.status || 'not_assessed',
          quantization: {
            status: binding?.status === 'pass' ? 'complete' : 'invalid_or_incomplete',
            scales: binding?.scale_values || [], zero_points: binding?.zero_point_values || [],
            scale_count: binding?.scale_count ?? null, zero_point_count: binding?.zero_point_count ?? null,
            axis: binding?.axis ?? null, parameterization: binding?.parameterization || null,
            block_size: binding?.block_size ?? null,
          },
          evidence_pointer: `/onnx_quantization_binding/bindings/${analysis.onnx_quantization_binding?.bindings?.indexOf(binding) ?? -1}`,
        });
      } else if (VALUE_PRESERVING.has(op.name)) {
        if (next.length >= 256) {
          quantizers.push({ op_index: op.index, tensor_name: name, value_preserving_path: next, dtype: 'UNKNOWN',
            quantization: { status: 'not_assessed_path_limit', scales: [], zero_points: [] }, evidence_pointer: `/ops/${op.index}` });
          continue;
        }
        for (const output of op.output_names || []) queue.push({ name: output, path: next });
      }
      // Do not propagate a raw input range through Conv, Add, Cast, Clip, or
      // other value-changing operations. Their outputs need a separate domain.
    }
  }
  return quantizers.length ? quantizers : null;
  };
}
