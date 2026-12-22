// Output units come from the bound tensor contract, never a guessed task label.
export function outputRealValues(values, tensor, shape) {
  const dtype = String(tensor?.dtype || '').toUpperCase();
  if (dtype === 'FLOAT32') return { values, unit: 'output value', quantization: null };
  if (!['INT8', 'UINT8', 'INT32'].includes(dtype)) return null;
  const scales = tensor.scale_sample, zeros = tensor.zero_point_sample;
  if (!scales?.length || !zeros?.length || (tensor.quant_scales ?? tensor.scale_count ?? scales.length) !== scales.length
    || (tensor.quant_zero_points ?? zeros.length) !== zeros.length
    || !scales.every(s => Number.isFinite(s) && s > 0) || !zeros.every(Number.isInteger)) return null;
  const limits = dtype === 'UINT8' ? [0,255] : dtype === 'INT8' ? [-128,127] : [-2147483648,2147483647];
  if (zeros.some(z => z < limits[0] || z > limits[1])) return null;
  const axis = tensor.quantized_dimension;
  if (scales.length > 1 && (!Number.isInteger(axis) || axis < 0 || axis >= shape.length || shape[axis] !== scales.length)) return null;
  if (zeros.length !== 1 && zeros.length !== scales.length) return null;
  const stride = scales.length > 1 ? shape.slice(axis + 1).reduce((a,b) => a*b,1) : 1;
  const real = Float64Array.from(values, (v,i) => {
    const c = scales.length === 1 ? 0 : Math.floor(i / stride) % scales.length;
    return (v - zeros[zeros.length === 1 ? 0 : c]) * scales[c];
  });
  if (!real.every(Number.isFinite)) return null;
  return { values: real, unit: 'dequantized output value', quantization: { scales: [...scales], zero_points: [...zeros], axis: scales.length > 1 ? axis : null } };
}
export function outputTop1(before, after, shape) {
  // One score vector, not a flattened image, batch, or token sequence.
  if (!(shape.length === 1 || shape.length === 2 && shape[0] === 1) || shape.at(-1) < 2) return null;
  const rank = values => { let index = 0, ties = 1; for (let i=1;i<values.length;i++) {
    if (values[i] > values[index]) { index=i; ties=1; } else if (values[i] === values[index]) ties++;
  } return {index, ties}; };
  const left=rank(before), right=rank(after);
  return { baseline: left, changed_input: right, changed: left.ties===1 && right.ties===1 ? left.index!==right.index : null,
    basis: 'Single output score vector; class labels and task accuracy are not inferred.' };
}
export function driftOutputText(output) {
  const raw = `RMS ${output.rms.toPrecision(4)} ${output.unit}`;
  return output.real && output.unit === 'stored output code' ? `${raw} ≈ ${output.real.rms.toPrecision(4)} ${output.real.unit}` : raw;
}
export function top1Text(top) {
  if (!top) return '';
  return `Top-1 output index: ${top.baseline.index} → ${top.changed_input.index} · ${top.changed===null ? 'tied maximum; no unique Top-1' : top.changed ? 'changed' : 'unchanged'}.`;
}
