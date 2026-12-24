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
const rank=t=>t.ties===1?`index ${t.index}`:`${t.ties} tied maxima; no unique Top-1`;
export function top1Text(top) {
  if (!top) return '';
  return `Top-1 output: ${rank(top.baseline)} → ${rank(top.changed_input)}${top.changed===null?'':top.changed?' · changed':' · unchanged'}.`;
}
export function pairedDriftContext(record) {
  const top=record.baseline_top1, a=top?.baseline,b=top?.changed_input;
  const lines=[top?`Baseline outputs: ${top.changed===null?'Top-1 cannot be compared':top.changed?'Top-1 already differs':'same Top-1 index'}. Reference ${rank(a)}; deployment ${rank(b)}.`:'Baseline output is not a single score vector; Top-1 is not assessed.'];
  if(record.input_probe_status==='unchanged_quantized_input')lines.unshift('Input change does not reach at least one recorded quantizer: predicted stored codes are unchanged. The drift ratio is not interpreted.');
  const baseline=record.reference.inputs[0].baseline;
  lines.push(baseline?.mode==='seeded'?`Probe: seeded noise ${baseline.seed}, requested range [${baseline.requested_real_range.join(', ')}] before boundary rounding/clipping. ${baseline.range_basis==='input_quantizer_range_intersection'?'Range from recorded input quantizers; preprocessing bounds are unverified.':'Generic synthetic range; no model input range established.'}`:'Probe: zero baseline (a special-case input).');
  if(baseline?.boundary_adjusted_coordinates)lines.push(`${baseline.boundary_adjusted_coordinates} baseline coordinates moved to an interval boundary to fit the requested step.`);
  for(const role of ['reference','deployment']) {
    const input=record[role].inputs[0],label=role==='reference'?'Reference':'Deployment';
    lines.push(`${label}: requested step ${input.requested_step?.toPrecision(4)??'unknown'} real-input units. ${input.baseline?.clipped_coordinates||input.clipped_coordinates?`${input.baseline?.clipped_coordinates||0} baseline values / ${input.clipped_coordinates} changes clipped. `:''}${input.quantization_steps?.length?input.quantization_steps.map(q=>q.scale===null?`${q.location}: scalar scale unavailable`: `${q.location}: scale ${q.scale.toPrecision(5)}, zero point ${q.zero_point}; change / scale ${q.step_to_scale.toPrecision(4)} code steps; ${q.changed_code_coordinates??'unassessed'} coordinates predicted to change code`).join('; '):'No input-adjacent quantization scale recorded.'}`);
  }
  return lines;
}

export function pairedDriftRatioText(record) {
  return Number.isFinite(record.drift_ratio)?record.drift_ratio.toPrecision(4)+'×':record.drift_ratio_status==='zero_reference_drift'?'undefined (zero reference drift)':record.drift_ratio_status==='unchanged_quantized_input'?'not interpreted (unchanged input codes)':'not assessable';
}
