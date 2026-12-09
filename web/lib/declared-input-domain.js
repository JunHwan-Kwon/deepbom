// A caller declaration, not a range inferred from model weights or task data.
export function normalizeInputDomain(value, direction, errors) {
  if (value === undefined) return null;
  if (!value || typeof value !== 'object' || Array.isArray(value)
    || direction !== 'input' || value.stage !== 'post_preprocessing'
    || typeof value.unit !== 'string' || !value.unit.trim()
    || !Number.isFinite(value.minimum) || !Number.isFinite(value.maximum)
    || value.minimum > value.maximum
    || (value.allowed_clipping !== undefined && (!Number.isFinite(value.allowed_clipping) || value.allowed_clipping < 0))) {
    errors.push('input_domain requires input direction, post_preprocessing stage, unit, finite minimum <= maximum and nonnegative allowed_clipping.');
    return null;
  }
  return { stage: value.stage, unit: value.unit.trim(), minimum: value.minimum,
    maximum: value.maximum, allowed_clipping: value.allowed_clipping ?? 0 };
}

export function compareInputDomain(parameter, declaration) {
  if (!declaration) return null;
  const quant = parameter.quantization || {};
  const bits = /^(U?)INT(4|8|16|32)$/.exec(parameter.dtype || '');
  const scales = quant.scales || [], zeroPoints = quant.zero_points || [];
  const base = { parameter_id: parameter.parameter_id, declaration, evidence_class: 'DERIVED_FROM_ARTIFACT_AND_DECLARATION',
    boundary: 'Checks numeric input coverage after caller-declared preprocessing; does not verify the declaration, calibration data, task accuracy or runtime clipping.' };
  if (!bits || quant.status !== 'complete' || !scales.length || scales.length !== zeroPoints.length
    || scales.some(s=>!Number.isFinite(s)||s<=0)) {
    return { ...base, status: 'not_assessable', reason: 'Complete integer affine input quantization is required.' };
  }
  const width=Number(bits[2]), minimumCode=bits[1] ? 0 : -(2 ** (width-1));
  const maximumCode=bits[1] ? 2**width-1 : 2**(width-1)-1;
  // A common declared range must fit every channel, not their union.
  let minimum=-Infinity, maximum=Infinity;
  for (let i=0; i<scales.length; i++) {
    const lo=scales[i]*(minimumCode-zeroPoints[i]), hi=scales[i]*(maximumCode-zeroPoints[i]);
    if (!Number.isFinite(lo) || !Number.isFinite(hi)) return { ...base, status: 'not_assessable', reason: 'Representable bounds exceed finite numeric precision.' };
    minimum=Math.max(minimum,lo); maximum=Math.min(maximum,hi);
  }
  const representable={minimum,maximum,channel_count:scales.length};
  const tolerance=declaration.allowed_clipping;
  const mismatch=declaration.minimum < minimum-tolerance || declaration.maximum > maximum+tolerance;
  return { ...base, status: mismatch ? 'mismatch' : 'match', representable,
    maximum_clipping: Math.max(0,minimum-declaration.minimum,declaration.maximum-maximum) };
}
