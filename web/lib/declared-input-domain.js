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
    maximum: value.maximum, ...(value.allowed_clipping !== undefined ? {allowed_clipping: value.allowed_clipping} : {}) };
}

export function compareInputDomain(parameter, declaration) {
  if (!declaration) return null;
  const boundaries = parameter.input_domain_quantizers;
  if (Array.isArray(boundaries) && boundaries.length) {
    const checks = boundaries.map((boundary) => ({
      ...compareInputDomain({ ...boundary, parameter_id: parameter.parameter_id }, declaration),
      op_index: boundary.op_index, tensor_name: boundary.tensor_name,
      value_preserving_path: boundary.value_preserving_path, evidence_pointer: boundary.evidence_pointer,
    }));
    return {
      parameter_id: parameter.parameter_id, declaration,
      evidence_class: 'DERIVED_FROM_ARTIFACT_AND_DECLARATION',
      status: checks.some(row => row.status === 'mismatch') ? 'mismatch'
        : checks.some(row => row.status === 'not_assessable') ? 'not_assessable'
          : checks.some(row => row.status === 'resolution_warning') ? 'resolution_warning' : 'match',
      quantizer_checks: checks,
      maximum_clipping: checks.every(row => row.maximum_clipping != null)
        ? checks.reduce((m,row)=>Math.max(m,row.maximum_clipping),0) : null,
      boundary: 'Checks each first QuantizeLinear reachable through value-preserving input operations. Value-changing preprocessing and later activation ranges require separate declarations; task accuracy and runtime execution are not assessed.',
    };
  }
  const quant = parameter.quantization || {};
  const bits = /^(U?)INT(4|8|16|32)$/.exec(parameter.dtype || '');
  const scales = quant.scales || [], zeroPoints = quant.zero_points || [];
  const base = { parameter_id: parameter.parameter_id, declaration, evidence_class: 'DERIVED_FROM_ARTIFACT_AND_DECLARATION',
    boundary: 'Checks numeric input coverage after caller-declared preprocessing; does not verify the declaration, calibration data, task accuracy or runtime clipping.' };
  if (!bits || quant.status !== 'complete' || !scales.length || scales.length !== zeroPoints.length
    || (quant.scale_count != null && scales.length !== quant.scale_count)
    || (quant.zero_point_count != null && zeroPoints.length !== quant.zero_point_count)
    || scales.some(s=>!Number.isFinite(s)||s<=0)) {
    return { ...base, status: 'not_assessable', reason: 'Complete integer affine input quantization is required.' };
  }
  const width=Number(bits[2]), minimumCode=bits[1] ? 0 : -(2 ** (width-1));
  const maximumCode=bits[1] ? 2**width-1 : 2**(width-1)-1;
  if (zeroPoints.some(z => !Number.isSafeInteger(z) || z < minimumCode || z > maximumCode)) {
    return { ...base, status: 'not_assessable', reason: 'Zero points must lie inside the serialized integer code range.' };
  }
  // A common declared range must fit every channel, not their union.
  let minimum=-Infinity, maximum=Infinity;
  for (let i=0; i<scales.length; i++) {
    const lo=scales[i]*(minimumCode-zeroPoints[i]), hi=scales[i]*(maximumCode-zeroPoints[i]);
    if (!Number.isFinite(lo) || !Number.isFinite(hi)) return { ...base, status: 'not_assessable', reason: 'Representable bounds exceed finite numeric precision.' };
    minimum=Math.max(minimum,lo); maximum=Math.min(maximum,hi);
  }
  const representable={minimum,maximum,channel_count:scales.length};
  const explicitTolerance=declaration.allowed_clipping !== undefined;
  const channels=scales.map((scale,i)=>{
    const low=scale*(minimumCode-zeroPoints[i]),high=scale*(maximumCode-zeroPoints[i]);
    const clipping=Math.max(0,low-declaration.minimum,declaration.maximum-high);
    // Without an explicit caller limit, a loss no larger than one output
    // quantum is a resolution warning. Calibration extrema need not coincide
    // with declared endpoints, so this is not an exact rounding-cell claim.
    const tolerance=explicitTolerance?declaration.allowed_clipping:scale;
    const exceeds=clipping>tolerance;
    return {channel:i,scale,maximum_clipping:clipping,clipping_steps:clipping/scale,
      allowed_clipping:tolerance,status:exceeds?'mismatch':clipping>0&&!explicitTolerance?'resolution_warning':'match'};
  });
  const maximumClipping=channels.reduce((m,c)=>Math.max(m,c.maximum_clipping),0);
  return { ...base, status:channels.some(c=>c.status==='mismatch')?'mismatch'
      :channels.some(c=>c.status==='resolution_warning')?'resolution_warning':'match', representable,
    maximum_clipping:maximumClipping, maximum_clipping_steps:channels.reduce((m,c)=>Math.max(m,c.clipping_steps),0),
    clipping_policy:explicitTolerance?'caller_declared_absolute_tolerance':'one_step_resolution_warning',
    severity:channels.some(c=>c.status==='mismatch')?'error':maximumClipping>0?'warning':'none',
    channel_checks:channels,
    interpretation_boundary:'Clipping is distance beyond reconstruction centers, not measured frequency or accuracy loss. Endpoint losses no larger than one quantization step are resolution warnings unless an explicit caller limit is exceeded. This severity policy does not establish calibration correctness or exact rounding-cell coverage.' };
}
