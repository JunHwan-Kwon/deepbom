// Quantizer reconstruction centers are not a model's training/preprocessing domain.
export function driftQuantizers(input) {
  const rows=input.dtype==='FLOAT32' ? input.input_domain_quantizers||[] : [{dtype:input.dtype,location:'input boundary',quantization:{status:'complete',scales:input.scale_sample,zero_points:input.zero_point_sample,scale_count:input.quant_scales??input.scale_count??1,zero_point_count:input.quant_zero_points??1}}];
  return rows.map(q=>{
    const x=q.quantization||{},codes=q.dtype==='UINT8'?[0,255]:q.dtype==='INT8'?[-128,127]:null;
    const valid=codes&&x.status==='complete'&&x.scale_count===1&&(x.zero_point_count??1)===1&&x.scales?.length===1&&x.zero_points?.length===1&&Number.isFinite(x.scales[0])&&x.scales[0]>0&&Number.isInteger(x.zero_points[0])&&x.zero_points[0]>=codes[0]&&x.zero_points[0]<=codes[1];
    const scale=valid?x.scales[0]:null,zero_point=valid?x.zero_points[0]:null;
    const range=valid?codes.map(v=>(v-zero_point)*scale):null;
    return {division_dtype:q.division_dtype ?? null,location:q.location||`internal ${q.op_name} #${q.op_index}`,dtype:q.dtype,scale,zero_point,codes,range:range?.every(Number.isFinite)?range:null,evidence_pointer:q.evidence_pointer??null};
  });
}
export function sharedProbeDomain(inputs) {
  const quantizers=inputs.flatMap(driftQuantizers);
  if(quantizers.some(q=>!q.range))throw Error('Automatic paired input generation requires complete scalar INT8/UINT8 input quantizers. Supply a prepared input binding for other quantization contracts.');
  if(!quantizers.length)return {realRange:[-.5,.5],realStep:.01,basis:'generic_synthetic_fallback'};
  const realRange=[Math.max(...quantizers.map(q=>q.range[0])),Math.min(...quantizers.map(q=>q.range[1]))];
  const realStep=Math.max(...quantizers.map(q=>q.scale));
  if(realRange[1]-realRange[0]<realStep)throw Error('Input quantizers have no common representable interval large enough for one code step. Supply a prepared input binding.');
  return {realRange,realStep,basis:'input_quantizer_range_intersection'};
}
const nearestEven=v=>{const n=Math.floor(v),f=v-n;return f<.5?n:f>.5?n+1:n%2===0?n:n+1;};
export function quantizedProbeEffects(input,real,step) {
  return driftQuantizers(input).map(q=>{
    let changed=null;
    if(q.range && (input.dtype!=='FLOAT32' || q.division_dtype==='FLOAT32')){changed=0;
      const code=v=>Math.max(q.codes[0],Math.min(q.codes[1],input.dtype==='FLOAT32'?nearestEven(Math.fround(Math.fround(v)/q.scale))+q.zero_point:Math.round(v/q.scale+q.zero_point)));
      for(let i=0;i<real.baseline.length;i++)if(code(real.baseline[i])!==code(real.changed[i]))changed++;
    }
    return {...q,step_to_scale:q.scale===null?null:step/q.scale,changed_code_coordinates:changed,basis:'predicted_from_recorded_scalar_affine_contract'};
  });
}
export function probeValidity(reference,deployment) {
  const rows=[reference,deployment].flatMap(p=>p[0].contract.quantization_steps);
  return rows.some(q=>q.changed_code_coordinates===0)?'unchanged_quantized_input':rows.some(q=>q.changed_code_coordinates===null)?'quantizer_not_assessed':rows.length?'code_change_predicted':'no_recorded_input_quantizer';
}
