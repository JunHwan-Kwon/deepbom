import {graphFromAnalysis,graphView,graphSummary,compareGraphSummaries} from './model-search-graph.js';
// Procedure planning is based on parsed storage, never on which verdict wins.
// Each run retains the existing numerical receipt and separate policy result.
import {methodLabel} from './lineage-profiles.js';
import {summarizeWeightLineage,isObservationProcedure} from './weight-lineage-summary.js';
const affine=['nearest_even','nearest_even_fp32','symmetric_int8_range'];
const channel=['fp32_divide','bf16_divide','fp32_reciprocal','bf16_reciprocal'].map(x=>'fp8_e4m3fn_channel_'+x);
export function procedureLabel(method){return method==='nearest_even'?'Exact quotient / nearest-even conversion':methodLabel(method);}
export function trainingNameHints(model){
 const names=(model.tensors||[]).map(t=>String(t.name||''));
 return {fake_quant:names.filter(n=>/fake[_-]?quant/i.test(n)).length,fold:names.filter(n=>/(?:^|[\W_])fold(?:ed)?(?:$|[\W_])/i.test(n)).length};
}
export function comparisonProcedurePlan(reference,deployment){
 const tensors=deployment.tensors||[],types=[...new Set(tensors.map(t=>t.dtype))].sort();
 const paired=format=>reference.format===format&&deployment.format===format;
 let methods=['nearest_even'],reason='Scalar stored-value comparison, including supported FP16 conversion.';
 if(types.some(t=>/^Q|^IQ|^TQ|^MXFP|^NVFP/.test(t))&&deployment.format==='gguf'){
  methods=paired('gguf')?['gguf_scalar_reference','gguf_scalar_production']:['unspecified'];
  reason=paired('gguf')?'GGUF block storage: test both pinned scalar encoder entry points. Importance-dependent tensors need a supplied matrix.':'GGUF encoder checks require a GGUF reference; cross-format conversion is not covered by these profiles.';
 }else if(types.some(t=>/F8|FLOAT8/.test(t))){
  const fp8=tensors.filter(t=>t.dtype==='F8_E4M3'),byName=new Map(tensors.map(t=>[t.name,t]));
  const scale=(suffix,shape)=>fp8.some(t=>{const s=byName.get(t.name+suffix);return t.shape?.length===2&&s?.dtype==='BF16'&&JSON.stringify(s.shape)===JSON.stringify(shape(t.shape));});
  methods=paired('safetensors')&&(reference.tensors||[]).some(t=>t.dtype==='BF16'&&t.shape?.length===2)?[
   ...(scale('_scale',([h])=>[h,1])?channel:[]),
   ...(scale('_scale_inv',([h,w])=>[Math.ceil(h/128),Math.ceil(w/128)])?['fp8_e4m3fn_block128_reciprocal']:[])]:[];
  if(!methods.length)methods=['unspecified'];
  reason='FP8 procedures require E4M3FN matrices, a BF16 reference and supported BF16 scale layouts. Other encodings and unmatched tensors remain unassessed.';
 }else if(types.some(t=>['INT8','UINT8','I8','U8'].includes(t))&&['onnx','tflite'].includes(deployment.format)){
  methods=affine.filter(m=>m!=='symmetric_int8_range'||types.some(t=>['INT8','I8'].includes(t)));reason='8-bit storage: compare supported exact-quotient, FP32 and signed INT8 reference-range hypotheses. Stored-value differences distinguish these hypotheses; they do not identify a defective model.';
 }
 const hints=trainingNameHints(deployment);
 if(hints.fake_quant){if(!methods.includes('qat'))methods.push('qat');reason+=` ${hints.fake_quant} tensor names contain FakeQuant: add QAT observations without a half-step verdict. Names are hints, not proof of training history.`;}
 if(hints.fold)reason+=` ${hints.fold} tensor names contain a Fold token. ${paired('onnx')?'Review the optional folded Conv/BatchNorm comparison against the recorded graph.':'Already-folded tensors do not retain a reconstructable BatchNorm recipe; the folding option requires supported ONNX graphs.'}`;
 return {schema:'deepbom.comparison_procedure_plan.v1' ,reference_format:reference.format,deployment_format:deployment.format,storage_types:types,methods,reason,name_hints:hints};
}
export function comparisonPreflight(reference,deployment){
 // Restore parameter roles through adapter aliases for this diagnostic.
 const graph=model=>{
  const g=graphFromAnalysis(model);if(!g)return g;
  const v=graphView(g,'compute_skeleton');
  const constants=new Set(g.nodes.flatMap(n=>n.inputs.filter(t=>t.initializer).map(t=>t.tensor)));
  for(const n of v.nodes)for(const t of n.inputs)t.initializer ||= constants.has(t.tensor);
  return v;
 };
 const a=graph(reference),b=graph(deployment);
 const score=a&&b?compareGraphSummaries(graphSummary(a),graphSummary(b)).width_independent?.similarity:null;
 const shapes=(model,key)=>(model[key]||[]).map(t=>t.shape||[]),inputs=[shapes(reference,'inputs'),shapes(deployment,'inputs')],outputs=[shapes(reference,'outputs'),shapes(deployment,'outputs')];
 const known=d=>Number.isSafeInteger(d)&&d>0;
 const differs=([a,b])=>!!(a.length&&b.length&&(a.length!==b.length||a.some((s,i)=>s.length&&b[i]?.length&&(s.length!==b[i].length||s.some((d,j)=>known(d)&&known(b[i][j])&&d!==b[i][j])))));
 const quant=model=>(model.tensors||[]).some(t=>(t.constant_buffer||t.is_initializer||t.is_constant)&&['INT8','UINT8','I8','U8'].includes(t.dtype));
 const warnings=[];
 if(reference.format!==deployment.format)warnings.push('Cross-format pair: only supported tensor correspondences and layouts can be assessed. Review the mapping; unmatched values remain unassessed.');
 if(score!=null&&score<20)warnings.push(`Little recorded compute structure overlaps (${score.toFixed(1)}%). Confirm that these are the intended reference and deployment files. Low overlap does not prove unrelated origin.`);
 if(differs(inputs)||differs(outputs))warnings.push(`Recorded ${[differs(inputs)?'input':null,differs(outputs)?'output':null].filter(Boolean).join(' and ')} shapes differ. Review the interface before interpreting a weight-conversion test.`);
 if(quant(reference)&&!quant(deployment))warnings.push('The reference stores integer parameters while the deployment does not. Check the file roles; use Swap files if the floating-point original belongs on the reference side.');
 return {compute_overlap:score??null,input_shapes:inputs,output_shapes:outputs,warnings};
}
export function procedureBlocked(plan,method){
 if(!plan)return false;
 const required=method.startsWith('gguf_')?'gguf':method.startsWith('fp8_')?'safetensors':method.startsWith('inc_')?'onnx':null;
 return !!required&&[plan.reference_format,plan.deployment_format].some(f=>f!==required);
}
export function procedureWarning(plan,method){
 if(!plan||method==='auto')return '';
 if(method.startsWith('gguf_')&&[plan.reference_format,plan.deployment_format].some(f=>f!=='gguf'))return 'This encoder requires two GGUF files. Choose a compatible reference or Automatic procedures.';
 if(method.startsWith('fp8_')&&procedureBlocked(plan,method))return 'This FP8 profile requires two SafeTensors files. Choose Automatic procedures or a compatible reference.';
 if(method.startsWith('fp8_')&&!plan.methods.includes(method))return 'The parsed files do not expose the FP8 storage and scale layout required by this procedure. Its unsupported tensors will remain unassessed.';
 if(method.startsWith('inc_')&&[plan.reference_format,plan.deployment_format].some(f=>f!=='onnx'))return 'This INC profile requires two ONNX files. Choose Automatic procedures or two ONNX files.';
 if(affine.includes(method)&&plan.methods.some(m=>m.startsWith('gguf_')||m.startsWith('fp8_')))return 'This affine / scalar procedure does not test the recorded block or FP8 encoding. Choose Automatic procedures to test the supported encoders.';
 if(method==='symmetric_int8_range'&&!plan.methods.includes(method))return 'No signed INT8 graph storage was detected. The symmetric INT8 range rule does not apply to floating-point conversion.';
 if(plan.methods.includes('unspecified')&&affine.includes(method))return 'No supported conversion profile was detected for this encoding. Unsupported values will remain unassessed.';
 return '';
}
export function procedureOutcome(receipt,policy=null){
 const summary=summarizeWeightLineage(receipt),c=receipt.coverage;
 const complete=c.matched>0&&BigInt(summary.values.assessed)>0n&&!c.out_of_bound&&!c.unmatched&&!c.not_assessed;
 return {method:receipt.hypothesis.method,label:procedureLabel(receipt.hypothesis.method),receipt_sha256:receipt.receipt_sha256,
  outcome:isObservationProcedure(receipt.hypothesis.method)?'observations':c.out_of_bound?'differences':complete?'agreement':'incomplete',matched:c.matched,different:c.out_of_bound,
  unassessed:c.not_assessed+c.unmatched,reference_gaps:c.unmatched_baseline.length,other_scopes:c.other_tensor_scopes.length,
  compared_values:summary.values.assessed,numerical:summary.numerical.status,policy:policy?{decision:policy.decision,label:policy.policy.label}:null};
}
export function procedureHeadline(outcomes){
 const matches=outcomes.filter(r=>r.outcome==='agreement');
 if(matches.length)return `Candidate records agree under ${matches.map(r=>r.label).join('; ')}.`;
 if(outcomes.length&&outcomes.every(r=>r.outcome==='observations'))return 'Numerical observations only; no conversion verdict was requested.';
 return outcomes.some(r=>r.outcome==='differences')?'No tested procedure matches all candidate records.':'Comparison incomplete: no procedure assessed all candidate records.';
}

// Presentation preference only: never reruns a procedure or changes its policy.
// Compare equal inspection scope before discrepancy counts; an empty check cannot win.
export function preferredProcedureIndex(outcomes) {
  if (!outcomes.length) return -1;
  const ranked = outcomes.map((row, index) => ({ row, index }));
  const observed = row => BigInt(row.compared_values || '0') > 0n;
  ranked.sort((a, b) => Number(b.row.outcome === 'agreement') - Number(a.row.outcome === 'agreement')
    || Number(observed(b.row)) - Number(observed(a.row))
    || a.row.unassessed - b.row.unassessed
    || a.row.different - b.row.different
    || a.index - b.index);
  return ranked[0].index;
}
