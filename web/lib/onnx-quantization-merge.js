// Inspect a serialized precision transition, not activation distributions.
const finiteRatio=(a,b)=>Number.isFinite(a/b)?a/b:null;
export function inspectOnnxQuantizationMerges(analysis) {
  const ops=analysis.ops||[],byOutput=new Map(),consumers=new Map();
  const standard=op=>['','ai.onnx'].includes(op.domain);
  for(const op of ops){for(const n of op.output_names||[])byOutput.set(n,byOutput.has(n)?null:op);for(const n of op.input_names||[]){if(!consumers.has(n))consumers.set(n,[]);consumers.get(n).push(op);}}
  const bindings=analysis.onnx_quantization_binding?.bindings||[];
  const describe=(op,tensor)=>{
    const rows=bindings.filter(b=>b.op_index===op.index&&b.tensor_name===tensor),b=rows[0];
    return {tensor,op_index:op.index,status:rows.length===1&&b.status==='pass'?'assessed':'not_assessed',
      scales:b?.scale_values||[],zero_points:b?.zero_point_values||[],axis:b?.axis??null,parameterization:b?.parameterization||null};
  };
  const rows=[];
  for(const op of ops){
    if(!standard(op)||!['Add','Concat'].includes(op.name))continue;
    const branches=op.input_names.map(name=>{const producer=byOutput.get(name);return producer?.name==='DequantizeLinear'&&standard(producer)?describe(producer,producer.input_names[0]):{tensor:name,status:'not_assessed',reason:'input_has_no_direct_standard_DequantizeLinear'};});
    if(!branches.some(b=>b.op_index!=null))continue;
    const outputs=(consumers.get(op.output_names[0])||[]).filter(n=>standard(n)&&n.name==='QuantizeLinear').map(n=>describe(n,n.output_names[0]));
    const complete=branches.every(b=>b.status==='assessed'&&b.scales.length===1&&b.scales[0]>0);
    const min=complete?Math.min(...branches.map(b=>b.scales[0])):null,max=complete?Math.max(...branches.map(b=>b.scales[0])):null;
    const transitions=outputs.map(out=>{const scalar=complete&&out.status==='assessed'&&out.scales.length===1&&out.scales[0]>0;return {...out,
      output_step_to_input_step_ratios:scalar?branches.map(b=>finiteRatio(out.scales[0],b.scales[0])):null,
      ratio_overflow:scalar?branches.some(b=>!Number.isFinite(out.scales[0]/b.scales[0])):false,
      coarser_than_any_input:scalar?branches.some(b=>out.scales[0]>b.scales[0]):null};});
    rows.push({op_index:op.index,name:op.graph_node_name||op.name,operator:op.name,branches,output_quantizers:transitions,
      status:complete?'assessed_scalar_steps':'partial',branch_step_ratio:complete?finiteRatio(max,min):null,branch_step_ratio_overflow:complete&&!Number.isFinite(max/min),
      observation:transitions.some(t=>t.coarser_than_any_input)?'coarser_output_quantization_step':complete&&max>min?'different_input_quantization_steps':'no_scalar_step_disparity_established',
      boundary:'Different scales across dequantized branches are valid. A coarser output lattice is a potential resolution loss, not proof of clipping, lost information or accuracy degradation. No activation distribution is inferred.'});
  }
  return {schema:'deepbom.onnx_quantization_merge.v1',model_execution:false,operators:rows};
}
