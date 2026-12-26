// Retrieval-only reconstruction of recorded dynamic INT8 compute corridors.
// Raw graphs and numerical comparison retain every cast, scale and zero point.
const standard=n=>n&&!n.unexpanded_function&&['','ai.onnx'].includes(n.domain)&&n.opset>=10;
export function integerComputeGraph(graph){
 const producer=new Map(),users=new Map(),replaced=new Map(),removed=new Set(),candidates=new Set(),ledger=[];
 for(const n of graph.nodes){for(const t of n.outputs)producer.set(t.tensor,n);for(const t of n.inputs){if(!users.has(t.tensor))users.set(t.tensor,[]);users.get(t.tensor).push(n);}}
 const only=n=>n.outputs.length===1&&!graph.outputs.includes(n.outputs[0].tensor)&&users.get(n.outputs[0].tensor)?.length===1?users.get(n.outputs[0].tensor)[0]:null;
 const op=(n,name)=>standard(n)&&n.op===name;
 const unary=(n,name)=>op(n,name)&&n.inputs.length===1&&n.outputs.length===1;
 const quantizer=t=>{const n=producer.get(t?.tensor);return op(n,'DynamicQuantizeLinear')&&n.inputs.length===1&&n.outputs.length===3&&n.outputs[0].tensor===t.tensor?n:null;};
 for(const n of graph.nodes){
  if(!standard(n)||!['ConvInteger','MatMulInteger'].includes(n.op)||n.outputs.length!==1||n.outputs[0].dtype!=='INT32')continue;
  const a=quantizer(n.inputs[0]),b=quantizer(n.inputs[1]);
  if(!a||n.inputs[2]?.tensor!==a.outputs[2].tensor||b&&n.inputs[3]?.tensor!==b.outputs[2].tensor)continue;
  if(!b&&(!n.inputs[1]?.initializer||!['INT8','UINT8'].includes(n.inputs[1].dtype)||n.inputs[3]&&!n.inputs[3].initializer))continue;
  const cast=only(n),mul=cast&&only(cast);
  if(!unary(cast,'Cast')||(!Array.isArray(cast.attributes)||cast.attributes.find(x=>x.name==='to')?.int_value!==1)||!op(mul,'Mul')||mul.inputs.length!==2||mul.outputs.length!==1)continue;
  const scalePort=mul.inputs.find(t=>t.tensor!==cast.outputs[0].tensor),scale=producer.get(scalePort?.tensor);
  if(!op(scale,'Mul')||scale.inputs.length!==2||scale.outputs.length!==1)continue;
  const other=scale.inputs.find(t=>t.tensor!==a.outputs[1].tensor);
  if(!scale.inputs.some(t=>t.tensor===a.outputs[1].tensor)||!other||(b?other.tensor!==b.outputs[1].tensor:!other.initializer||other.dtype!=='FLOAT32'))continue;
  let tail=mul,bias=null;
  // A Conv bias may be reshaped to [1,C,1,...]. Do not erase a residual Add.
  const add=only(mul),biasPort=add?.inputs.find(t=>t.tensor!==mul.outputs[0].tensor),reshape=producer.get(biasPort?.tensor),channels=n.inputs[1].shape?.[0],rank=n.inputs[1].shape?.length;
  if(n.op==='ConvInteger'&&op(add,'Add')&&add.inputs.length===2&&add.outputs.length===1&&op(reshape,'Reshape')&&reshape.inputs.length===2&&reshape.inputs.every(t=>t.initializer)&&reshape.inputs[0].shape?.length===1&&reshape.inputs[0].shape[0]===channels&&Number.isSafeInteger(channels)&&rank>=3&&Array.isArray(biasPort.shape)&&biasPort.shape.length===rank&&biasPort.shape.every((d,i)=>d===(i===1?channels:1))){tail=add;bias=reshape.inputs[0];removed.add(add.id);candidates.add(reshape.id);}
  replaced.set(n.id,{...n,op:n.op==='ConvInteger'?'Conv':'MatMul',inputs:[{...a.inputs[0]},b?{...b.inputs[0]}:{...n.inputs[1]},...(bias?[bias]:[])],outputs:tail.outputs.map(t=>({...t}))});
  removed.add(cast.id);removed.add(mul.id);candidates.add(a.id);if(b)candidates.add(b.id);candidates.add(scale.id);
  ledger.push({node:n.id,op:n.op,rewrite:'dynamic INT8 compute corridor; retrieval only',parameter_inputs:n.inputs.slice(2),corridor:[cast.id,scale.id,mul.id,...(tail!==mul?[tail.id]:[])]});
 }
 // Remove only recognized adapters left unused by the reconstructed graph.
 let changed=true;
 while(changed){changed=false;const used=new Set(graph.outputs);for(const n of graph.nodes)if(!removed.has(n.id))for(const t of (replaced.get(n.id)||n).inputs)used.add(t.tensor);
  for(const n of graph.nodes)if(candidates.has(n.id)&&!removed.has(n.id)&&n.outputs.every(t=>!used.has(t.tensor))){removed.add(n.id);changed=true;}}
 for(const n of graph.nodes)if(removed.has(n.id))ledger.push({node:n.id,op:n.op,rewrite:'recorded integer compute adapter omitted for retrieval'});
 return {nodes:graph.nodes.filter(n=>!removed.has(n.id)).map(n=>replaced.get(n.id)||n),ledger};
}
