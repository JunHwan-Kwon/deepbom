// Human-readable observations use original graph records, independently of the
// lossy retrieval metric. No attributes are added to or removed from its hashes.
const vector=value=>Array.isArray(value)&&value.length&&value.every(Number.isFinite)?value.join(' × '):null;
function attrs(node){
 if(!Array.isArray(node.attributes))return node.attributes||{};
 return Object.fromEntries(node.attributes.map(a=>[a.name,a.int_value??a.float_value??a.string_value??(a.int_values?.length?a.int_values:a.float_values?.length?a.float_values:null)]));
}
export function graphObservations(graph){
 const consumers=new Map();
 for(const n of graph.nodes){for(const t of n.inputs){if(!consumers.has(t.tensor))consumers.set(t.tensor,[]);consumers.get(t.tensor).push(n);}}
 const activationOps=new Set(['Relu','Relu6','Clip','Sigmoid','Tanh','LeakyRelu','HardSwish','RELU','RELU6','LOGISTIC','TANH','LEAKY_RELU','HARD_SWISH']);
 return new Map(graph.nodes.map(n=>{
  const a=attrs(n),properties=[],tflite=graph.format==='tflite',conv=['CONV_2D','DEPTHWISE_CONV_2D','Conv','QLinearConv'].includes(n.op)&&['','ai.onnx'].includes(n.domain||'');
  const add=(field,value,source,extra={})=>{if(value!=null)properties.push({field,value:String(value),source,...extra});};
  if(conv){
   const weight=n.inputs[n.op==='QLinearConv'?3:1]?.shape,kernel=tflite?weight?.slice(1,3):a.kernel_shape??weight?.slice(2),rank=kernel?.length;
   add('kernel',vector(kernel),tflite?'filter shape':a.kernel_shape?'kernel_shape':'filter shape');
   add('stride',vector(tflite?a.spatial?.strides:a.strides??(rank?Array(rank).fill(1):null)),tflite?'spatial.strides':a.strides?'strides':'ONNX default');
   add('dilation',vector(tflite?a.spatial?.dilations:a.dilations??(rank?Array(rank).fill(1):null)),tflite?'spatial.dilations':a.dilations?'dilations':'ONNX default');
   add('padding',tflite?a.spatial?.padding:a.auto_pad&&a.auto_pad!=='NOTSET'?a.auto_pad:a.pads?`[${a.pads.join(', ')}]`:'all zero (default)',tflite?'spatial.padding':'ONNX padding attributes');
  }
  if(tflite)add('fused_activation field',a.fused_activation,'fused_activation');
  if(tflite)for(const output of n.outputs){
   const q=output.quantization;if(!q)continue;
   const lower=q.scale*(q.qmin-q.zeroPoint),upper=q.scale*(q.qmax-q.zeroPoint);
   add('output code range',`≈ [${Number(lower.toPrecision(9))}, ${Number(upper.toPrecision(9))}]`,`${output.tensor}: scale=${q.scale}, zero_point=${q.zeroPoint}, codes=[${q.qmin}, ${q.qmax}]`, {lower,upper});
  }
  // Separate activations are recorded as such. A Clip is not renamed ReLU6:
  // checking its bound values is outside the graph profile's observations.
  const following=n.outputs.flatMap(t=>consumers.get(t.tensor)||[]);
  if(following.length===1&&activationOps.has(following[0].op)&&['','ai.onnx'].includes(following[0].domain||''))add('activation',following[0].op+' (separate op)','output consumer #'+following[0].id);
  if(activationOps.has(n.op))add('activation',n.op,'operator');
  const output=n.outputs[0]?.shape;
  if(conv&&output?.length===4)add('output resolution',vector(tflite?output.slice(1,3):output.slice(2)),'output shape');
  return [n.id,{properties,shape:n.outputs[0]?.shape??null}];
 }));
}
const inventory=(ops,op,field)=>{
 const counts=new Map();
 for(const n of ops.filter(n=>n.op===op)){const value=n.properties?.find(p=>p.field===field)?.value;if(value!=null)counts.set(value,(counts.get(value)||0)+1);}
 return [...counts].sort(([a],[b])=>a.localeCompare(b));
};
export function observedGraphDifferences(data){
 const result=[],ops=[...new Set([...data.query,...data.candidate].map(n=>n.op))];
 for(const field of ['kernel','stride','fused_activation field','activation','output code range','output resolution'])for(const op of ops){
  const q=inventory(data.query,op,field),c=inventory(data.candidate,op,field);
  if((q.length||c.length)&&JSON.stringify(q)!==JSON.stringify(c))result.push({op,field,query:q,candidate:c});
 }
 return result;
}
export function neighborhoodVariants(group,data){
 const variants=new Map();
 for(const side of ['query','candidate']){
  const nodes=new Map(data[side].map(n=>[n.id,n]));
  const describe=n=>{
   const props=(n.properties||[]).filter(p=>['kernel','stride','fused_activation field','activation'].includes(p.field));
   return n.op+(props.length?' ['+props.map(p=>`${p.field} ${p.value}`).join(' · ')+']':'');
  };
  for(const id of new Set(group.rows.flatMap(r=>r[side]))){
   const n=nodes.get(id);if(!n)continue;
   const parts=group.radius===0?[describe(n)]:[(n.incoming||[]).map(id=>describe(nodes.get(id))).join(' + ')||n.input_boundary||'No upstream operator',describe(n),(n.outgoing||[]).map(id=>describe(nodes.get(id))).join(' + ')||n.output_boundary||'No downstream operator'];
   const description=parts.join(' → ');
   if(!variants.has(description))variants.set(description,{description,query:[],candidate:[]});
   variants.get(description)[side].push(id);
  }
 }
 return [...variants.values()].sort((a,b)=>Math.abs(b.query.length-b.candidate.length)-Math.abs(a.query.length-a.candidate.length)||a.description.localeCompare(b.description));
}

// Count output ranges, not inferred activations or architectural blocks.
export function summarizeOutputRanges(operators,op){
 const counts={zero:0,signed:0,other:0,missing:0},ranges=[];
 for(const n of operators.filter(n=>n.op===op)){
  const values=(n.properties||[]).filter(p=>p.field==='output code range');
  if(!values.length)counts.missing++;
  for(const p of values){
   if(!Number.isFinite(p.lower)||!Number.isFinite(p.upper)||p.lower>=p.upper){counts.missing++;continue;}
   counts[p.lower===0?'zero':p.lower<0&&p.upper>0?'signed':'other']++;
   ranges.push({operator:n.id,...p});
  }
 }
 return {counts,ranges};
}
